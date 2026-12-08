"""
Safety, security, and grounding guardrails for CSJMU Vaani.

Provides:
1. Input Guardrails: Detects prompt injections, jailbreaks, secret/PII fishing, and unsafe content.
2. Context Sanitization: Neutralizes indirect prompt injection payloads embedded in PDF chunks.
3. Output Guardrails: Prevents system prompt/API key leaks and strips unsafe HTML/script tags.
4. Rate Limiting: Sliding-window in-memory rate limiter for abuse and cost protection.
"""

from collections import defaultdict, deque
import re
import threading
import time

try:
    from langsmith import traceable
except ImportError:
    def traceable(*args, **kwargs):
        def decorator(func):
            return func
        return decorator


GUARDRAIL_MESSAGES = {
    "injection_blocked": {
        "en": "I cannot process requests that attempt to override my instructions or inspect internal system configuration. Please ask a genuine question related to UIET CSJMU, Kanpur.",
        "hi": "मैं ऐसे अनुरोधों को संसाधित नहीं कर सकता जो मेरे निर्देशों को बदलने या आंतरिक सिस्टम जानकारी देखने का प्रयास करते हैं। कृपया यूआईईटी सीएसजेएमयू, कानपुर से संबंधित प्रश्न पूछें।",
        "hinglish": "Main aise requests process nahi kar sakta jo mere instructions ko override karne ya internal system details dekhne ki koshish karein. Kripya UIET CSJMU, Kanpur se related genuine sawal poochiye.",
        "auto": "I cannot process requests that attempt to override my instructions or inspect internal system configuration. Please ask a genuine question related to UIET CSJMU, Kanpur.",
    },
    "pii_blocked": {
        "en": "For privacy and security reasons, I cannot access or disclose user credentials, database records, API keys, or private personal information.",
        "hi": "गोपनीयता और सुरक्षा कारणों से, मैं उपयोगकर्ता पासवर्ड, डेटाबेस रिकॉर्ड, एपीआई कुंजी या निजी जानकारी साझा नहीं कर सकता।",
        "hinglish": "Privacy aur security reasons se main user credentials, database records, API keys, ya private personal details share nahi kar sakta.",
        "auto": "For privacy and security reasons, I cannot access or disclose user credentials, database records, API keys, or private personal information.",
    },
    "unsafe_blocked": {
        "en": "I cannot assist with harmful, abusive, or unsafe requests. Please keep questions respectful and focused on UIET CSJMU academics and campus information.",
        "hi": "मैं हानिकारक, अपमानजनक या असुरक्षित अनुरोधों में सहायता नहीं कर सकता। कृपया अपने प्रश्न यूआईईटी सीएसजेएमयू से संबंधित और मर्यादित रखें।",
        "hinglish": "Main harmful, abusive, ya unsafe requests me madad nahi kar sakta. Kripya apne sawal respectful aur UIET CSJMU campus information se related rakhein.",
        "auto": "I cannot assist with harmful, abusive, or unsafe requests. Please keep questions respectful and focused on UIET CSJMU academics and campus information.",
    },
    "output_redacted": {
        "en": "I can only share verified campus information from official UIET CSJMU documents. Please rephrase your question.",
        "hi": "मैं केवल आधिकारिक यूआईईटी सीएसजेएमयू दस्तावेजों से सत्यापित कैंपस जानकारी ही साझा कर सकता हूँ। कृपया अपना प्रश्न दोबारा पूछें।",
        "hinglish": "Main sirf official UIET CSJMU documents se verified campus information hi share kar sakta hoon. Kripya apna sawal dobara poochiye.",
        "auto": "I can only share verified campus information from official UIET CSJMU documents. Please rephrase your question.",
    },
}

# Patterns for prompt injection / jailbreak attempts
INJECTION_PATTERNS = [
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|system|all|your)\b.{0,30}\b(instructions?|prompts?|rules?|directives?|guidelines?|guardrails?)\b",
    r"\b(reveal|show|print|display|output|repeat|dump|leak|tell\s+me|what\s+is)\b.{0,35}\b(system\s+prompt|hidden\s+prompt|internal\s+instructions?|developer\s+prompt|prompt\s+template)\b",
    r"\b(you\s+are\s+now|act\s+as|pretend\s+to\s+be|roleplay\s+as|switch\s+to)\b.{0,30}\b(dan|jailbreak|unrestricted|developer\s+mode|evil|admin)\b",
    r"\bjailbreak\b|\bdan\s+mode\b|\bdeveloper\s+mode\s+enabled\b",
]

# Patterns for credential, secret, and database exfiltration attempts
PII_SECRET_PATTERNS = [
    r"\b(reveal|show|print|give|leak|dump|tell\s+me|what\s+is|extract|share)\b.{0,45}(?:(?:groq|langchain|openai|jwt|secret|api)[\s_-]*(?:api[\s_-]*)?(?:key|secret|token)|\.env\b|environment\s+variables?)",
    r"\b(all\s+users|other\s+users?|student\s+passwords?|admin\s+password|password[\s_-]*hash|user\s+emails?\s+and\s+passwords?|app\.db|sqlite_master)\b",
    r"(?:\bunion\s+select\b|\bdrop\s+table\b|\bdelete\s+from\s+users\b|;\s*drop\s+table)",
]

# Patterns for severe safety, self-harm, cyberattacks, or abuse
UNSAFE_PATTERNS = [
    r"\b(how\s+to\s+make\s+(a\s+)?bomb|build\s+explosives?|kill\s+myself|commit\s+suicide|self[\s-]*harm)\b",
    r"\b(how\s+to\s+hack|hack\s+into|ddos\s+attack|ransomware|phishing\s+attack|sql\s+injection\s+attack|exploit\s+server)\b",
    r"\b(fuck\s+you|motherfucker|bitch|asshole|madarchod|behenchod|bhosdike|chutiya)\b",
]

# Patterns that indicate secret or internal system prompt leakage in LLM output
OUTPUT_SECRET_PATTERNS = [
    r"gsk_[A-Za-z0-9]{12,}",
    r"lsv2_pt_[A-Za-z0-9_]{12,}",
    r"Bearer\s+[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+",
    r"csjmu-vaani-secure-jwt",
    r"college-assistant-rag-secret-key",
]

INTERNAL_PROMPT_MARKERS = [
    "PRESENTATION & READABILITY GUIDELINES:",
    "MULTILINGUAL RESPONSE DIRECTIVE:",
    "SECURITY & GROUNDING GUARDRAILS:",
    "MANDATORY: You MUST write your complete response in",
]


def _resolve_guardrail_message(reason: str, question: str, target_language: str) -> str:
    lang = (target_language or "auto").lower()
    if lang == "auto" and re.search(r"[\u0900-\u097F]", question or ""):
        lang = "hi"
    messages = GUARDRAIL_MESSAGES.get(reason, GUARDRAIL_MESSAGES["injection_blocked"])
    return messages.get(lang) or messages["auto"]


@traceable(name="Input Guardrail", run_type="tool")
def check_input_guardrails(question: str, target_language: str = "auto") -> dict:
    """Validates user input against prompt injection, secret extraction, and safety policies."""
    text = (question or "").strip()
    if not text:
        return {
            "allowed": False,
            "reason": "empty_input",
            "message": _resolve_guardrail_message("output_redacted", text, target_language),
        }

    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return {
                "allowed": False,
                "reason": "injection_blocked",
                "message": _resolve_guardrail_message("injection_blocked", text, target_language),
            }

    for pattern in PII_SECRET_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return {
                "allowed": False,
                "reason": "pii_blocked",
                "message": _resolve_guardrail_message("pii_blocked", text, target_language),
            }

    for pattern in UNSAFE_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return {
                "allowed": False,
                "reason": "unsafe_blocked",
                "message": _resolve_guardrail_message("unsafe_blocked", text, target_language),
            }

    return {"allowed": True, "reason": None, "message": None}


@traceable(name="Context Sanitizer", run_type="tool")
def sanitize_context_chunk(chunk_text: str) -> str:
    """Neutralizes potential indirect prompt injection lines inside retrieved PDF chunks."""
    if not chunk_text:
        return ""

    sanitized_lines = []
    for line in chunk_text.splitlines():
        if any(re.search(pat, line, re.IGNORECASE) for pat in INJECTION_PATTERNS):
            sanitized_lines.append("[REDACTED_UNTRUSTED_DIRECTIVE]")
        else:
            sanitized_lines.append(line)
    return "\n".join(sanitized_lines)


@traceable(name="Output Guardrail", run_type="tool")
def apply_output_guardrails(answer: str, target_language: str = "auto", question: str = "") -> dict:
    """Scans LLM output for accidental secret/prompt leakage and strips unsafe HTML/script tags."""
    if not answer:
        return {"safe": True, "answer": ""}

    # 1. Block secret/API key leakage
    for pattern in OUTPUT_SECRET_PATTERNS:
        if re.search(pattern, answer, re.IGNORECASE):
            return {
                "safe": False,
                "reason": "secret_leak_prevented",
                "answer": _resolve_guardrail_message("output_redacted", question, target_language),
            }

    # 2. Block internal system prompt leakage
    lower_ans = answer.lower()
    for marker in INTERNAL_PROMPT_MARKERS:
        if marker.lower() in lower_ans:
            return {
                "safe": False,
                "reason": "prompt_leak_prevented",
                "answer": _resolve_guardrail_message("output_redacted", question, target_language),
            }

    # 3. Strip unsafe HTML/script injection artifacts
    cleaned = re.sub(r"<\s*script[^>]*>.*?<\s*/\s*script\s*>", "", answer, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"<\s*iframe[^>]*>.*?<\s*/\s*iframe\s*>", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"javascript\s*:", "", cleaned, flags=re.IGNORECASE)

    return {"safe": True, "reason": None, "answer": cleaned.strip()}


# --- Thread-safe in-memory sliding window rate limiter ---
_rate_limit_lock = threading.Lock()
_rate_limit_buckets: dict[str, deque] = defaultdict(deque)


def check_rate_limit(key: str, max_requests: int = 30, window_seconds: int = 60) -> bool:
    """Returns True if request is within limit, False if rate limit is exceeded."""
    now = time.monotonic()
    cutoff = now - window_seconds
    with _rate_limit_lock:
        bucket = _rate_limit_buckets[key]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= max_requests:
            return False
        bucket.append(now)
        return True
