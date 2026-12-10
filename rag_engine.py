"""
Core RAG execution engine: retrieval from ChromaDB, context filtering, and Groq LLM inference.
"""

import os
import re
from dotenv import load_dotenv
from groq import Groq
from ingest import query_similar_chunks
from prompts import (
    FALLBACK_MESSAGE,
    FALLBACK_MESSAGES,
    CONVERSATIONAL_RESPONSES,
    SIMILARITY_THRESHOLD,
    get_multilingual_system_prompt,
)
from query_optimizer import generate_bilingual_search_queries
from guardrails import (
    apply_output_guardrails,
    check_input_guardrails,
    sanitize_context_chunk,
)

load_dotenv()

try:
    from langsmith import traceable
except ImportError:
    def traceable(*args, **kwargs):
        def decorator(func):
            return func
        return decorator


@traceable(name="ChromaDB Retrieval", run_type="retriever")
def retrieve_context_chunks(search_queries, category: str = None):
    return query_similar_chunks(search_queries, n_results=6, category=category)


def _estimate_tokens(text: str) -> int:
    """Conservative token estimator (~1 token/3.5 ASCII chars, ~1 token/Devanagari char)."""
    if not text:
        return 0
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    ascii_chars = len(text) - non_ascii
    return int(ascii_chars / 3.5) + non_ascii + 1


def _has_domain_overlap(queries: list[str], chunks: list[str]) -> bool:
    """Verify retrieved chunks share at least one non-generic query keyword so absurd off-topic queries fail fast."""
    combined_q = " ".join(queries).lower()
    if re.search(
        r"\b(scholar\w*|fee|fees|hostel|mess|syllabus|exam\w*|admission\w*|placement\w*|"
        r"director|hod|uiet|csjmu|kanpur|b\.?tech|m\.?tech|bca|mca|conduct|holiday\w*|calendar)\b|"
        r"छात्रवृत्ति|फीस|शुल्क|हॉस्टल|प्रवेश|परीक्षा|पाठ्यक्रम|निदेशक",
        combined_q,
    ):
        return True

    generic = {
        "the", "is", "are", "was", "were", "what", "which", "who", "when", "where",
        "why", "how", "for", "from", "with", "about", "into", "that", "this", "can",
        "will", "does", "did", "have", "has", "had", "and", "or", "not", "all", "any",
        "tell", "give", "me", "you", "your", "please", "details", "info", "information",
        "date", "dates", "year", "time", "day", "news", "list", "name", "official",
        "indian", "india", "2024", "2025", "2026", "2027",
        "kya", "kaun", "kab", "kaha", "kaise", "hai", "hain", "ho", "ka", "ki", "ke",
        "ko", "se", "mein", "par", "aur", "batao", "bataiye",
        "का", "की", "के", "को", "से", "में", "पर", "और", "है", "हैं", "क्या", "कौन", "कब", "कैसे",
        "तिथि", "समाचार", "नाम", "योजना", "अनुमान", "समय", "वर्ष", "अवधि",
    }
    q_terms = set()
    for q in queries:
        for t in re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)*|[\u0900-\u097F]+", (q or "").lower()):
            if len(t) >= 2 and t not in generic:
                q_terms.add(t)
    if not q_terms:
        return True
    corpus_text = " ".join(chunks).lower()
    corpus_terms = set(re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)*|[\u0900-\u097F]+", corpus_text))
    if q_terms & corpus_terms:
        return True
    # Catch Devanagari OCR compound words without spaces (e.g. नवीनीकरणकरना matching नवीनीकरण)
    return any(t in corpus_text for t in q_terms if len(t) >= 4 and re.search(r"[\u0900-\u097F]", t))


def detect_question_language(text: str) -> str:
    """Detect whether a user question is Hindi (Devanagari), Hinglish, or English."""
    if not text:
        return "en"
    if re.search(r"[\u0900-\u097F]", text):
        return "hi"
    hinglish_markers = re.compile(
        r"\b(kya|kaun|kab|kb|kaha|kahan|kaise|kese|kitna|kitni|kitne|hai|hain|hoga|hogi|honge|"
        r"walo|wale|aayi|aayegi|aayega|gi|ge|ka|ki|ke|ko|mein|batao|bataiye|chahiye|milega|milegi|"
        r"samjhao|jankari|madad|kare|karein|karna|chhatravritti|pariksha|shulk)\b",
        re.IGNORECASE,
    )
    if hinglish_markers.search(text):
        return "hinglish"
    return "en"


@traceable(name="Groq LLM Generation", run_type="llm")
def call_groq_llm(client: Groq, candidate_models: list, llm_messages: list) -> str:
    last_error = None
    for mod in candidate_models:
        try:
            response = client.chat.completions.create(
                model=mod,
                messages=llm_messages,
                temperature=0.2,
            )
            if response and response.choices and response.choices[0].message.content:
                return response.choices[0].message.content.strip()
        except Exception as e_model:
            last_error = e_model
            continue
    if last_error:
        raise last_error
    raise RuntimeError("No response returned from Groq models")


def detect_conversational_intent(text: str) -> str | None:
    """Detects simple conversational pleasantries (greetings, identity, thanks, bye)
    so they don't get routed to ChromaDB and trigger false fallback errors."""
    cleaned = text.strip().lower()
    cleaned = re.sub(r"[^\w\s]", "", cleaned).strip()
    if not cleaned:
        return None

    # Common greetings: hi, hii, hello, hey, namaste, pranam, good morning, etc.
    if re.fullmatch(r"(h+i+|h+e+l+o+|h+e+y+|namaste|pranam|pranaam|ram\s*ram|good\s*(morning|afternoon|evening))", cleaned):
        return "greeting"

    # Wellbeing queries: how are you, kaise ho, etc.
    if re.fullmatch(r"(how\s*are\s*you|kaise\s*ho|kese\s*ho|aap\s*kaise\s*h[ao]i?n?|tum\s*kaise\s*ho)", cleaned):
        return "wellbeing"

    # Identity and capability queries
    if re.fullmatch(r"(who\s*are\s*you|tum\s*kaun\s*ho|aap\s*kaun\s*h[ao]i?n?|what\s*can\s*you\s*do|kya\s*kar\s*sakte\s*ho|help|madad)", cleaned):
        return "identity"

    # Gratitude
    if re.fullmatch(r"(thank\s*you|thanks|thx|dhanyawad|shukriya)", cleaned):
        return "thanks"

    # Farewell
    if re.fullmatch(r"(bye+|goodbye+|alvida|tata|see\s*you)", cleaned):
        return "bye"

    return None


@traceable(name="College RAG Pipeline", run_type="chain")
def generate_rag_answer(
    question: str,
    category: str = None,
    target_language: str = "auto",
    chat_history: list = None,
) -> dict:
    resolved_lang = (target_language or "auto").lower()
    if resolved_lang == "auto":
        resolved_lang = detect_question_language(question)

    # 0a. Input Guardrails (prompt injection, credential fishing, unsafe content)
    guard_in = check_input_guardrails(question, target_language=resolved_lang)
    if not guard_in["allowed"]:
        return {
            "answer": guard_in["message"],
            "sources": [],
            "found": False,
            "guardrail_triggered": guard_in["reason"],
            "search_query": "",
        }

    # 0b. Check for conversational pleasantries (greetings, identity, thanks, bye)
    intent = detect_conversational_intent(question)
    if intent:
        lang_key = (target_language or "auto").lower()
        if lang_key == "auto" and re.search(r"[\u0900-\u097F]", question):
            lang_key = "hi"
        response_text = (
            CONVERSATIONAL_RESPONSES.get(intent, {}).get(lang_key)
            or CONVERSATIONAL_RESPONSES.get(intent, {}).get("auto", "")
        )
        if response_text:
            return {
                "answer": response_text,
                "sources": [],
                "found": True,
                "search_query": question.strip(),
            }

    api_key = os.getenv("GROQ_API_KEY")
    client = Groq(api_key=api_key) if api_key else None

    search_queries = generate_bilingual_search_queries(question, chat_history, client) if client else [question]
    primary_query = search_queries[0] if search_queries else question

    # Soft category hint only when explicit category was not provided; never exclude Hostel/Placements/Examinations docs
    auto_category = None
    active_category = category
    if not active_category:
        combined_q_text = " ".join([question] + search_queries).lower()
        if any(kw in combined_q_text for kw in ["scholar", "छात्रवृत्ति", "नवीनीकरण"]):
            auto_category = "Scholarships"
            active_category = auto_category

    def _collect_valid(retrieved_payload, max_context_tokens: int = 5200):
        docs = retrieved_payload.get("documents", [[]])[0]
        metas = retrieved_payload.get("metadatas", [[]])[0]
        distances = retrieved_payload.get("distances", [[]])[0] if "distances" in retrieved_payload and retrieved_payload["distances"] else []
        chunks_out = []
        sources_out = []
        best_dist = distances[0] if distances else 0.0
        used_tokens = 0
        for i, doc_text in enumerate(docs):
            dist = distances[i] if i < len(distances) else 0.0
            if dist <= SIMILARITY_THRESHOLD or not distances:
                meta = metas[i]
                safe_text = sanitize_context_chunk(doc_text)
                formatted = f"[{meta.get('document_name')}, Page {meta.get('page')}]: {safe_text}"
                est = _estimate_tokens(formatted)
                if chunks_out and (used_tokens + est > max_context_tokens):
                    break
                if est > max_context_tokens and not chunks_out:
                    formatted = formatted[: max_context_tokens]
                    est = _estimate_tokens(formatted)
                chunks_out.append(formatted)
                used_tokens += est
                sources_out.append({
                    "document": meta.get("document_name"),
                    "page": meta.get("page"),
                    "snippet": safe_text[:180] + ("..." if len(safe_text) > 180 else ""),
                })
        return chunks_out, sources_out, best_dist

    retrieved = retrieve_context_chunks(search_queries, category=active_category)
    valid_chunks, sources, best_dist = _collect_valid(retrieved)

    # Fall back to searching all categories if auto-detected category yielded nothing
    if not valid_chunks and auto_category:
        retrieved = retrieve_context_chunks(search_queries, category=None)
        valid_chunks, sources, best_dist = _collect_valid(retrieved)

    # Off-topic / absurd query guard: if nothing matched lexically and semantic score is weak, return not-found directly
    if valid_chunks and best_dist > 0.48 and not _has_domain_overlap(search_queries, valid_chunks):
        valid_chunks = []
        sources = []

    if not valid_chunks:
        fb = FALLBACK_MESSAGES.get(resolved_lang, FALLBACK_MESSAGE)
        return {"answer": fb, "sources": [], "found": False, "search_query": primary_query}

    context_str = "\n\n".join(valid_chunks)

    if not api_key or not client:
        return {
            "answer": f"(GROQ_API_KEY not set in environment)\n\nRetrieved Context:\n{context_str}",
            "sources": sources,
            "found": True,
            "search_query": primary_query,
        }

    try:
        candidate_models = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
        system_prompt = get_multilingual_system_prompt(resolved_lang)

        llm_messages = [{"role": "system", "content": system_prompt}]

        if chat_history:
            history_tokens = 0
            recent_turns = []
            for turn in reversed(chat_history[-6:]):
                role = turn.get("role")
                content = turn.get("content")
                if role in ("user", "assistant") and content:
                    t_est = _estimate_tokens(content)
                    if history_tokens + t_est > 600:
                        break
                    recent_turns.append({"role": role, "content": content})
                    history_tokens += t_est
            llm_messages.extend(reversed(recent_turns))

        llm_messages.append({
            "role": "user",
            "content": (
                f"<official_context>\n{context_str}\n</official_context>\n\n"
                f"<user_question>\n{question}\n</user_question>"
            ),
        })

        try:
            raw_answer = call_groq_llm(client, candidate_models, llm_messages)
        except Exception as e_groq:
            # If request still hit a model's ITPM cap (413), retry once with a compact top-2 context
            if "413" in str(e_groq) or "rate_limit_exceeded" in str(e_groq) or "too large" in str(e_groq).lower():
                compact_context = "\n\n".join(valid_chunks[:2])[:4000]
                compact_msgs = [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": (
                            f"<official_context>\n{compact_context}\n</official_context>\n\n"
                            f"<user_question>\n{question}\n</user_question>"
                        ),
                    },
                ]
                raw_answer = call_groq_llm(client, candidate_models, compact_msgs)
            else:
                raise

        # Apply output guardrails (secret/prompt leak prevention & HTML sanitization)
        guard_out = apply_output_guardrails(raw_answer, target_language=resolved_lang, question=question)
        answer = guard_out["answer"]

        plain_ans = re.sub(r"[*_`]", "", answer.lower())
        not_found_phrases = (
            "not found in official",
            "could not find this",
            "not contain any information",
            "not contain a specific",
            "no renewal deadline is mentioned",
            "not specified in the",
            "not mentioned in the",
            "cannot provide",
            "उल्लेखित नहीं",
            "जानकारी नहीं मिली",
            "उपलब्ध नहीं",
            "नहीं दी गई है",
        )
        fallback_check = (
            (not guard_out["safe"])
            or any(fb.lower() in plain_ans for fb in FALLBACK_MESSAGES.values())
            or any(p in plain_ans for p in not_found_phrases)
        )
        found = not fallback_check
        return {
            "answer": answer,
            "sources": sources if found else [],
            "found": found,
            "guardrail_triggered": guard_out.get("reason"),
            "search_query": primary_query,
            "language": target_language,
        }
    except Exception as e:
        print(f"Groq error in generate_rag_answer: {e}")
        fb = FALLBACK_MESSAGES.get(resolved_lang, FALLBACK_MESSAGE)
        return {"answer": fb, "sources": [], "found": False, "search_query": primary_query}

