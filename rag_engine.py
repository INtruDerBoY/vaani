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
    return query_similar_chunks(search_queries, n_results=10, category=category)


def detect_question_language(text: str) -> str:
    """Detect whether a user question is Hindi (Devanagari), Hinglish, or English."""
    if not text:
        return "en"
    if re.search(r"[\u0900-\u097F]", text):
        return "hi"
    hinglish_markers = re.compile(
        r"\b(kya|kaun|kab|kaha|kahan|kaise|kese|kitna|kitni|kitne|hai|hain|hoga|hogi|honge|"
        r"ka|ki|ke|ko|mein|batao|bataiye|chahiye|milega|milegi|samjhao|jankari|madad|"
        r"kare|karein|karna|chhatravritti|pariksha|shulk)\b",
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

    def _collect_valid(retrieved_payload):
        docs = retrieved_payload.get("documents", [[]])[0]
        metas = retrieved_payload.get("metadatas", [[]])[0]
        distances = retrieved_payload.get("distances", [[]])[0] if "distances" in retrieved_payload and retrieved_payload["distances"] else []
        chunks_out = []
        sources_out = []
        for i, doc_text in enumerate(docs):
            dist = distances[i] if i < len(distances) else 0.0
            if dist <= SIMILARITY_THRESHOLD or not distances:
                meta = metas[i]
                safe_text = sanitize_context_chunk(doc_text)
                chunks_out.append(f"[{meta.get('document_name')}, Page {meta.get('page')}]: {safe_text}")
                sources_out.append({
                    "document": meta.get("document_name"),
                    "page": meta.get("page"),
                    "snippet": safe_text[:180] + ("..." if len(safe_text) > 180 else ""),
                })
        return chunks_out, sources_out

    retrieved = retrieve_context_chunks(search_queries, category=active_category)
    valid_chunks, sources = _collect_valid(retrieved)

    # Fall back to searching all categories if auto-detected category yielded nothing
    if not valid_chunks and auto_category:
        retrieved = retrieve_context_chunks(search_queries, category=None)
        valid_chunks, sources = _collect_valid(retrieved)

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
            for turn in chat_history[-6:]:
                role = turn.get("role")
                content = turn.get("content")
                if role in ("user", "assistant") and content:
                    llm_messages.append({"role": role, "content": content})

        
        llm_messages.append({
            "role": "user",
            "content": (
                f"<official_context>\n{context_str}\n</official_context>\n\n"
                f"<user_question>\n{question}\n</user_question>"
            ),
        })

        raw_answer = call_groq_llm(client, candidate_models, llm_messages)

        # Apply output guardrails (secret/prompt leak prevention & HTML sanitization)
        guard_out = apply_output_guardrails(raw_answer, target_language=resolved_lang, question=question)
        answer = guard_out["answer"]

        fallback_check = (not guard_out["safe"]) or any(
            fb.lower() in answer.lower() for fb in FALLBACK_MESSAGES.values()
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
        return {"answer": f"Error calling Groq: {str(e)}", "sources": sources, "found": False, "search_query": primary_query}

