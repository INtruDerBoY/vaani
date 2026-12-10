"""
Query optimization, translation, and bilingual keyword generation for RAG retrieval.
"""

import json
import re
from groq import Groq

try:
    from langsmith import traceable
except ImportError:
    def traceable(*args, **kwargs):
        def decorator(func):
            return func
        return decorator


@traceable(name="Translate Query", run_type="tool")
def translate_query_for_search(question: str, client: Groq) -> str:
    """Translates non-English or Hinglish queries into English keywords for optimal ChromaDB retrieval."""
    has_devanagari = bool(re.search(r"[\u0900-\u097F]", question))
    hinglish_markers = r"\b(kya|kab|kaise|kitna|kitni|kitne|kaha|kahan|kyun|kyu|kaun|hoga|hogi|honge|hai|hain|tha|thi|the|batao|bataiye|chahiye|karo|karein|milega|milegi|shuru|fees|kitne)\b"
    has_hinglish = bool(re.search(hinglish_markers, question, re.IGNORECASE))

    if not (has_devanagari or has_hinglish):
        return question

    try:
        models = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
        for m in models:
            try:
                res = client.chat.completions.create(
                    model=m,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a search query translator for a college document retrieval system.\n"
                                "Translate any Hindi, Hinglish, or mixed-language user question into a concise English search query.\n"
                                "Preserve proper nouns, branch names (CSE, ECE, ME, etc.), and key concepts.\n"
                                "Output ONLY the English search query, nothing else."
                            ),
                        },
                        {"role": "user", "content": question},
                    ],
                    temperature=0.0,
                )
                if res and res.choices and res.choices[0].message.content:
                    translated = res.choices[0].message.content.strip().strip('"').strip("'")
                    if translated:
                        return translated
            except Exception:
                continue
    except Exception:
        pass
    return question


@traceable(name="Generate Bilingual Queries", run_type="chain")
def generate_bilingual_search_queries(question: str, chat_history: list, client: Groq) -> list[str]:
    """Generates bilingual search queries (English keywords, Hindi Devanagari keywords, and combined)
    to ensure both Hindi and English documents are reliably retrieved from ChromaDB."""
    queries = [question.strip()]

    history_str = ""
    if chat_history:
        history_lines = []
        for turn in chat_history[-6:]:
            role = "Student" if turn.get("role") == "user" else "Assistant"
            content = (turn.get("content") or "").strip()
            if content:
                history_lines.append(f"{role}: {content[:180]}")
        history_str = "\n".join(history_lines)

    if client:
        try:
            models = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
            for m in models:
                try:
                    prompt_user = f"Student question: {question}"
                    if history_str:
                        prompt_user = f"Chat History:\n{history_str}\n\n{prompt_user}"

                    res = client.chat.completions.create(
                        model=m,
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "You are a bilingual (English & Hindi) keyword optimizer for a college document retrieval system.\n"
                                    "Given the student's question and context, generate high-impact search keywords:\n"
                                    "1. 'english_keywords': 3-7 concise English keywords resolving any pronouns or follow-up context (e.g. 'scholarship renewal last date 2026', or 'scholarship disbursement fund transfer date' when asking when scholarship arrives).\n"
                                    "2. 'hindi_keywords': 3-7 concise Hindi Devanagari keywords for Hindi notices (e.g. 'छात्रवृत्ति नवीनीकरण अंतिम तिथि 2026', or 'सामान्य वर्ग छात्रवृत्ति धनराशि अंतरण भुगतान तिथि').\n"
                                    "Output ONLY a JSON object with keys 'english_keywords' and 'hindi_keywords', nothing else."
                                ),
                            },
                            {"role": "user", "content": prompt_user},
                        ],
                        temperature=0.0,
                        response_format={"type": "json_object"},
                    )
                    if res and res.choices and res.choices[0].message.content:
                        data = json.loads(res.choices[0].message.content)
                        en_kw = data.get("english_keywords", "")
                        hi_kw = data.get("hindi_keywords", "")
                        if isinstance(en_kw, list):
                            en_kw = " ".join(str(x) for x in en_kw)
                        if isinstance(hi_kw, list):
                            hi_kw = " ".join(str(x) for x in hi_kw)

                        en_kw = str(en_kw).strip()
                        hi_kw = str(hi_kw).strip()

                        if en_kw and hi_kw:
                            queries.insert(0, f"{en_kw} {hi_kw}")
                        if en_kw:
                            queries.insert(1, en_kw)
                        if hi_kw:
                            queries.insert(2, hi_kw)
                        break
                except Exception:
                    continue
        except Exception:
            pass

   
    if len(queries) == 1 and client:
        en_fallback = translate_query_for_search(question, client)
        if en_fallback and en_fallback != question:
            queries.insert(0, en_fallback)

   
    seen = set()
    final_queries = []
    for q in queries:
        cleaned = q.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            final_queries.append(cleaned)

    return final_queries


def contextualize_and_translate_query(question: str, chat_history: list, client: Groq) -> str:
    """Backward-compatible wrapper returning primary English query."""
    queries = generate_bilingual_search_queries(question, chat_history, client)
    return queries[0] if queries else question

