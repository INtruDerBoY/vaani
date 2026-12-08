
import json
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session
from auth import get_current_user
from models import Chat, Feedback, Message, User, get_db

# Core RAG modules
from prompts import (
    FALLBACK_MESSAGE,
    FALLBACK_MESSAGES,
    SIMILARITY_THRESHOLD,
    get_multilingual_system_prompt,
)
from query_optimizer import (
    generate_bilingual_search_queries,
    contextualize_and_translate_query,
    translate_query_for_search,
)
from rag_engine import (
    generate_rag_answer,
    retrieve_context_chunks,
    call_groq_llm,
)
from guardrails import check_rate_limit

router = APIRouter(tags=["chat"])




class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    category: str = None
    language: str = "auto"

    @field_validator("question")
    @classmethod
    def validate_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Question cannot be empty or whitespace only")
        return v.strip() 


class CreateChatRequest(BaseModel):
    title: str = "New Chat"


class FeedbackRequest(BaseModel):
    rating: int  
    comment: str = ""




@router.post("/chats")
def create_chat(
    req: CreateChatRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    chat = Chat(user_id=current_user.id, title=req.title)
    db.add(chat)
    db.commit()
    db.refresh(chat)
    return {"id": chat.id, "title": chat.title, "created_at": chat.created_at}


@router.get("/chats")
def list_chats(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    chats = db.query(Chat).filter(Chat.user_id == current_user.id).order_by(Chat.created_at.desc()).all()
    return [{"id": c.id, "title": c.title, "created_at": c.created_at} for c in chats]


@router.get("/chats/{chat_id}/messages")
def get_chat_messages(
    chat_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    chat = db.query(Chat).filter(Chat.id == chat_id, Chat.user_id == current_user.id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")

    if not check_rate_limit(f"chat_ask:{current_user.id}", max_requests=25, window_seconds=60):
        raise HTTPException(status_code=429, detail="Too many requests. Please wait a minute before asking another question.")

    messages = db.query(Message).filter(Message.chat_id == chat_id).order_by(Message.created_at.asc()).all()
    return [
        {
            "id": m.id,
            "role": m.role,
            "content": m.content,
            "sources": json.loads(m.sources) if m.sources else [],
            "created_at": m.created_at,
        }
        for m in messages
    ]


@router.delete("/chats/{chat_id}")
def delete_chat(
    chat_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    chat = db.query(Chat).filter(Chat.id == chat_id, Chat.user_id == current_user.id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")

    if not check_rate_limit(f"chat_ask:{current_user.id}", max_requests=25, window_seconds=60):
        raise HTTPException(status_code=429, detail="Too many requests. Please wait a minute before asking another question.")

    db.query(Message).filter(Message.chat_id == chat_id).delete()
    db.delete(chat)
    db.commit()
    return {"message": "Chat deleted"}


@router.post("/chats/{chat_id}/ask")
def ask_in_chat(
    chat_id: int,
    req: AskRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    chat = db.query(Chat).filter(Chat.id == chat_id, Chat.user_id == current_user.id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")

    if not check_rate_limit(f"chat_ask:{current_user.id}", max_requests=25, window_seconds=60):
        raise HTTPException(status_code=429, detail="Too many requests. Please wait a minute before asking another question.")

   
    past_messages = (
        db.query(Message)
        .filter(Message.chat_id == chat.id)
        .order_by(Message.created_at.desc())
        .limit(6)
        .all()
    )
    chat_history = [{"role": m.role, "content": m.content} for m in reversed(past_messages)]

    
    user_msg = Message(chat_id=chat.id, role="user", content=req.question)
    db.add(user_msg)
    db.commit()

    
    result = generate_rag_answer(
        req.question,
        category=req.category,
        target_language=req.language,
        chat_history=chat_history,
    )

   
    bot_msg = Message(
        chat_id=chat.id,
        role="assistant",
        content=result["answer"],
        sources=json.dumps(result["sources"]),
    )
    db.add(bot_msg)

  
    if chat.title == "New Chat":
        chat.title = req.question[:30] + ("..." if len(req.question) > 30 else "")

    db.commit()
    db.refresh(bot_msg)

    return {
        "message_id": bot_msg.id,
        "answer": result["answer"],
        "sources": result["sources"],
        "found": result["found"],
        "search_query": result.get("search_query"),
        "language": result.get("language", req.language),
    }


@router.post("/messages/{message_id}/feedback")
def submit_feedback(
    message_id: int,
    req: FeedbackRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    # Verify that the message belongs to a chat owned by the current user (IDOR prevention)
    msg = (
        db.query(Message)
        .join(Chat, Message.chat_id == Chat.id)
        .filter(Message.id == message_id, Chat.user_id == current_user.id)
        .first()
    )
    if not msg:
        raise HTTPException(status_code=404, detail="Message not found or unauthorized")

    fb = Feedback(
        message_id=message_id,
        rating=req.rating,
        comment=req.comment,
    )
    db.add(fb)
    db.commit()
    return {"message": "Feedback recorded successfully"}
