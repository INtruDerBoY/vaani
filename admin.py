import os
import shutil
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session
from auth import require_admin
from ingest import delete_document_vectors, process_pdf
from models import Chunk, DATA_DIR, Document, Feedback, Message, SessionLocal, User, get_db

UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

router = APIRouter(prefix="/admin", tags=["admin"])


def background_ingest_task(doc_id: int, file_path: str):
    db = SessionLocal()
    try:
        process_pdf(doc_id, file_path, db)
    except Exception as exc:
        import traceback
        print(f"Background ingestion failed for document {doc_id} ({file_path}): {exc}")
        traceback.print_exc()
    finally:
        db.close()


@router.post("/documents")
def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    category: str = Form(...),
    department: str = Form(...),
    year: str = Form(...),
    current_admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    MAX_FILE_SIZE = 25 * 1024 * 1024  # 25 MB limit

    # Scan first 1024 bytes per PDF spec in case of leading BOM/whitespace
    header = file.file.read(1024)
    if b"%PDF-" not in header:
        raise HTTPException(status_code=400, detail="Invalid file: must be a valid PDF document with %PDF- header")

    file.file.seek(0, os.SEEK_END)
    file_size = file.file.tell()
    file.file.seek(0)

    if file_size == 0:
        raise HTTPException(status_code=400, detail="Empty file cannot be uploaded")
    if file_size > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File too large (maximum allowed size: 25MB)")

    safe_filename = os.path.basename(file.filename)
    file_path = os.path.join(UPLOAD_DIR, safe_filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

   
    existing_doc = db.query(Document).filter(Document.filename == safe_filename).first()
    if existing_doc:
        delete_document_vectors(existing_doc.id, db)
        db.delete(existing_doc)
        db.commit()

   
    doc = Document(
        filename=safe_filename,
        category=category,
        department=department,
        year=year,
        status="queued",
        file_path=file_path,
        uploaded_by=current_admin.id,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

   
    background_tasks.add_task(background_ingest_task, doc.id, file_path)

    return {
        "message": "File uploaded. Ingestion queued in background.",
        "document_id": doc.id,
        "filename": doc.filename,
        "status": doc.status,
    }


@router.get("/documents")
def list_documents(
    current_admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    docs = db.query(Document).order_by(Document.uploaded_at.desc()).all()
    return [
        {
            "id": d.id,
            "filename": d.filename,
            "category": d.category,
            "department": d.department,
            "year": d.year,
            "status": d.status,
            "page_count": d.page_count,
            "uploaded_at": d.uploaded_at,
        }
        for d in docs
    ]


@router.delete("/documents/{doc_id}")
def delete_document(
    doc_id: int,
    current_admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

   
    delete_document_vectors(doc.id, db)

    
    if os.path.exists(doc.file_path):
        try:
            os.remove(doc.file_path)
        except OSError:
            pass

   
    db.delete(doc)
    db.commit()
    return {"message": "Document and all associated vectors deleted successfully"}


@router.get("/stats")
def get_admin_stats(
    current_admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    doc_count = db.query(Document).count()
    chunk_count = db.query(Chunk).count()
    question_count = db.query(Message).filter(Message.role == "user").count()
    positive_feedback = db.query(Feedback).filter(Feedback.rating == 1).count()
    negative_feedback = db.query(Feedback).filter(Feedback.rating == -1).count()

    return {
        "total_documents": doc_count,
        "total_chunks": chunk_count,
        "total_questions_asked": question_count,
        "positive_feedback": positive_feedback,
        "negative_feedback": negative_feedback,
    }
