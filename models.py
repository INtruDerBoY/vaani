import os
from datetime import datetime
from dotenv import load_dotenv
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, ForeignKey
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()


def _resolve_data_dir() -> str:
    """Resolve DATA_DIR and fall back to '.' if the configured directory is not writable."""
    configured = (os.getenv("DATA_DIR", ".") or ".").strip() or "."
    try:
        os.makedirs(configured, exist_ok=True)
        if os.path.abspath(configured) != os.path.abspath("."):
            probe_path = os.path.join(configured, ".write_test")
            with open(probe_path, "w") as probe:
                probe.write("ok")
            os.remove(probe_path)
        return configured
    except OSError as exc:
        print(f"Warning: DATA_DIR '{configured}' is not writable ({exc}); falling back to '.'")
        os.makedirs(".", exist_ok=True)
        return "."


DATA_DIR = _resolve_data_dir()
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{os.path.join(DATA_DIR, 'app.db')}")


engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False)
    email = Column(String, unique=True, index=True, nullable=False)
    password_hash = Column(String, nullable=False)
    role = Column(String, default="student")  
    created_at = Column(DateTime, default=datetime.utcnow)


class Document(Base):
    __tablename__ = "documents"
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, nullable=False)
    category = Column(String, nullable=False)
    department = Column(String, nullable=False)
    year = Column(String, nullable=False)
    status = Column(String, default="queued")  
    file_path = Column(String, nullable=False)
    page_count = Column(Integer, default=0)
    uploaded_by = Column(Integer, ForeignKey("users.id"))
    uploaded_at = Column(DateTime, default=datetime.utcnow)


class Chunk(Base):
    __tablename__ = "chunks"
    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, ForeignKey("documents.id"))
    page_number = Column(Integer, nullable=False)
    section_title = Column(String, default="")
    chunk_index = Column(Integer, nullable=False)
    vector_id = Column(String, nullable=False)


class Chat(Base):
    __tablename__ = "chats"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    title = Column(String, default="New Chat")
    created_at = Column(DateTime, default=datetime.utcnow)


class Message(Base):
    __tablename__ = "messages"
    id = Column(Integer, primary_key=True, index=True)
    chat_id = Column(Integer, ForeignKey("chats.id"))
    role = Column(String, nullable=False) 
    content = Column(Text, nullable=False)
    sources = Column(Text, default="[]")  
    created_at = Column(DateTime, default=datetime.utcnow)


class Feedback(Base):
    __tablename__ = "feedback"
    id = Column(Integer, primary_key=True, index=True)
    message_id = Column(Integer, ForeignKey("messages.id"))
    rating = Column(Integer, nullable=False)  
    comment = Column(Text, default="")
    created_at = Column(DateTime, default=datetime.utcnow)


def init_db():
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
