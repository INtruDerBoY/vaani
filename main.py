import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from models import DATA_DIR, init_db
import auth
import rag
import admin


load_dotenv()


init_db()
auth.seed_admin_from_env()

app = FastAPI(title="CSJMU Vaani API")

allowed_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "https://renderer-shirt-chihuahua.ngrok-free.dev",
    "http://renderer-shirt-chihuahua.ngrok-free.dev",
]
frontend_url = os.getenv("FRONTEND_URL", "").strip().rstrip("/")
if frontend_url:
    allowed_origins.append(frontend_url)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=r"^https?://(.*\.ngrok-free\.(dev|app)|.*\.vercel\.app)$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(auth.router)


app.include_router(rag.router)


app.include_router(admin.router)

from fastapi.staticfiles import StaticFiles
upload_dir = os.path.join(DATA_DIR, "uploads")
os.makedirs(upload_dir, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=upload_dir), name="uploads")


@app.api_route("/", methods=["GET", "HEAD"])
def root():
    return {"message": "CSJMU Vaani API is running"}


@app.api_route("/health", methods=["GET", "HEAD"])
def health_check():
    """Lightweight keep-alive endpoint for uptime monitors (supports GET and HEAD)."""
    return {"status": "ok"}
