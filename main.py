from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from models import init_db
import auth
import rag
import admin


load_dotenv()


init_db()

app = FastAPI(title="CSJMU Vaani API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "https://renderer-shirt-chihuahua.ngrok-free.dev",
        "http://renderer-shirt-chihuahua.ngrok-free.dev",
    ],
    allow_origin_regex=r"^https?://.*\.ngrok-free\.(dev|app)$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(auth.router)


app.include_router(rag.router)


app.include_router(admin.router)

import os
from fastapi.staticfiles import StaticFiles
os.makedirs("uploads", exist_ok=True)
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")


@app.get("/")
def root():
    return {"message": "CSJMU Vaani API is running"}
