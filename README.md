# CSJMU Vaani — AI Campus Assistant

**CSJMU Vaani** is a multilingual Retrieval-Augmented Generation (RAG) chatbot built for **UIET, Chhatrapati Shahu Ji Maharaj University (CSJMU), Kanpur**. It answers student queries about admissions, fee structures, scholarships, hostel rules, syllabi, and academic calendars strictly from official college PDF circulars and documents—with page-level citations and support for **English**, **Hindi (हिन्दी)**, and **Hinglish**.

---

## Key Features

- **Multilingual Understanding & Response (`Auto`, `English`, `हिन्दी`, `Hinglish`):**
  - Automatically detects script/language or enforces a user-selected language.
  - Expands user queries into **bilingual search keywords (English + Hindi Devanagari)** via [`query_optimizer.py`](query_optimizer.py) so English-centric embeddings reliably retrieve Hindi notices and vice versa.
- **Multi-Turn Conversation Memory:**
  - Maintains the last 6 conversation turns from SQLite to resolve follow-up questions and pronouns cleanly.
- **Conversational Intent Detection:**
  - Handles greetings (`hi`, `namaste`), wellbeing checks (`how are you`, `kaise ho`), identity (`who are you`), thanks, and farewells naturally without triggering false document-not-found fallbacks.
- **Scanned Hindi & English PDF Ingestion + OCR Fallback:**
  - Uses **PyMuPDF** for native text extraction and automatically falls back to **RapidOCR** (`monkt/paddleocr-onnx` Hindi Devanagari model) on scanned images or corrupted/mojibake PDF pages.
  - Preserves complete notice tables up to **2,200 characters** as single chunks, and uses a **1,800-character** sliding window with **250-character overlap** for dense pages.
- **Strict Grounding & Security Guardrails:**
  - Filters retrieved chunks using a ChromaDB cosine distance threshold (`SIMILARITY_THRESHOLD = 0.75`) and instructs the LLM to answer strictly from verified context with document name and page citations.
  - Enforces input/output guardrails in [`guardrails.py`](guardrails.py) (prompt-injection & jailbreak blocking, credential/PII protection, indirect PDF injection sanitization, secret/HTML output filtering, and per-user/login rate limiting).
- **Admin Dashboard & Background Processing:**
  - Role-protected admin panel for uploading PDFs (`category`, `department`, `year`), monitoring asynchronous ingestion status (`queued` → `processing` → `ready` / `failed`), deleting documents + vectors, and viewing usage/feedback statistics.
- **LangSmith Observability:**
  - Instrumented with `@traceable` decorators across query translation, bilingual query generation, ChromaDB retrieval, Groq LLM calls, and the end-to-end RAG chain.
- **Polished Chat UI:**
  - React + Vite frontend with formatted Markdown responses (headings, bold dates/fees, bullet/numbered lists, inline document citation badges), animated thinking indicator, persistent chat threads, and mobile-friendly sidebar.

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend** | React 18, Vite 5, Vanilla CSS |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2 |
| **Database** | SQLite (`app.db`) via SQLAlchemy ORM |
| **Vector Store & Embeddings** | ChromaDB (`chroma_db/`, cosine space, default `all-MiniLM-L6-v2`) |
| **PDF & OCR** | PyMuPDF (`pymupdf`), RapidOCR (`rapidocr-onnxruntime` + HuggingFace Hindi ONNX model) |
| **LLM Inference** | Groq API (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b` with fallback) |
| **Observability** | LangSmith (`langsmith`) |
| **Authentication** | JWT (`PyJWT`, HS256, 24h expiry) & `bcrypt` password hashing |

---

## Project Structure

```text
d:\minor\
├── main.py                  # FastAPI entry point, CORS middleware, router mounting, /uploads static mount
├── models.py                # SQLAlchemy ORM models (User, Document, Chunk, Chat, Message, Feedback) & SQLite setup
├── auth.py                  # /auth routes (register, login, me), bcrypt hashing, JWT & role dependencies
├── admin.py                 # /admin routes (upload PDF with magic-byte/size checks, list, delete, stats)
├── ingest.py                # PDF extraction, Hindi RapidOCR fallback, text cleaning, chunking & ChromaDB indexing
├── rag.py                   # /chats and /messages FastAPI router & request schemas
├── rag_engine.py            # Core RAG chain: guardrails, intent check, retrieval, filtering & Groq inference
├── guardrails.py            # Input/output guardrails, PDF prompt-injection sanitization & rate limiting
├── query_optimizer.py       # Bilingual keyword generation & Hinglish/Hindi query translation
├── prompts.py               # Multilingual system prompts, conversational replies, fallbacks & threshold config
├── requirements.txt         # Python dependencies
├── package.json             # Root npm helper scripts forwarding to frontend/
├── .env                     # Environment variables (not committed with secrets)
├── uploads/                 # Stored PDF documents
├── chroma_db/               # Persistent ChromaDB vector store
├── app.db                   # Persistent SQLite database
└── frontend/
    ├── index.html           # HTML entry point & page title
    ├── package.json         # Frontend dependencies & Vite scripts
    ├── vite.config.js       # Vite dev server (:5173), ngrok allowedHosts & API proxy to :8000
    ├── public/              # Static public assets (logo.png, base PDFs)
    └── src/
        ├── main.jsx         # React DOM mount
        ├── App.jsx          # Global auth/session state, chat list & tab routing
        ├── Login.jsx        # Sign in & sign up (student / admin) forms
        ├── Sidebar.jsx      # Navigation drawer, chat list & Admin Panel switcher
        ├── Chat.jsx         # Interactive chat UI, language selector & formatted message renderer
        ├── Admin.jsx        # PDF upload form, ingestion polling & analytics dashboard
        └── index.css        # Application styles, responsive drawer & message formatting
```

---

## Getting Started

### Prerequisites

- **Python 3.10+** (project tested with Python 3.14 in `myenv/`)
- **Node.js 18+** and **npm**
- A **Groq API key** from [console.groq.com](https://console.groq.com)
- *(Optional)* A **LangSmith API key** from [smith.langchain.com](https://smith.langchain.com) for tracing

### 1. Backend Setup

1. Create and activate a Python virtual environment (or use the existing `myenv`):

   **Windows (PowerShell):**
   ```powershell
   python -m venv myenv
   .\myenv\Scripts\Activate.ps1
   ```

   **macOS / Linux:**
   ```bash
   python3 -m venv myenv
   source myenv/bin/activate
   ```

2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Configure environment variables in a `.env` file at the project root:
   ```env
   GROQ_API_KEY="your_groq_api_key_here"
   SECRET_KEY="replace_with_a_strong_random_secret_key"

   # Optional: LangSmith Observability & Tracing
   LANGCHAIN_TRACING_V2=true
   LANGCHAIN_ENDPOINT="https://api.smith.langchain.com"
   LANGCHAIN_API_KEY="your_langsmith_api_key_here"
   LANGCHAIN_PROJECT="csjmu-vaani"
   ```

4. Start the FastAPI server:
   ```bash
   uvicorn main:app --reload --host 127.0.0.1 --port 8000
   ```
   The API will be available at `http://127.0.0.1:8000` (interactive docs at `http://127.0.0.1:8000/docs`).

### 2. Frontend Setup

1. Install frontend dependencies:
   ```bash
   cd frontend
   npm install
   ```

2. Start the Vite development server:
   ```bash
   npm run dev
   ```
   *(Alternatively, from the project root you can run `npm run dev` or `npm start`.)*

3. Open the app in your browser at `http://localhost:5173`.
   Vite automatically proxies `/auth`, `/chats`, `/messages`, `/admin`, and `/uploads` requests to `http://127.0.0.1:8000`.

### 3. Production Build (Frontend)

```bash
cd frontend
npm run build
```
Outputs the production bundle into `frontend/dist/`.

---

## Architecture Overview

### Question-Answering Flow
1. User sends a question in `Chat.jsx` (`POST /chats/{chat_id}/ask` with `question` and `language`).
2. `rag.py` loads up to the last 6 messages from SQLite for conversation memory and invokes `generate_rag_answer()` in `rag_engine.py`.
3. `detect_conversational_intent()` checks for greetings, wellbeing queries, identity questions, thanks, or farewells and returns an immediate localized reply if matched.
4. Otherwise, `query_optimizer.py` calls Groq to produce concise English + Hindi Devanagari search keywords.
5. `ingest.query_similar_chunks()` searches ChromaDB (filtering by auto-detected category such as `Scholarships` or `Academics` when applicable), deduplicates results by best cosine distance, and retains chunks with `distance <= 0.75`.
6. If valid chunks exist, Groq generates a grounded, cited response following the target language and formatting guidelines; otherwise, a localized fallback message is returned.

### Document Ingestion Flow
1. An authenticated admin uploads a PDF from `Admin.jsx` (`POST /admin/documents`).
2. `admin.py` validates the JWT (`require_admin`), `.pdf` extension, `%PDF-` magic header bytes, non-empty size, and 25 MB upload limit.
3. The file is saved to `uploads/`, any previous version with the same filename has its vectors removed, and `process_pdf()` runs in a FastAPI background task.
4. `ingest.py` processes each page, triggers RapidOCR (Hindi model) if native extraction fails or contains mojibake, cleans OCR artifacts, chunks text, indexes vectors into `chroma_db/`, and updates the SQLite `Document` status to `ready`.

---

## API Endpoints

### Authentication (`/auth`)
- `POST /auth/register` — Register a user (`name`, `email`, `password`, `role`: `student` or `admin`)
- `POST /auth/login` — Authenticate and receive a Bearer JWT token
- `GET /auth/me` — Fetch the currently authenticated user's profile

### Chats & RAG (`/chats`, `/messages`)
- `POST /chats` — Create a new chat session
- `GET /chats` — List chats for the current user
- `GET /chats/{chat_id}/messages` — Get message history for a chat
- `DELETE /chats/{chat_id}` — Delete a chat and its messages
- `POST /chats/{chat_id}/ask` — Ask a question (`question`, `category`, `language`: `auto` | `en` | `hi` | `hinglish`)
- `POST /messages/{message_id}/feedback` — Submit thumbs up/down (`rating`: `1` | `-1`, `comment`)

### Admin (`/admin`, requires `admin` role)
- `POST /admin/documents` — Upload and queue a PDF for ingestion (`file`, `category`, `department`, `year`)
- `GET /admin/documents` — List all uploaded documents and their processing status
- `DELETE /admin/documents/{doc_id}` — Delete a document, its SQLite records, and its ChromaDB vectors
- `GET /admin/stats` — Get total documents, chunks, questions asked, and feedback counts
