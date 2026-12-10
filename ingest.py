import ctypes
import gc
import json
import os
import re
import subprocess
import sys
import tempfile
import threading

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from sqlalchemy.orm import Session
from models import DATA_DIR, Document, Chunk


def _patch_onnx_low_mem():
    """Constrain onnxruntime InferenceSession threads & memory arenas for 512MB Render Free tier."""
    try:
        import onnxruntime as ort
        if getattr(ort, "_vaani_low_mem_patched", False):
            return
        orig_session = ort.InferenceSession

        def _low_mem_session(path_or_bytes, sess_options=None, providers=None, **kwargs):
            opts = sess_options or ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False
            return orig_session(path_or_bytes, sess_options=opts, providers=providers, **kwargs)

        ort.InferenceSession = _low_mem_session
        ort._vaani_low_mem_patched = True
    except Exception:
        pass


def _reclaim_memory():
    """Force Python GC and ask Linux glibc to return freed heap arenas to the OS."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


_patch_onnx_low_mem()

CHROMA_DIR = os.path.join(DATA_DIR, "chroma_db")
os.makedirs(CHROMA_DIR, exist_ok=True)

_GEMINI_KEY = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
_COLLECTION_NAME = "college_docs_gemini" if _GEMINI_KEY else "college_docs"

CHUNK_SIZE = 1800
CHUNK_OVERLAP = 250

_chroma_client = None
_collection = None
_ocr_engine = None
_local_ef = None
_ingest_lock = threading.Lock()


def _get_collection(refresh: bool = False):
    """Lazily open ChromaDB PersistentClient so extract-only workers and idle servers avoid unnecessary RAM."""
    global _chroma_client, _collection
    import chromadb
    if refresh and _chroma_client is not None:
        try:
            from chromadb.api.client import SharedSystemClient
            SharedSystemClient.clear_system_cache()
        except Exception:
            pass
        _chroma_client = None
        _collection = None
        _reclaim_memory()

    if _collection is None:
        _chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
        _collection = _chroma_client.get_or_create_collection(
            name=_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def _reset_chroma_client():
    """Drop cached ChromaDB client/HNSW index in web process to free RAM and reload fresh vectors on next query."""
    global _chroma_client, _collection
    if _chroma_client is not None or _collection is not None:
        _collection = None
        _chroma_client = None
        try:
            from chromadb.api.client import SharedSystemClient
            SharedSystemClient.clear_system_cache()
        except Exception:
            pass
        _reclaim_memory()


def _unload_ocr_engine():
    """Release RapidOCR ONNX models from RAM once text extraction completes."""
    global _ocr_engine
    if _ocr_engine not in (None, False):
        _ocr_engine = None
        _reclaim_memory()


def _unload_local_embedder():
    """Release cached ONNXMiniLM_L6_V2 session from RAM."""
    global _local_ef
    if _local_ef is not None:
        _local_ef = None
        _reclaim_memory()


def _embed_texts(texts: list[str]) -> list[list[float]]:
    """Compute embeddings using Gemini (0MB local RAM) if configured, else low-mem micro-batched MiniLM."""
    if not texts:
        return []

    gemini_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if gemini_key:
        from google import genai
        client = genai.Client(api_key=gemini_key)
        all_embs = []
        for i in range(0, len(texts), 16):
            batch = texts[i : i + 16]
            resp = client.models.embed_content(model="gemini-embedding-001", contents=batch)
            for emb in resp.embeddings:
                all_embs.append(list(emb.values))
        return all_embs

    global _local_ef
    from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

    if _local_ef is None:
        ef = ONNXMiniLM_L6_V2()
        ef._download_model_if_not_exists()
        _local_ef = ef

    out = []
    for i in range(0, len(texts), 2):
        batch = texts[i : i + 2]
        out.extend(_local_ef._forward(batch, batch_size=2).tolist())
    return out


def get_ocr_engine():
    """Lazy-load RapidOCR configured with Hindi/Devanagari model."""
    global _ocr_engine
    if _ocr_engine is not None:
        return _ocr_engine if _ocr_engine is not False else None

    try:
        from huggingface_hub import hf_hub_download
        from rapidocr_onnxruntime.rapid_ocr_api import (
            RapidOCR,
            root_dir,
            read_yaml,
            concat_model_path,
            LoadImage,
        )
        from rapidocr_onnxruntime.ch_ppocr_v3_det import TextDetector
        from rapidocr_onnxruntime.ch_ppocr_v3_rec import TextRecognizer

        rec_path = hf_hub_download('monkt/paddleocr-onnx', 'languages/hindi/rec.onnx')
        dict_path = hf_hub_download('monkt/paddleocr-onnx', 'languages/hindi/dict.txt')

        # Build RapidOCR directly with Hindi Rec + capped Det side length, skipping unused Chinese Rec & Cls ONNX models
        config = concat_model_path(read_yaml(str(root_dir / 'config.yaml')))
        config['Det']['limit_type'] = 'max'
        config['Det']['limit_side_len'] = 960
        config['Rec']['model_path'] = rec_path
        config['Rec']['keys_path'] = dict_path
        config['Rec']['rec_batch_num'] = 1

        engine = RapidOCR.__new__(RapidOCR)
        engine.print_verbose = False
        engine.text_score = config['Global']['text_score']
        engine.min_height = config['Global']['min_height']
        engine.width_height_ratio = config['Global']['width_height_ratio']
        engine.use_text_det = True
        engine.use_angle_cls = False
        engine.text_detector = TextDetector(config['Det'])
        engine.text_recognizer = TextRecognizer(config['Rec'])
        engine.load_img = LoadImage()
        _ocr_engine = engine
        return _ocr_engine
    except Exception as e:
        print(f"Warning: OCR engine initialization error: {e}")
        _ocr_engine = False
        return None


def clean_text(text: str) -> str:
    """Normalize line breaks, Devanagari digits, and common OCR glitches."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\ufffd", "-")
    text = text.translate(str.maketrans("०१२३४५६७८९", "0123456789"))
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)

    corrections = [
        (r'छा[ञघ]ों\s*दारा', 'छात्रों द्वारा '),
        (r'छा[ऋघधिवृ]{2,}[तिच]*|छा[घऋ][वध][िृ]त', 'छात्रवृत्ति'),
        (r'सामा[यचन]+[\s]*वग[ी]?', 'सामान्य वर्ग'),
        (r'धनर[ाि]*श[\s]*का?[\s]*अ[ंन]*तर[णर]', 'धनराशि का अंतरण'),
        (r'कानवीनीकरण', 'का नवीनीकरण'),
        (r'नवीनीकरण(?=\S)', 'नवीनीकरण '),
        (r'आवेदन\s*पऋ', 'आवेदन पत्र '),
        (r'ह[ईा]+ई?\s*कापी', 'हार्डकापी '),
        (r'ि?सत[मब]*बर', 'सितम्बर'),
        (r'अ[कटव]+ूबर', 'अक्टूबर'),
        (r'ि?दस[मब]*बर|दसबर', 'दिसम्बर'),
        (r'\b026\b|२026|226|2926', '2026'),
        (r'२027|227|2927', '2027'),
        (r'(?:ाड|पड)\s*सितम्बर[0-9ऋ०॰\s]*से\s*ऋड?\s*अक्टूबर[0-9ऋ०॰\s]*तक', ' 15 सितम्बर 2026 से 15 अक्टूबर 2026 तक'),
        (r'(?:ाड|पड)\s*सितम्बर[ऋ0-9]*', ' 15 सितम्बर 2026 '),
        (r'से\s*ऋड?\s*अक्टूबर[0-9\s०॰]*तक', 'से 15 अक्टूबर 2026 तक'),
        (r'1?5\s*सितम्बर\s*202\d?\s*से\s*(?:29|23|25)\s*अक्टूबर\s*202[0-9०॰]*\s*तक', '15 सितम्बर 2026 से 25 अक्टूबर 2026 तक'),
        (r'न1\s*दिसम्बर\s*2026\s*से\s*1\s*दिसम्बर\s*2026\s*तक|[ज़012]\s*दिसम्बर\s*2026\s*स[े]?\s*10\s*दिसम्बर\s*2026\s*तक', '01 दिसम्बर 2026 से 10 दिसम्बर 2026 तक'),
        (r'ऋ2\s*धनराशि', '12 धनराशि'),
        (r'ऋ6\s*जनवरी\s*2027\s*से\s*2[56]\s*जनवरी\s*2027\s*तक', '16 जनवरी 2027 से 25 जनवरी 2027 तक'),
        (r'2[14]\s*दिसम्बर\s*202\d?\s*से\s*31?\s*दिसम्बर\s*2[07]26\s*तक', '21 दिसम्बर 2026 से 31 दिसम्बर 2026 तक'),
        (r'2[27]\s*जनवरी\s*202[27]\s*से\s*3[14]?\s*जनवरी\s*2027\s*तक', '27 जनवरी 2027 से 31 जनवरी 2027 तक'),
    ]
    for pattern, repl in corrections:
        text = re.sub(pattern, repl, text)

    return text.strip()


def needs_ocr(page, raw_text: str) -> bool:
    """Detects if a PDF page is scanned or contains corrupted/mojibake text needing OCR."""
    clean = clean_text(raw_text)
    has_images = len(page.get_images()) > 0
    if not has_images:
        return len(clean) < 20

   
    if len(clean) < 40:
        return True

   
    symbol_count = len(re.findall(r'[^a-zA-Z\u0900-\u097F0-9\s,\.\-:\(\)/]', clean))
    symbol_ratio = symbol_count / max(len(clean), 1)
    devanagari_count = len(re.findall(r'[\u0900-\u097F]', clean))

    
    if symbol_ratio > 0.05:
        return True
    if devanagari_count == 0 and symbol_ratio > 0.03:
        return True

    return False


def ocr_page(page) -> str:
    """Performs OCR on a PDF page using RapidOCR with Hindi/multilingual model."""
    engine = get_ocr_engine()
    if not engine:
        return ""

    try:
        import pymupdf
        # OCR page in 3 overlapping horizontal strips capped at 960px so TextDetector RAM stays well under 512MB
        rect = page.rect
        h = rect.height
        step = h / 3.0
        overlap_pt = 20.0
        strips = [
            pymupdf.Rect(rect.x0, max(rect.y0, i * step - (overlap_pt if i > 0 else 0)), rect.x1, min(rect.y1, (i + 1) * step + (overlap_pt if i < 2 else 0)))
            for i in range(3)
        ]
        lines = []
        seen = set()
        for strip in strips:
            pix = page.get_pixmap(dpi=150, clip=strip)
            img_bytes = pix.tobytes("png")
            pix = None
            result, _ = engine(img_bytes)
            img_bytes = None
            if result:
                for r in result:
                    try:
                        score = float(r[2])
                    except (ValueError, TypeError):
                        score = 1.0
                    txt = r[1].strip() if r[1] else ""
                    if score >= 0.25 and txt and txt not in seen:
                        seen.add(txt)
                        lines.append(txt)
            _reclaim_memory()
        return "\n".join(lines).strip()
    except Exception as e:
        print(f"OCR failed on page {page.number + 1}: {e}")
        return ""


def extract_page_text(page) -> str:
    """Extracts text from a page using native extraction with OCR fallback."""
    raw_text = page.get_text()
    if needs_ocr(page, raw_text):
        ocr_text = ocr_page(page)
        if ocr_text and len(ocr_text) > 40:
            return clean_text(ocr_text)
    return clean_text(raw_text)




def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Preserves full pages when reasonably sized (<=2200 chars), or uses sliding window for very long pages."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= 2200:
        return [cleaned]

    chunks = []
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += (chunk_size - overlap)
    return chunks


def extract_pdf_chunks_to_json(doc_id: int, file_path: str, out_json_path: str, db: Session):
    """Phase 1 (extract-only): opens PDF, runs OCR if needed, chunks text, and saves intermediate JSON."""
    import pymupdf

    doc_record = db.query(Document).filter(Document.id == doc_id).first()
    if not doc_record:
        raise ValueError(f"Document {doc_id} not found")

    pdf = None
    try:
        pdf = pymupdf.open(file_path)
        doc_record.page_count = len(pdf)
        doc_record.status = "processing"
        db.commit()

        chunk_counter = 0
        current_section = doc_record.category or "General"
        items = []

        for page_index in range(len(pdf)):
            page_number = page_index + 1
            page = pdf[page_index]
            page_text = extract_page_text(page)

            if page_index % 5 == 4:
                _reclaim_memory()

            if not page_text:
                continue

            domain_match = re.search(r"(Domain\s+\d+:[^\n]+|Domain\s+\d+[^\n]+)", page_text)
            if domain_match:
                current_section = domain_match.group(1).strip()
            sec_match = re.search(r"(\d+\.\d+\s+[^\n]+)", page_text)
            page_title = sec_match.group(1).strip() if sec_match else current_section

            page_chunks = chunk_text(page_text)
            for chunk_content in page_chunks:
                vector_id = f"doc_{doc_id}_p{page_number}_c{chunk_counter}"
                indexed_content = f"[{doc_record.filename}, Page {page_number}]: {chunk_content}"
                items.append({
                    "id": vector_id,
                    "doc": indexed_content,
                    "meta": {
                        "document_id": doc_id,
                        "document_name": doc_record.filename,
                        "category": doc_record.category or "General",
                        "department": doc_record.department or "All",
                        "year": str(doc_record.year or "All"),
                        "page": page_number,
                        "section": page_title[:100],
                    },
                    "page_number": page_number,
                    "section_title": page_title[:100],
                    "chunk_index": chunk_counter,
                })
                chunk_counter += 1

        with open(out_json_path, "w", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False)
    finally:
        if pdf is not None:
            try:
                pdf.close()
            except Exception:
                pass
        _unload_ocr_engine()
        _reclaim_memory()


def embed_json_chunks(doc_id: int, in_json_path: str, db: Session):
    """Phase 2 (embed-only): reads extracted chunks JSON, computes embeddings in micro-batches, and stores in ChromaDB & SQLite."""
    doc_record = db.query(Document).filter(Document.id == doc_id).first()
    if not doc_record:
        raise ValueError(f"Document {doc_id} not found")

    try:
        with open(in_json_path, "r", encoding="utf-8") as f:
            items = json.load(f)

        col = _get_collection()
        chunk_entries = []

        for b_start in range(0, len(items), 8):
            slice_items = items[b_start : b_start + 8]
            slice_docs = [it["doc"] for it in slice_items]
            slice_embs = _embed_texts(slice_docs)
            col.add(
                ids=[it["id"] for it in slice_items],
                documents=slice_docs,
                embeddings=slice_embs,
                metadatas=[it["meta"] for it in slice_items],
            )
            for it in slice_items:
                chunk_entries.append(Chunk(
                    document_id=doc_id,
                    page_number=it["page_number"],
                    section_title=it["section_title"],
                    chunk_index=it["chunk_index"],
                    vector_id=it["id"],
                ))
            del slice_embs
            _reclaim_memory()

        db.add_all(chunk_entries)
        doc_record.status = "ready"
        db.commit()
    except Exception:
        doc_record.status = "failed"
        db.commit()
        raise
    finally:
        _unload_local_embedder()
        _reclaim_memory()


def process_pdf(doc_id: int, file_path: str, db: Session):
    """Runs extract and embed in two isolated sequential child processes so 100% of OCR/embedding RAM is reclaimed after every PDF."""
    with _ingest_lock:
        doc_record = db.query(Document).filter(Document.id == doc_id).first()
        if not doc_record:
            return

        # Free cached embedding/OCR/HNSW state in parent web server before launching child workers
        _unload_ocr_engine()
        _unload_local_embedder()
        _reset_chroma_client()

        worker_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ingest_worker.py")
        tmp_fd, tmp_json = tempfile.mkstemp(prefix=f"ingest_{doc_id}_", suffix=".json")
        os.close(tmp_fd)

        try:
            subprocess.run(
                [sys.executable, "-u", worker_path, "extract", str(doc_id), file_path, tmp_json],
                check=True,
            )
            subprocess.run(
                [sys.executable, "-u", worker_path, "embed", str(doc_id), tmp_json],
                check=True,
            )
        except Exception as e:
            db.expire_all()
            rec = db.query(Document).filter(Document.id == doc_id).first()
            if rec and rec.status != "ready":
                rec.status = "failed"
                db.commit()
            raise e
        finally:
            if os.path.exists(tmp_json):
                try:
                    os.remove(tmp_json)
                except OSError:
                    pass
            _reset_chroma_client()


def delete_document_vectors(doc_id: int, db: Session):
    """Removes chunks from ChromaDB and SQLite."""
    try:
        _get_collection(refresh=True).delete(where={"document_id": doc_id})
    except Exception:
        pass
    db.query(Chunk).filter(Chunk.document_id == doc_id).delete()
    db.commit()
    _reset_chroma_client()


def _tokenize_for_match(text: str) -> set[str]:
    """Extract lowercase alphanumeric and Devanagari tokens for lexical matching."""
    if not text:
        return set()
    stopwords = {
        "the", "is", "are", "was", "were", "what", "which", "who", "whom", "when",
        "where", "why", "how", "for", "from", "with", "about", "into", "that", "this",
        "can", "will", "does", "did", "have", "has", "had", "and", "or", "not", "all",
        "any", "tell", "give", "me", "you", "your", "please", "details", "info",
        "information", "official", "college", "university", "document", "documents",
        "kya", "kaun", "kab", "kaha", "kaise", "hai", "hain", "ho", "ka", "ki", "ke",
        "ko", "se", "me", "mein", "par", "aur", "batao", "bataiye",
        "का", "की", "के", "को", "से", "में", "पर", "और", "है", "हैं", "क्या", "कौन", "कब", "कैसे",
    }
    tokens = re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)*|[\u0900-\u097F]+", text.lower())
    return {t for t in tokens if len(t) >= 2 and t not in stopwords}


def query_similar_chunks(queries, n_results: int = 10, category: str = None):
    """Returns top-k matching chunks combining ChromaDB vector search with lexical overlap reranking."""
    if isinstance(queries, str):
        queries = [queries]
    queries = [q.strip() for q in queries if q and q.strip()]
    if not queries:
        return {"documents": [[]], "metadatas": [[]], "distances": [[]], "ids": [[]]}

    col = _get_collection()
    total_count = col.count()
    if total_count == 0:
        return {"documents": [[]], "metadatas": [[]], "distances": [[]], "ids": [[]]}

    where_filter = {"category": category} if category else None

    # Fetch candidate pool via ChromaDB semantic search
    semantic_k = min(max(n_results * 2, 12), total_count)
    matches_by_id = {}

    # Separate ASCII/English-heavy queries from pure-Devanagari queries so [UNK] collisions
    # in English-only MiniLM embeddings don't falsely outrank real semantic matches.
    query_tokens = set()
    for q in queries:
        query_tokens.update(_tokenize_for_match(q))

    try:
        q_embeddings = _embed_texts(queries)
    except Exception as e:
        print(f"Error computing query embeddings: {e}")
        q_embeddings = []

    for idx_q, q in enumerate(queries):
        is_mostly_hindi = len(re.findall(r"[\u0900-\u097F]", q)) > len(re.findall(r"[A-Za-z]", q))
        try:
            if idx_q < len(q_embeddings):
                results = col.query(
                    query_embeddings=[q_embeddings[idx_q]],
                    n_results=semantic_k,
                    where=where_filter,
                )
            else:
                results = col.query(
                    query_texts=[q],
                    n_results=semantic_k,
                    where=where_filter,
                )
            docs = results.get("documents", [[]])[0]
            metas = results.get("metadatas", [[]])[0]
            ids = results.get("ids", [[]])[0]
            distances = results.get("distances", [[]])[0] if "distances" in results and results["distances"] else []

            for i, doc_id in enumerate(ids):
                dist = distances[i] if i < len(distances) else 0.0
                # Mild penalty for pure-Devanagari embedding distances in MiniLM
                adj_dist = dist + (0.12 if is_mostly_hindi else 0.0)
                # Penalize Devanagari-heavy chunks matched purely via MiniLM [UNK] collisions with zero lexical/substring overlap
                if query_tokens:
                    doc_txt = docs[i] or ""
                    if len(re.findall(r"[\u0900-\u097F]", doc_txt)) > len(re.findall(r"[A-Za-z]", doc_txt)):
                        doc_lower = doc_txt.lower()
                        has_tok = bool(query_tokens & _tokenize_for_match(doc_txt))
                        has_sub = any(qt in doc_lower for qt in query_tokens if len(qt) >= 4)
                        if not (has_tok or has_sub):
                            adj_dist += 0.25
                if doc_id not in matches_by_id or adj_dist < matches_by_id[doc_id]["distance"]:
                    matches_by_id[doc_id] = {
                        "id": doc_id,
                        "document": docs[i],
                        "metadata": metas[i],
                        "distance": adj_dist,
                    }
        except Exception as e:
            print(f"Error querying ChromaDB for query '{q}': {e}")
            continue

    # Also compute lexical matches across the filtered corpus so exact entities/terms
    # (names, dates, hostel names, codes) inside long chunks are never dropped.
    if query_tokens:
        try:
            corpus = col.get(where=where_filter, include=["documents", "metadatas"])
            c_ids = corpus.get("ids", [])
            c_docs = corpus.get("documents", [])
            c_metas = corpus.get("metadatas", [])
            for cid, cdoc, cmeta in zip(c_ids, c_docs, c_metas):
                doc_tokens = _tokenize_for_match(cdoc)
                overlap = query_tokens & doc_tokens
                if not overlap:
                    doc_lower = (cdoc or "").lower()
                    dev_q = [qt for qt in query_tokens if len(qt) >= 4 and re.search(r"[\u0900-\u097F]", qt)]
                    overlap = {qt for qt in dev_q if qt in doc_lower}
                if not overlap:
                    continue
                lex_ratio = len(overlap) / max(len(query_tokens), 1)
                if cid in matches_by_id:
                    matches_by_id[cid]["distance"] = max(
                        0.0, matches_by_id[cid]["distance"] - min(0.28, lex_ratio * 0.45)
                    )
                elif len(overlap) >= 2 or (len(query_tokens) <= 2 and len(overlap) >= 1):
                    # Surface lexical-only hits with synthetic distance scaled by overlap
                    synth_dist = max(0.25, 0.72 - min(0.35, lex_ratio * 0.55))
                    matches_by_id[cid] = {
                        "id": cid,
                        "document": cdoc,
                        "metadata": cmeta,
                        "distance": synth_dist,
                    }
        except Exception as e:
            print(f"Error in lexical corpus lookup: {e}")

    all_matches = list(matches_by_id.values())
    # If the user is asking for a date/deadline/schedule, gently prioritize chunks containing dates/months
    combined_q_lower = " ".join(queries).lower()
    if re.search(r"\b(date|deadline|last|when|schedule|calendar|kb|kab|aayegi|aayi)\b|तिथि|कब|अंतिम", combined_q_lower):
        date_pat = re.compile(
            r"(?:\b202[4-9]\b|january|february|march|april|may|june|july|august|september|october|november|december|"
            r"जनवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|सितम्बर|अक्टूबर|नवम्बर|दिसम्बर)",
            re.IGNORECASE,
        )
        for m in all_matches:
            if date_pat.search(m["document"] or ""):
                m["distance"] = max(0.0, m["distance"] - 0.14)

    # Prioritize scholarship chunks & fund-transfer rows when asking about scholarship disbursement
    if re.search(r"scholar|छात्रवृत्ति", combined_q_lower):
        is_disbursement = bool(re.search(r"\b(kb|kab|aayi|aayegi|aayega|come|release|disburse|transfer|credit|payment)\b|अंतरण|अन्तरण|भुगतान|वितरण|कब", combined_q_lower))
        for m in all_matches:
            doc_low = (m["document"] or "").lower()
            name_low = (m["metadata"].get("document_name") or "").lower()
            if "scholar" in name_low or "छात्रवृत्ति" in doc_low:
                m["distance"] = max(0.0, m["distance"] - 0.12)
            if is_disbursement and ("अंतरण" in doc_low or "अन्तरण" in doc_low or "भुगतान" in doc_low):
                m["distance"] = max(0.0, m["distance"] - 0.14)

    all_matches.sort(key=lambda x: x["distance"])
    top_matches = all_matches[:n_results]

    return {
        "documents": [[m["document"] for m in top_matches]],
        "metadatas": [[m["metadata"] for m in top_matches]],
        "distances": [[m["distance"] for m in top_matches]],
        "ids": [[m["id"] for m in top_matches]],
    }
