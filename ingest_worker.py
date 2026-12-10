"""
Isolated two-phase PDF ingestion worker for 512MB RAM environments (Render Free tier).
Running `extract` and `embed` in separate short-lived subprocesses ensures 100% of
PyMuPDF, RapidOCR, and ONNXMiniLM memory is returned to the OS after each phase.
"""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from models import SessionLocal
import ingest


def main():
    if len(sys.argv) < 4:
        print("Usage: python ingest_worker.py <extract|embed> <doc_id> <path1> [path2]")
        sys.exit(1)

    mode = sys.argv[1]
    doc_id = int(sys.argv[2])

    db = SessionLocal()
    try:
        if mode == "extract":
            if len(sys.argv) < 5:
                raise ValueError("extract requires <doc_id> <file_path> <out_json>")
            file_path = sys.argv[3]
            out_json = sys.argv[4]
            ingest.extract_pdf_chunks_to_json(doc_id, file_path, out_json, db)
            print(f"[ingest_worker] extract completed for doc_id={doc_id}", flush=True)
        elif mode == "embed":
            in_json = sys.argv[3]
            ingest.embed_json_chunks(doc_id, in_json, db)
            print(f"[ingest_worker] embed completed for doc_id={doc_id}", flush=True)
        else:
            raise ValueError(f"Unknown worker mode: {mode}")
    except Exception as exc:
        print(f"[ingest_worker] {mode} failed for doc_id={doc_id}: {exc}", flush=True)
        sys.exit(1)
    finally:
        db.close()


if __name__ == "__main__":
    main()
