"""Flask backend — API layer for the RAG educational chatbot.

APIs:
  POST /api/upload              upload + ingest a document
  GET  /api/documents           list ingested documents
  DELETE /api/documents/<id>    remove a document's chunks
  POST /api/ask                 {question, top_k?, document_name?} -> answer+sources
  GET  /api/history | DELETE /api/history   conversation history
  GET  /api/config | POST /api/config       chunk_size / overlap / top_k
  GET  /api/stats | GET /health

Run:  python app.py   ->  http://127.0.0.1:5000
"""
import os
import traceback
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))  # read .env (API keys etc.) — never hard-code secrets

from backend import config
from backend.document_processor import allowed_file
from backend.embeddings import EmbeddingModel
from backend.vector_store import VectorStore
from backend.rag_pipeline import RAGPipeline
from backend.llm import LLMClient

app = Flask(__name__)
app.secret_key = config.SECRET_KEY
app.config["UPLOAD_FOLDER"] = config.UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(config.CHROMA_DIR, exist_ok=True)

# Singletons: embedding model loads once (slow), reused per request.
print("Loading embedding model. (first run downloads ~80MB)")
pipeline = RAGPipeline(
    vector_store=VectorStore(),
    embedding_model=EmbeddingModel(),
    llm_client=LLMClient(),
)
try:
    pipeline.embeddings.embed_texts(["warmup"])
    print("Embedding model ready.")
except Exception as e:
    print(f"Embedding model preload failed: {e} (will retry on first upload)")


# Index bundled/existing uploads once on startup when the index is empty.
# A marker prevents deleted documents from being restored on every restart.
marker = os.path.join(config.CHROMA_DIR, ".initial_import_done")
if not os.path.exists(marker):
    failed = False
    indexed = {d["document_name"] for d in pipeline.store.list_documents()}
    for filename in sorted(os.listdir(config.UPLOAD_FOLDER)):
        path = os.path.join(config.UPLOAD_FOLDER, filename)
        if not os.path.isfile(path) or not allowed_file(filename) or filename in indexed:
            continue
        try:
            info = pipeline.ingest(path, filename)
            print(f"Indexed {filename}: {info['chunks']} chunks")
        except Exception as exc:
            failed = True
            print(f"Could not index {filename}: {exc}")
    if not failed:
        with open(marker, "w", encoding="utf-8") as handle:
            handle.write("done\n")


# ---------------------------------------------------------------- pages
@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify({"status": "ok", "chunks": pipeline.store.count(),
                    "llm": pipeline.llm.provider_name})


# ---------------------------------------------------------------- documents
@app.post("/api/upload")
def upload():
    """Secure file upload + full RAG ingest (extract/chunk/embed/store)."""
    if "file" not in request.files:
        return jsonify({"error": "No file part. Use form field 'file'."}), 400
    f = request.files["file"]
    if not f or f.filename == "":
        return jsonify({"error": "No file selected."}), 400
    if not allowed_file(f.filename):
        return jsonify({"error": "Only PDF, TXT, MD, DOCX files are allowed."}), 400

    filename = secure_filename(f.filename)  # strip path traversal etc.
    if not filename or not allowed_file(filename):
        return jsonify({"error": "Use a filename with letters or numbers and a supported extension."}), 400
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    # Avoid overwriting: suffix duplicates.
    base, ext = os.path.splitext(save_path)
    i = 1
    while os.path.exists(save_path):
        save_path = f"{base}_{i}{ext}"
        filename = os.path.basename(save_path)
        i += 1
    f.save(save_path)

    # Optional per-upload overrides from the settings panel.
    try:
        cs = request.form.get("chunk_size", type=int)
        ov = request.form.get("chunk_overlap", type=int)
        if cs or ov is not None:
            pipeline.update_settings(
                chunk_size=cs or pipeline.chunk_size,
                chunk_overlap=ov if ov is not None else pipeline.chunk_overlap)
        info = pipeline.ingest(save_path, filename)
        return jsonify({"message": f"'{filename}' processed successfully.", **info}), 201
    except Exception as e:
        traceback.print_exc()
        # Don't leave a broken upload on disk.
        if os.path.exists(save_path):
            os.remove(save_path)
        return jsonify({"error": str(e)}), 422


@app.get("/api/documents")
def list_docs():
    return jsonify({"documents": pipeline.store.list_documents(),
                    "total_chunks": pipeline.store.count()})


@app.delete("/api/documents/<doc_id>")
def delete_doc(doc_id):
    removed = pipeline.store.delete_document(doc_id)
    if not removed:
        return jsonify({"error": "Document not found."}), 404
    return jsonify({"message": f"Deleted {removed} chunks.", "removed": removed})


# ---------------------------------------------------------------- Q&A
@app.post("/api/ask")
def ask():
    """Body: {question: str, top_k?: int, document_name?: str}"""
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict) or not isinstance(data.get("question"), str):
        return jsonify({"error": "Field question must be a string."}), 400
    question = data["question"].strip()
    if not question:
        return jsonify({"error": "Field 'question' is required."}), 400
    if len(question) > 2000:
        return jsonify({"error": "Question too long (max 2000 chars)."}), 400
    try:
        entry = pipeline.answer(
            question,
            top_k=data.get("top_k"),
            document_name=data.get("document_name") or None,
        )
        return jsonify(entry)
    except (ValueError, TypeError) as e:  # expected errors: no docs, empty store…
        return jsonify({"error": str(e)}), 400
    except Exception:
        traceback.print_exc()
        return jsonify({"error": "Failed to generate answer. Try again."}), 500


# ---------------------------------------------------------------- history
@app.get("/api/history")
def get_history():
    return jsonify({"history": pipeline.get_history()})


@app.delete("/api/history")
def clear_history():
    pipeline.clear_history()
    return jsonify({"message": "Chat history cleared."})


# ---------------------------------------------------------------- config/stats
@app.get("/api/config")
def get_config():
    return jsonify(pipeline.get_settings())


@app.post("/api/config")
def set_config():
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({"error": "Expected a JSON object."}), 400
    try:
        values = {k: int(data[k]) for k in ("chunk_size", "chunk_overlap", "top_k") if data.get(k) is not None}
        return jsonify(pipeline.update_settings(**values))
    except (ValueError, TypeError, OverflowError):
        return jsonify({"error": "Settings must be integers."}), 400


@app.get("/api/stats")
def stats():
    return jsonify({"documents": pipeline.store.list_documents(),
                    "total_chunks": pipeline.store.count(),
                    "settings": pipeline.get_settings()})


# ---------------------------------------------------------------- errors
@app.errorhandler(413)
def too_large(_e):
    return jsonify({"error": f"File too large (max {config.MAX_UPLOAD_MB} MB)."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000,
            debug=(config.FLASK_ENV == "development"), use_reloader=False)
