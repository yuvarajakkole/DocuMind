from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import shutil, uuid, os
from app.agents.extractor import ingest_pdf
from app.agents.pipeline import run_qa
from app.services.chroma_service import list_collections, delete_collection
from app.core.config import settings

app = FastAPI(title="DocuMind API", description="Multi-Agent Document Intelligence and Q&A", version="1.0.0")

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

UPLOAD_DIR = "/tmp/documind_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

class QARequest(BaseModel):
    document_id: str
    question: str
    verify: Optional[bool] = True

@app.get("/health")
async def health():
    return {"status": "ok", "service": "documind"}

@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    document_id = str(uuid.uuid4())
    pdf_path = os.path.join(UPLOAD_DIR, f"{document_id}.pdf")
    with open(pdf_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    chunk_count = await ingest_pdf(document_id, pdf_path)
    os.remove(pdf_path)
    return {"document_id": document_id, "filename": file.filename, "chunks_indexed": chunk_count}

@app.post("/api/qa")
async def question_answer(request: QARequest):
    result = await run_qa(request.document_id, request.question)
    if result.get("error"):
        raise HTTPException(status_code=500, detail=result["error"])
    return result

@app.get("/api/documents")
async def list_documents():
    collections = list_collections()
    return {"documents": collections, "count": len(collections)}

@app.delete("/api/documents/{document_id}")
async def delete_document(document_id: str):
    try:
        delete_collection(document_id)
        return {"status": "deleted", "document_id": document_id}
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))
