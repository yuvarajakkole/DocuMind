import fitz  # PyMuPDF
from app.services.chroma_service import get_or_create_collection
from app.core.config import settings
from langchain_openai import OpenAIEmbeddings
import hashlib

embeddings_model = OpenAIEmbeddings(openai_api_key=settings.openai_api_key)

def extract_chunks_from_pdf(pdf_path: str, chunk_size: int = 500, overlap: int = 50):
    """Extract text chunks from PDF using PyMuPDF."""
    doc = fitz.open(pdf_path)
    chunks = []
    for page_num, page in enumerate(doc):
        text = page.get_text("text").strip()
        if not text:
            continue
        # Simple chunking by character count with overlap
        for i in range(0, len(text), chunk_size - overlap):
            chunk = text[i:i + chunk_size]
            if len(chunk.strip()) > 50:
                chunks.append({"text": chunk, "page": page_num + 1, "char_offset": i})
    doc.close()
    return chunks

async def ingest_pdf(document_id: str, pdf_path: str) -> int:
    chunks = extract_chunks_from_pdf(pdf_path)
    if not chunks:
        return 0
    collection = get_or_create_collection(document_id)
    texts = [c["text"] for c in chunks]
    chunk_embeddings = embeddings_model.embed_documents(texts)
    ids = [hashlib.md5(f"{document_id}_{i}".encode()).hexdigest() for i in range(len(chunks))]
    metadatas = [{"page": c["page"], "doc_id": document_id} for c in chunks]
    collection.add(embeddings=chunk_embeddings, documents=texts, metadatas=metadatas, ids=ids)
    return len(chunks)

async def extractor_node(state: dict) -> dict:
    """LangGraph node: retrieves top chunks for the question from ChromaDB."""
    try:
        collection = get_or_create_collection(state["document_id"])
        query_embedding = embeddings_model.embed_query(state["question"])
        results = collection.query(query_embeddings=[query_embedding], n_results=5)
        chunks = [
            {"text": doc, "metadata": meta}
            for doc, meta in zip(results["documents"][0], results["metadatas"][0])
        ]
        return {**state, "chunks": chunks}
    except Exception as e:
        return {**state, "error": str(e)}
