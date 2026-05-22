import chromadb
from app.core.config import settings

_client = None

def get_client():
    global _client
    if _client is None:
        _client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
    return _client

def get_or_create_collection(document_id: str):
    client = get_client()
    safe_name = f"doc_{document_id.replace('-', '_')}"
    return client.get_or_create_collection(name=safe_name, metadata={"hnsw:space": "cosine"})

def list_collections():
    return [c.name for c in get_client().list_collections()]

def delete_collection(document_id: str):
    client = get_client()
    safe_name = f"doc_{document_id.replace('-', '_')}"
    client.delete_collection(safe_name)
