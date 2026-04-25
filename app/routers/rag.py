from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List

from app.core.database import get_db
from app.models.models import IndexedDocument
from app.schemas.schemas import (
    IndexRequest, SearchRequest, SearchResponse,
    ChunkResult, IndexedDocOut,
)
from app.services import rag_service

router = APIRouter(prefix="/rag", tags=["RAG — Semantic Search"])


@router.post("/index-document", response_model=IndexedDocOut, status_code=201,
             summary="Chunk document, generate embeddings, store in vector DB")
def index_document(payload: IndexRequest, db: Session = Depends(get_db)):
    
    chunk_count = rag_service.index_document(
        document_id=payload.document_id,
        title=payload.title,
        text=payload.content,
    )

    # Upsert metadata in SQLite
    existing = db.query(IndexedDocument).filter(
        IndexedDocument.document_id == payload.document_id
    ).first()

    if existing:
        existing.title = payload.title
        existing.content = payload.content
        existing.chunk_count = chunk_count
    else:
        doc = IndexedDocument(
            document_id=payload.document_id,
            title=payload.title,
            content=payload.content,
            chunk_count=chunk_count,
        )
        db.add(doc)

    db.commit()
    record = db.query(IndexedDocument).filter(
        IndexedDocument.document_id == payload.document_id
    ).first()
    return record


@router.delete("/remove-document/{document_id}", summary="Remove document embeddings from vector DB")
def remove_document(document_id: str, db: Session = Depends(get_db)):
    """Delete all vector embeddings for the given document ID."""
    removed = rag_service.remove_document(document_id)
    doc = db.query(IndexedDocument).filter(IndexedDocument.document_id == document_id).first()
    if doc:
        db.delete(doc)
        db.commit()
    if not removed and not doc:
        raise HTTPException(status_code=404, detail="Document not found in index")
    return {"message": f"Document '{document_id}' removed from index"}


@router.post("/search", response_model=SearchResponse, summary="Semantic search over indexed documents")
def semantic_search(payload: SearchRequest):
    
    results = rag_service.semantic_search(query=payload.query, top_k=payload.top_k)
    return SearchResponse(
        query=payload.query,
        results=[ChunkResult(**r) for r in results],
    )


@router.get("/context/{document_id}", summary="Retrieve all chunks for a document")
def get_context(document_id: str, db: Session = Depends(get_db)):
    
    chunks = rag_service.get_document_context(document_id)
    if not chunks:
        raise HTTPException(status_code=404, detail="No context found for this document")
    return {"document_id": document_id, "chunk_count": len(chunks), "chunks": chunks}


@router.get("/indexed-documents", response_model=List[IndexedDocOut], summary="List all indexed documents")
def list_indexed(db: Session = Depends(get_db)):
   
    return db.query(IndexedDocument).all()
