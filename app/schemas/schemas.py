from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime


class IndexRequest(BaseModel):
    document_id: str
    title: str
    content: str       


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5     


class ChunkResult(BaseModel):
    document_id: str
    title: str
    chunk_text: str
    score: float


class SearchResponse(BaseModel):
    query: str
    results: List[ChunkResult]


class IndexedDocOut(BaseModel):
    document_id: str
    title: str
    chunk_count: int
    indexed_at: datetime

    class Config:
        from_attributes = True
