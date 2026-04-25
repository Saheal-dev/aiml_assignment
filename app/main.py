from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.database import engine
from app.models.models import Base
from app.routers import rag

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="RAG Financial Search API",
    description="""
## RAG-Powered Financial Document Search
AI-powered semantic search over financial documents using embeddings and reranking. 
    """,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(rag.router)


@app.get("/", tags=["Root"])
def root():
    return {
        "message": "RAG Financial Search API is running!",
        "docs": "/docs",
        "redoc": "/redoc",
    }
