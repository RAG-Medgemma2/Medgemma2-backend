from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    status: str
    database: str
    chat_model: str
    embedding_model: str


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    content_type: str | None = None
    file_size: int
    chunk_count: int
    created_at: datetime


class DeleteDocumentResponse(BaseModel):
    status: str
    id: str
    filename: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000, description="Medical question in Thai or English")
    top_k: int = Field(default=4, ge=1, le=20, description="Number of top similar chunks to retrieve")


class Citation(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    snippet: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
