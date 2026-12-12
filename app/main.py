from contextlib import asynccontextmanager
import logging

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db, init_db
from app.ingestion import chunk_text, extract_text, validate_filename
from app.llm import LLMProvider, get_llm_client
from app.models import Document, DocumentChunk
from app.rag import no_documents_answer, retrieve_similar_chunks
from app.schemas import (
    ChatRequest,
    ChatResponse,
    Citation,
    DeleteDocumentResponse,
    DocumentResponse,
    HealthResponse,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="MedGemma 2 Medical RAG API",
        description="Thai & English Medical RAG Backend powered by FastAPI, pgvector, and Ollama (medgemma2:e4b + bge-m3).",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse, tags=["Health"])
    def health_check(db: Session = Depends(get_db)) -> HealthResponse:
        settings = get_settings()
        try:
            db.execute(text("SELECT 1"))
            db_status = "connected"
        except Exception as exc:
            logger.error("Database health check failed: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Database connection unavailable.",
            ) from exc

        return HealthResponse(
            status="ok",
            database=db_status,
            chat_model=settings.chat_model,
            embedding_model=settings.embedding_model,
        )

    @app.post(
        "/api/documents",
        response_model=DocumentResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Documents"],
    )
    async def upload_document(
        file: UploadFile = File(...),
        db: Session = Depends(get_db),
        llm: LLMProvider = Depends(get_llm_client),
    ) -> DocumentResponse:
        settings = get_settings()
        filename = file.filename or ""

        try:
            validate_filename(filename)
            raw_bytes = await file.read()
            extracted_text = extract_text(raw_bytes, filename)
            chunks = chunk_text(
                extracted_text,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
            if not chunks:
                raise ValueError("Document produced zero text chunks.")
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        try:
            embeddings = llm.embed_texts(chunks)
        except Exception as exc:
            logger.exception("Failed to generate embeddings for '%s'", filename)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Embedding service error: {exc}",
            ) from exc

        doc = Document(
            filename=filename,
            content_type=file.content_type,
            file_size=len(raw_bytes),
        )
        db.add(doc)
        db.flush()

        for idx, (chunk_content, vector) in enumerate(zip(chunks, embeddings), start=1):
            db.add(
                DocumentChunk(
                    document_id=doc.id,
                    chunk_index=idx,
                    content=chunk_content,
                    embedding=vector,
                )
            )

        db.commit()
        db.refresh(doc)

        return DocumentResponse(
            id=doc.id,
            filename=doc.filename,
            content_type=doc.content_type,
            file_size=doc.file_size,
            chunk_count=len(chunks),
            created_at=doc.created_at,
        )

    @app.get("/api/documents", response_model=list[DocumentResponse], tags=["Documents"])
    def list_documents(db: Session = Depends(get_db)) -> list[DocumentResponse]:
        stmt = (
            select(
                Document,
                func.count(DocumentChunk.id).label("chunk_count"),
            )
            .outerjoin(DocumentChunk, DocumentChunk.document_id == Document.id)
            .group_by(Document.id)
            .order_by(Document.created_at.desc())
        )
        rows = db.execute(stmt).all()
        return [
            DocumentResponse(
                id=doc.id,
                filename=doc.filename,
                content_type=doc.content_type,
                file_size=doc.file_size,
                chunk_count=int(chunk_count),
                created_at=doc.created_at,
            )
            for doc, chunk_count in rows
        ]

    @app.delete(
        "/api/documents/{doc_id}",
        response_model=DeleteDocumentResponse,
        tags=["Documents"],
    )
    def delete_document(doc_id: str, db: Session = Depends(get_db)) -> DeleteDocumentResponse:
        doc = db.get(Document, doc_id)
        if doc is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{doc_id}' not found.",
            )

        filename = doc.filename
        db.delete(doc)
        db.commit()
        return DeleteDocumentResponse(status="deleted", id=doc_id, filename=filename)

    @app.post("/api/chat", response_model=ChatResponse, tags=["Chat"])
    def chat(
        payload: ChatRequest,
        db: Session = Depends(get_db),
        llm: LLMProvider = Depends(get_llm_client),
    ) -> ChatResponse:
        question = payload.question.strip()
        if not question:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Question must not be empty.",
            )

        chunk_total = db.scalar(select(func.count(DocumentChunk.id))) or 0
        if chunk_total == 0:
            return ChatResponse(answer=no_documents_answer(question), citations=[])

        try:
            query_embedding = llm.embed_texts([question])[0]
        except Exception as exc:
            logger.exception("Failed to embed user question")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Embedding service error: {exc}",
            ) from exc

        contexts = retrieve_similar_chunks(db, query_embedding, top_k=payload.top_k)
        if not contexts:
            return ChatResponse(answer=no_documents_answer(question), citations=[])

        try:
            answer = llm.generate_answer(question, contexts)
        except Exception as exc:
            logger.exception("Failed to generate answer from chat model")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Chat model service error: {exc}",
            ) from exc

        citations = [
            Citation(
                document_id=ctx.document_id,
                filename=ctx.filename,
                chunk_index=ctx.chunk_index,
                snippet=ctx.content,
                score=ctx.score,
            )
            for ctx in contexts
        ]
        return ChatResponse(answer=answer, citations=citations)

    return app


app = create_app()
