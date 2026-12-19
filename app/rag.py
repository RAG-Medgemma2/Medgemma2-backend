import math
import re

from sqlalchemy import Select, select
from sqlalchemy.orm import Session

from app.llm import ContextSnippet
from app.models import Document, DocumentChunk

THAI_CHAR_RE = re.compile(r"[\u0E00-\u0E7F]")


def is_thai_text(text: str) -> bool:
    return bool(THAI_CHAR_RE.search(text))


def build_similarity_query(query_embedding: list[float], top_k: int) -> Select:
    """Build the PostgreSQL pgvector cosine distance (<=>) similarity query over active documents."""
    distance_expr = DocumentChunk.embedding.cosine_distance(query_embedding)
    return (
        select(
            DocumentChunk,
            Document.filename,
            distance_expr.label("distance"),
        )
        .join(Document, DocumentChunk.document_id == Document.id)
        .where(Document.is_active.is_(True))
        .order_by(distance_expr)
        .limit(top_k)
    )


def _cosine_distance_python(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0
    return 1.0 - (dot / (norm_a * norm_b))


def retrieve_similar_chunks(
    db: Session,
    query_embedding: list[float],
    top_k: int = 4,
    score_threshold: float = 0.0,
) -> list[ContextSnippet]:
    """Retrieve the top-k most similar active document chunks using pgvector cosine distance (<=>)."""
    dialect_name = db.bind.dialect.name if db.bind is not None else "postgresql"

    if dialect_name == "postgresql":
        stmt = build_similarity_query(query_embedding, top_k)
        rows = db.execute(stmt).all()
        results: list[ContextSnippet] = []
        for chunk, filename, distance in rows:
            dist_val = float(distance) if distance is not None else 1.0
            score = round(max(0.0, min(1.0, 1.0 - dist_val)), 4)
            if score < score_threshold:
                continue
            results.append(
                ContextSnippet(
                    document_id=chunk.document_id,
                    chunk_id=chunk.id,
                    filename=filename,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    score=score,
                )
            )
        return results

    # Fallback for in-memory SQLite unit tests where pgvector operator <=> does not exist.
    stmt = (
        select(DocumentChunk, Document.filename)
        .join(Document, DocumentChunk.document_id == Document.id)
        .where(Document.is_active.is_(True))
    )
    rows = db.execute(stmt).all()
    scored: list[tuple[float, DocumentChunk, str]] = []
    for chunk, filename in rows:
        emb = list(chunk.embedding)
        dist_val = _cosine_distance_python(query_embedding, emb)
        scored.append((dist_val, chunk, filename))
    scored.sort(key=lambda item: item[0])

    results = []
    for dist_val, chunk, filename in scored[:top_k]:
        score = round(max(0.0, min(1.0, 1.0 - dist_val)), 4)
        if score < score_threshold:
            continue
        results.append(
            ContextSnippet(
                document_id=chunk.document_id,
                chunk_id=chunk.id,
                filename=filename,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                score=score,
            )
        )
    return results


def no_documents_answer(question: str) -> str:
    if is_thai_text(question):
        return "ยังไม่มีเอกสารทางการแพทย์ในระบบ กรุณาอัปโหลดไฟล์ (.pdf, .txt หรือ .md) ทางแถบด้านซ้ายก่อนถามคำถาม"
    return "No medical documents have been uploaded yet. Please upload a .pdf, .txt, or .md document in the sidebar before asking questions."
