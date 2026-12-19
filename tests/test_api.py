import hashlib
import math
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.llm import ContextSnippet, get_llm_client
from app.models import Document, DocumentChunk


def _deterministic_embedding(text: str, dim: int = 1024) -> list[float]:
    """Deterministic keyword-aware unit vector for reproducible semantic search tests."""
    vec = [0.0] * dim
    tokens = text.lower().split()
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:2], "big") % dim
        vec[idx] += 1.0
    # Add character n-grams so Thai text also gets meaningful similarity
    cleaned = text.lower().strip()
    for i in range(max(0, len(cleaned) - 2)):
        gram = cleaned[i : i + 3]
        digest = hashlib.md5(gram.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:2], "big") % dim
        vec[idx] += 0.25
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class FakeLLMProvider:
    def __init__(self) -> None:
        self.last_question: str | None = None
        self.last_contexts: list[ContextSnippet] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [_deterministic_embedding(t) for t in texts]

    def generate_answer(self, question: str, contexts: list[ContextSnippet]) -> str:
        self.last_question = question
        self.last_contexts = contexts
        if not contexts:
            return f"Symptom assessment for: {question} — Possible causes include viral URI or influenza."
        top = contexts[0]
        return f"Based on the uploaded guidance: {top.content[:120]} [{top.filename}, chunk {top.chunk_index}]"


@pytest.fixture()
def client_and_db(monkeypatch):
    from sqlalchemy import create_engine, event
    import app.main as main_module

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)

    monkeypatch.setattr(main_module, "init_db", lambda: None)

    fake_llm = FakeLLMProvider()
    app = main_module.create_app()

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_llm_client] = lambda: fake_llm

    with TestClient(app) as client:
        yield client, TestingSessionLocal, fake_llm


def test_health_endpoint(client_and_db):
    client, _, _ = client_and_db
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["database"] == "connected"
    assert body["chat_model"] == "medgemma2:e4b"
    assert body["embedding_model"] == "bge-m3"


def test_chat_symptom_analysis_when_no_documents_uploaded(client_and_db):
    client, _, fake_llm = client_and_db
    resp_th = client.post(
        "/api/chat",
        json={"question": "มีไข้สูง ไอแห้ง ปวดเมื่อยตามตัวมา 2 วัน เป็นอาการของอะไรครับ", "top_k": 4},
    )
    assert resp_th.status_code == 200
    assert resp_th.json()["citations"] == []
    assert "Symptom assessment" in resp_th.json()["answer"]
    assert fake_llm.last_contexts == []

    resp_en = client.post("/api/chat", json={"question": "I have fever and dry cough for 2 days", "top_k": 4})
    assert resp_en.status_code == 200
    assert resp_en.json()["citations"] == []
    assert fake_llm.last_question == "I have fever and dry cough for 2 days"


def test_upload_list_chat_and_cascade_delete_flow(client_and_db):
    client, SessionLocal, fake_llm = client_and_db

    # 1. Reject unsupported file extension
    bad_resp = client.post(
        "/api/documents",
        files={"file": ("scan.jpg", b"not-a-text-file", "image/jpeg")},
    )
    assert bad_resp.status_code == 400

    # 2. Upload Thai & English medical markdown document (>800 chars so multiple chunks are created)
    medical_doc = (
        "# Clinical Guideline: Hypertension & Type 2 Diabetes\n\n"
        "First-line therapy for newly diagnosed Type 2 Diabetes is Metformin 500mg once daily with meals, "
        "titrated gradually to minimize gastrointestinal side effects. "
        "แนวทางการรักษาโรคเบาหวานชนิดที่ 2 แนะนำให้เริ่มยา Metformin ขนาด 500 มิลลิกรัมพร้อมอาหาร\n\n"
        + ("Additional clinical monitoring note for renal function eGFR check every 6 months. " * 20)
    ).encode("utf-8")

    upload_resp = client.post(
        "/api/documents",
        files={"file": ("diabetes_guideline.md", medical_doc, "text/markdown")},
    )
    assert upload_resp.status_code == 201
    uploaded = upload_resp.json()
    doc_id = uploaded["id"]
    assert uploaded["filename"] == "diabetes_guideline.md"
    assert uploaded["chunk_count"] >= 2

    # 3. List documents
    list_resp = client.get("/api/documents")
    assert list_resp.status_code == 200
    docs = list_resp.json()
    assert len(docs) == 1
    assert docs[0]["id"] == doc_id
    assert docs[0]["chunk_count"] == uploaded["chunk_count"]

    # 4. Chat RAG retrieval
    chat_resp = client.post(
        "/api/chat",
        json={"question": "First-line therapy for Type 2 Diabetes Metformin dosage?", "top_k": 2},
    )
    assert chat_resp.status_code == 200
    chat_body = chat_resp.json()
    assert "[diabetes_guideline.md, chunk" in chat_body["answer"]
    assert 1 <= len(chat_body["citations"]) <= 2
    assert chat_body["citations"][0]["filename"] == "diabetes_guideline.md"
    assert chat_body["citations"][0]["document_id"] == doc_id
    assert fake_llm.last_question == "First-line therapy for Type 2 Diabetes Metformin dosage?"

    # 5. Delete document and verify cascade delete of chunks
    del_resp = client.delete(f"/api/documents/{doc_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["status"] == "deleted"

    with SessionLocal() as db:
        remaining_docs = db.scalar(select(func.count(Document.id)))
        remaining_chunks = db.scalar(select(func.count(DocumentChunk.id)))
        assert remaining_docs == 0
        assert remaining_chunks == 0

    # 6. Deleting again returns 404
    not_found = client.delete(f"/api/documents/{doc_id}")
    assert not_found.status_code == 404
