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
from app.seed import DEMO_PASSWORD, seed_demo_data


def _deterministic_embedding(text: str, dim: int = 1024) -> list[float]:
    vec = [0.0] * dim
    tokens = text.lower().split()
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:2], "big") % dim
        vec[idx] += 1.0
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
        self.last_system_prompt: str | None = None

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [_deterministic_embedding(t) for t in texts]

    def generate_answer(
        self,
        question: str,
        contexts: list[ContextSnippet],
        system_prompt_override: str | None = None,
        temperature: float = 0.2,
    ) -> str:
        self.last_question = question
        self.last_contexts = contexts
        self.last_system_prompt = system_prompt_override
        if not contexts:
            return (
                "Symptom assessment: Possible Influenza (J11.1).\n"
                '<assessment_json>{"predicted_disease":"ไข้หวัดใหญ่","predicted_icd10":"J11.1",'
                '"red_flags_detected":false,"differential_diagnoses":[{"disease":"ไข้หวัดใหญ่","icd10_code":"J11.1","confidence":0.85}]}</assessment_json>'
            )
        top = contexts[0]
        return (
            f"Based on the uploaded guidance: {top.content[:120]} [{top.filename}, chunk {top.chunk_index}]\n"
            '<assessment_json>{"predicted_disease":"ไข้หวัดใหญ่","predicted_icd10":"J11.1",'
            '"red_flags_detected":false,"differential_diagnoses":[{"disease":"ไข้หวัดใหญ่","icd10_code":"J11.1","confidence":0.88}]}</assessment_json>'
        )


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
    monkeypatch.setattr(main_module, "SessionLocal", TestingSessionLocal)
    monkeypatch.setenv("AUTO_SEED_DEMO", "false")
    from app.config import get_settings
    get_settings.cache_clear()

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

    get_settings.cache_clear()


def _login(client: TestClient, email: str, password: str = DEMO_PASSWORD) -> dict[str, str]:
    resp = client.post("/api/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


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
    body = resp_th.json()
    assert body["citations"] == []
    assert "Symptom assessment" in body["answer"]
    assert "<assessment_json>" not in body["answer"]
    assert body["predicted_disease"] == "ไข้หวัดใหญ่"
    assert body["case_id"] is not None
    assert fake_llm.last_contexts == []


def test_admin_rbac_documents_and_cascade_delete(client_and_db):
    client, SessionLocal, fake_llm = client_and_db
    with SessionLocal() as db:
        seed_demo_data(db)

    admin_headers = _login(client, "admin@medgemma.local")
    patient_headers = _login(client, "patient@medgemma.local")

    # Patient cannot upload documents (RBAC 403)
    forbidden = client.post(
        "/api/documents",
        headers=patient_headers,
        files={"file": ("test.txt", b"hello medical world", "text/plain")},
    )
    assert forbidden.status_code == 403

    # Admin rejects unsupported file extension
    bad_resp = client.post(
        "/api/documents",
        headers=admin_headers,
        files={"file": ("scan.jpg", b"not-a-text-file", "image/jpeg")},
    )
    assert bad_resp.status_code == 400

    # Admin uploads markdown guideline
    medical_doc = (
        "# Clinical Guideline: Hypertension & Type 2 Diabetes\n\n"
        "First-line therapy for newly diagnosed Type 2 Diabetes is Metformin 500mg once daily with meals. "
        + ("Additional clinical monitoring note for renal function eGFR check every 6 months. " * 20)
    ).encode("utf-8")

    upload_resp = client.post(
        "/api/documents",
        headers=admin_headers,
        data={"title": "Diabetes Guideline 2026", "category": "Endocrine"},
        files={"file": ("diabetes_guideline.md", medical_doc, "text/markdown")},
    )
    assert upload_resp.status_code == 201
    uploaded = upload_resp.json()
    doc_id = uploaded["id"]
    assert uploaded["chunk_count"] >= 2
    assert uploaded["is_active"] is True

    # Admin toggles document off and back on
    patch_resp = client.patch(
        f"/api/documents/{doc_id}",
        headers=admin_headers,
        json={"is_active": False},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["is_active"] is False

    # Delete document and verify cascade deletion of its chunks
    del_resp = client.delete(f"/api/documents/{doc_id}", headers=admin_headers)
    assert del_resp.status_code == 200
    with SessionLocal() as db:
        chunks_left = db.scalar(select(func.count(DocumentChunk.id)).where(DocumentChunk.document_id == doc_id))
        assert chunks_left == 0


def test_full_multi_role_blinded_review_rag_tuning_and_evaluation(client_and_db):
    client, SessionLocal, _ = client_and_db

    # 1. Seed mock data (verify idempotency too)
    with SessionLocal() as db:
        first_seed = seed_demo_data(db)
        second_seed = seed_demo_data(db)
    assert first_seed["cases"] == 8
    assert second_seed == {"skipped": 1}

    admin_headers = _login(client, "admin@medgemma.local")
    doctor_headers = _login(client, "doctor@medgemma.local")
    ph_headers = _login(client, "publichealth@medgemma.local")
    patient_headers = _login(client, "patient@medgemma.local")

    # 2. Patient submits a new voice symptom case
    create_resp = client.post(
        "/api/cases",
        headers=patient_headers,
        json={
            "symptom_text": "มีไข้สูง หนาวสั่น ไอแห้ง เจ็บคอ ปวดเมื่อยตามตัวมา 2 วัน",
            "input_mode": "voice",
            "patient_context": {"age": 29, "sex": "female", "duration_days": 2},
        },
    )
    assert create_resp.status_code == 201
    created_case = create_resp.json()
    case_id = created_case["id"]
    assert created_case["blinded"] is False
    assert created_case["latest_ai_prediction"] is not None
    assert created_case["latest_ai_prediction"]["predicted_icd10"] == "J11.1"

    # 3. Doctor opens the case BEFORE diagnosing -> MUST BE BLINDED!
    blinded_view = client.get(f"/api/cases/{case_id}", headers=doctor_headers)
    assert blinded_view.status_code == 200
    assert blinded_view.json()["blinded"] is True
    assert blinded_view.json()["latest_ai_prediction"] is None
    assert blinded_view.json()["ai_predictions"] == []

    # 4. Doctor submits diagnosis -> AI prediction UNLOCKS immediately!
    diag_resp = client.post(
        f"/api/cases/{case_id}/diagnoses",
        headers=doctor_headers,
        json={
            "primary_disease": "ไข้หวัดใหญ่",
            "icd10_code": "J11.1",
            "clinical_notes": "อาการเข้าได้กับไข้หวัดใหญ่ แนะนำพักผ่อนและตรวจ ATK/Flu",
            "confidence_level": 5,
        },
    )
    assert diag_resp.status_code == 201
    unlocked = diag_resp.json()
    assert unlocked["blinded"] is False
    assert unlocked["latest_ai_prediction"] is not None
    assert len(unlocked["clinician_diagnoses"]) == 1
    assert unlocked["clinician_diagnoses"][0]["was_blinded"] is True
    diag_id = unlocked["clinician_diagnoses"][0]["id"]

    # 5. Doctor rates MedGemma's answer after unblinding
    rate_resp = client.patch(
        f"/api/cases/{case_id}/diagnoses/{diag_id}/ai-review",
        headers=doctor_headers,
        json={"ai_review_rating": "accurate", "ai_review_comment": "ตรงกับการวินิจฉัยของแพทย์"},
    )
    assert rate_resp.status_code == 200
    assert rate_resp.json()["ai_review_rating"] == "accurate"

    # 6. Public Health Officer also submits blinded diagnosis on the same case
    ph_blinded = client.get(f"/api/cases/{case_id}", headers=ph_headers)
    assert ph_blinded.json()["blinded"] is True
    ph_diag = client.post(
        f"/api/cases/{case_id}/diagnoses",
        headers=ph_headers,
        json={
            "primary_disease": "ไข้หวัดใหญ่",
            "icd10_code": "J11.1",
            "clinical_notes": "คัดกรองเบื้องต้นสงสัยไข้หวัดใหญ่",
            "confidence_level": 4,
        },
    )
    assert ph_diag.status_code == 201

    # 7. Admin creates & activates a new RAG config v3 and re-runs AI on the case
    new_cfg = client.post(
        "/api/admin/rag-configs",
        headers=admin_headers,
        json={
            "version_name": "v3-strict-triage",
            "description": "Higher top_k and stricter Thai triage prompt",
            "system_prompt": "You are MedGemma 2 clinical triage assistant. Cite all Thai clinical guidelines clearly.",
            "top_k": 5,
            "temperature": 0.1,
            "score_threshold": 0.0,
            "activate": True,
        },
    )
    assert new_cfg.status_code == 201
    assert new_cfg.json()["is_active"] is True

    rerun_resp = client.post(f"/api/cases/{case_id}/rerun-ai", headers=admin_headers)
    assert rerun_resp.status_code == 200
    assert rerun_resp.json()["rag_version_name"] == "v3-strict-triage"

    # 8. Admin sets Ground Truth & verifies Evaluation Summary metrics
    gt_resp = client.put(
        f"/api/cases/{case_id}/ground-truth",
        headers=admin_headers,
        json={
            "final_disease": "ไข้หวัดใหญ่",
            "final_icd10": "J11.1",
            "source": "lab_confirmed",
            "notes": "Flu A Rapid Test Positive",
        },
    )
    assert gt_resp.status_code == 200
    assert gt_resp.json()["final_icd10"] == "J11.1"

    eval_resp = client.get("/api/evaluation/summary", headers=admin_headers)
    assert eval_resp.status_code == 200
    summary = eval_resp.json()
    assert summary["total_cases"] == 9
    assert summary["finalized_cases"] == 7
    assert len(summary["group_metrics"]) == 3
    assert len(summary["rag_version_metrics"]) == 3
    assert summary["ai_vs_doctor_compared"] >= 7
    assert summary["red_flag_cases_detected"] >= 2

    # Patient should NOT access evaluation summary (403)
    patient_eval = client.get("/api/evaluation/summary", headers=patient_headers)
    assert patient_eval.status_code == 403
