from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field

RoleType = Literal["patient", "doctor", "public_health", "admin"]
InputModeType = Literal["text", "voice"]
AIRatingType = Literal["accurate", "partially_accurate", "inaccurate", "unsafe"]
GroundTruthSourceType = Literal["lab_confirmed", "specialist_consensus", "hospital_followup"]


class HealthResponse(BaseModel):
    status: str
    database: str
    chat_model: str
    embedding_model: str


# --- Auth & Users ---
class UserPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    email: str
    full_name: str
    role: str
    specialty: str | None = None
    license_no: str | None = None
    consent_accepted: bool = True
    is_active: bool = True
    created_at: datetime


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=4, max_length=128)
    full_name: str = Field(..., min_length=1, max_length=255)
    role: RoleType = "patient"
    specialty: str | None = None
    license_no: str | None = None
    consent_accepted: bool = True


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=1, max_length=128)


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserPublic


class DemoAccountInfo(BaseModel):
    email: str
    password: str
    full_name: str
    role: str
    specialty: str | None = None


class DemoLoginRequest(BaseModel):
    role: RoleType = "patient"
    email: str | None = None


# --- Disease Catalog ---
class DiseaseItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    icd10_code: str
    name_th: str
    name_en: str
    category: str


# --- RAG Config & Documents ---
class RagConfigCreate(BaseModel):
    version_name: str = Field(..., min_length=2, max_length=128)
    description: str | None = None
    system_prompt: str = Field(..., min_length=20)
    chat_model: str = "medgemma2:e4b"
    embedding_model: str = "bge-m3"
    top_k: int = Field(default=4, ge=1, le=20)
    temperature: float = Field(default=0.15, ge=0.0, le=1.5)
    score_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    activate: bool = True


class RagConfigResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    version_name: str
    description: str | None = None
    system_prompt: str
    chat_model: str
    embedding_model: str
    top_k: int
    temperature: float
    score_threshold: float
    is_active: bool
    created_by: str | None = None
    created_at: datetime


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    title: str | None = None
    category: str | None = None
    content_type: str | None = None
    file_size: int
    is_active: bool = True
    chunk_count: int
    created_at: datetime


class DocumentUpdateRequest(BaseModel):
    title: str | None = None
    category: str | None = None
    is_active: bool | None = None


class DeleteDocumentResponse(BaseModel):
    status: str
    id: str
    filename: str


# --- Chat (Backward Compatible) ---
class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000, description="Medical symptoms or question in Thai or English")
    top_k: int = Field(default=4, ge=1, le=20, description="Number of top similar chunks to retrieve")
    input_mode: InputModeType = "text"
    patient_context: dict[str, Any] | None = None
    save_case: bool = True


class Citation(BaseModel):
    document_id: str | None = None
    filename: str
    chunk_index: int
    snippet: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    case_id: str | None = None
    needs_followup: bool = False
    followup_questions: list[str] = []
    predicted_disease: str | None = None
    predicted_icd10: str | None = None
    red_flags_detected: bool = False


# --- Symptom Cases & Predictions ---
class DifferentialItem(BaseModel):
    disease: str
    icd10_code: str | None = None
    confidence: float | None = None
    rationale: str | None = None


class CaseCreateRequest(BaseModel):
    symptom_text: str = Field(..., min_length=1, max_length=4000)
    input_mode: InputModeType = "text"
    patient_context: dict[str, Any] | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    force_finalize: bool = False


class CaseMessageCreate(BaseModel):
    content: str = Field(..., min_length=1, max_length=4000)
    input_mode: InputModeType = "text"
    force_finalize: bool = False


class CaseMessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    case_id: str
    sender_role: str
    input_mode: str
    content: str
    is_followup_question: bool = False
    followup_questions: list[str] = []
    quick_replies: list[str] = []
    confidence: float | None = None
    created_at: datetime


class AIPredictionResponse(BaseModel):
    id: str
    case_id: str
    rag_config_id: str | None = None
    rag_version_name: str | None = None
    model_name: str
    predicted_disease: str | None = None
    predicted_icd10: str | None = None
    confidence_score: float | None = None
    differential_diagnoses: list[DifferentialItem] = []
    raw_answer_markdown: str
    red_flags_detected: bool = False
    latency_ms: int = 0
    citations: list[Citation] = []
    created_at: datetime


class ClinicianDiagnosisCreate(BaseModel):
    primary_disease: str = Field(..., min_length=1, max_length=255)
    icd10_code: str | None = Field(default=None, max_length=16)
    differential_diagnoses: list[DifferentialItem] | None = None
    clinical_notes: str | None = Field(default=None, max_length=4000)
    confidence_level: int = Field(default=4, ge=1, le=5)


class AIReviewUpdate(BaseModel):
    ai_review_rating: AIRatingType
    ai_review_comment: str | None = Field(default=None, max_length=2000)


class ClinicianDiagnosisResponse(BaseModel):
    id: str
    case_id: str
    clinician_id: str
    clinician_name: str
    clinician_role_snapshot: str
    clinician_specialty: str | None = None
    was_blinded: bool
    primary_disease: str
    icd10_code: str | None = None
    differential_diagnoses: list[DifferentialItem] = []
    clinical_notes: str | None = None
    confidence_level: int
    ai_review_rating: str | None = None
    ai_review_comment: str | None = None
    created_at: datetime


class GroundTruthUpsert(BaseModel):
    final_disease: str = Field(..., min_length=1, max_length=255)
    final_icd10: str | None = Field(default=None, max_length=16)
    source: GroundTruthSourceType = "specialist_consensus"
    notes: str | None = Field(default=None, max_length=2000)


class GroundTruthResponse(BaseModel):
    id: str
    case_id: str
    final_disease: str
    final_icd10: str | None = None
    source: str
    adjudicated_by: str | None = None
    adjudicator_name: str | None = None
    notes: str | None = None
    finalized_at: datetime


class SymptomCaseResponse(BaseModel):
    id: str
    patient_id: str | None = None
    patient_name: str | None = None
    input_mode: str
    symptom_text: str
    patient_context: dict[str, Any] | None = None
    status: str
    needs_followup: bool = False
    blinded: bool = False
    messages: list[CaseMessageResponse] = []
    latest_ai_prediction: AIPredictionResponse | None = None
    ai_predictions: list[AIPredictionResponse] = []
    clinician_diagnoses: list[ClinicianDiagnosisResponse] = []
    ground_truth: GroundTruthResponse | None = None
    created_at: datetime


# --- Evaluation & Benchmark Summary ---
class GroupAccuracyMetric(BaseModel):
    group_key: str
    label: str
    evaluated_cases: int
    correct_top1: int
    top1_accuracy: float
    correct_top3: int | None = None
    top3_accuracy: float | None = None


class RagVersionMetric(BaseModel):
    rag_config_id: str | None = None
    version_name: str
    is_active: bool = False
    evaluated_cases: int
    correct_top1: int
    top1_accuracy: float
    correct_top3: int
    top3_accuracy: float


class DiseaseAccuracyMetric(BaseModel):
    icd10_code: str
    disease_name: str
    total_cases: int
    ai_correct: int
    doctor_correct: int
    public_health_correct: int


class CaseComparisonRow(BaseModel):
    case_id: str
    symptom_excerpt: str
    patient_name: str | None = None
    status: str
    final_disease: str | None = None
    final_icd10: str | None = None
    ground_truth_source: str | None = None
    ai_disease: str | None = None
    ai_icd10: str | None = None
    ai_rag_version: str | None = None
    ai_top1_match: bool | None = None
    ai_top3_match: bool | None = None
    ai_red_flag: bool = False
    doctor_disease: str | None = None
    doctor_icd10: str | None = None
    doctor_match: bool | None = None
    public_health_disease: str | None = None
    public_health_icd10: str | None = None
    public_health_match: bool | None = None
    created_at: datetime


class EvaluationSummaryResponse(BaseModel):
    total_cases: int
    pending_review_cases: int
    reviewed_cases: int
    finalized_cases: int
    active_rag_version: str | None = None
    active_documents_count: int
    group_metrics: list[GroupAccuracyMetric]
    rag_version_metrics: list[RagVersionMetric]
    ai_vs_doctor_agreement_rate: float | None = None
    ai_vs_doctor_compared: int = 0
    red_flag_cases_detected: int = 0
    ai_rating_breakdown: dict[str, int]
    disease_metrics: list[DiseaseAccuracyMetric]
    case_comparisons: list[CaseComparisonRow]
