from datetime import datetime, timezone
import uuid

from pgvector.sqlalchemy import Vector
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.config import get_settings
from app.database import Base

EMBEDDING_DIM = get_settings().embedding_dim
JSONType = JSON().with_variant(JSONB, "postgresql")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_uuid() -> str:
    return str(uuid.uuid4())


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False, default="patient", index=True)
    specialty: Mapped[str | None] = mapped_column(String(255), nullable=True)
    license_no: Mapped[str | None] = mapped_column(String(64), nullable=True)
    consent_accepted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class DiseaseCatalog(Base):
    __tablename__ = "disease_catalog"

    icd10_code: Mapped[str] = mapped_column(String(16), primary_key=True)
    name_th: Mapped[str] = mapped_column(String(255), nullable=False)
    name_en: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str] = mapped_column(String(128), nullable=False)


class RagConfig(Base):
    __tablename__ = "rag_configs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    version_name: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    system_prompt: Mapped[str] = mapped_column(Text, nullable=False)
    chat_model: Mapped[str] = mapped_column(String(128), nullable=False, default="medgemma2:e4b")
    embedding_model: Mapped[str] = mapped_column(String(128), nullable=False, default="bge-m3")
    top_k: Mapped[int] = mapped_column(Integer, nullable=False, default=4)
    temperature: Mapped[float] = mapped_column(Float, nullable=False, default=0.15)
    score_threshold: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    created_by: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    category: Mapped[str | None] = mapped_column(String(128), nullable=True)
    content_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    file_size: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, index=True)
    uploaded_by: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    chunks: Mapped[list["DocumentChunk"]] = relationship(
        "DocumentChunk",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="DocumentChunk.chunk_index",
    )


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    document_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM), nullable=False)

    document: Mapped[Document] = relationship("Document", back_populates="chunks")


class SymptomCase(Base):
    __tablename__ = "symptom_cases"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    patient_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    input_mode: Mapped[str] = mapped_column(String(16), nullable=False, default="text")
    symptom_text: Mapped[str] = mapped_column(Text, nullable=False)
    patient_context: Mapped[dict | None] = mapped_column(JSONType, nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending_review", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    patient: Mapped[User | None] = relationship("User", foreign_keys=[patient_id])
    messages: Mapped[list["CaseMessage"]] = relationship(
        "CaseMessage",
        back_populates="case",
        cascade="all, delete-orphan",
        order_by="CaseMessage.created_at.asc()",
    )
    ai_predictions: Mapped[list["AIPrediction"]] = relationship(
        "AIPrediction",
        back_populates="case",
        cascade="all, delete-orphan",
        order_by="AIPrediction.created_at.desc()",
    )
    clinician_diagnoses: Mapped[list["ClinicianDiagnosis"]] = relationship(
        "ClinicianDiagnosis",
        back_populates="case",
        cascade="all, delete-orphan",
        order_by="ClinicianDiagnosis.created_at.asc()",
    )
    ground_truth: Mapped["CaseGroundTruth | None"] = relationship(
        "CaseGroundTruth",
        back_populates="case",
        cascade="all, delete-orphan",
        uselist=False,
    )


class CaseMessage(Base):
    __tablename__ = "case_messages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    case_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("symptom_cases.id", ondelete="CASCADE"), nullable=False, index=True
    )
    sender_role: Mapped[str] = mapped_column(String(16), nullable=False)  # 'patient' | 'assistant'
    input_mode: Mapped[str] = mapped_column(String(16), nullable=False, default="text")
    content: Mapped[str] = mapped_column(Text, nullable=False)
    is_followup_question: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    followup_questions: Mapped[list | None] = mapped_column(JSONType, nullable=True)
    quick_replies: Mapped[list | None] = mapped_column(JSONType, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    case: Mapped[SymptomCase] = relationship("SymptomCase", back_populates="messages")


class AIPrediction(Base):
    __tablename__ = "ai_predictions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    case_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("symptom_cases.id", ondelete="CASCADE"), nullable=False, index=True
    )
    rag_config_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("rag_configs.id", ondelete="SET NULL"), nullable=True, index=True
    )
    model_name: Mapped[str] = mapped_column(String(128), nullable=False, default="medgemma2:e4b")
    predicted_disease: Mapped[str | None] = mapped_column(String(255), nullable=True)
    predicted_icd10: Mapped[str | None] = mapped_column(
        String(16), ForeignKey("disease_catalog.icd10_code", ondelete="SET NULL"), nullable=True
    )
    confidence_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    differential_diagnoses: Mapped[list | None] = mapped_column(JSONType, nullable=True)
    raw_answer_markdown: Mapped[str] = mapped_column(Text, nullable=False)
    red_flags_detected: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    case: Mapped[SymptomCase] = relationship("SymptomCase", back_populates="ai_predictions")
    rag_config: Mapped[RagConfig | None] = relationship("RagConfig")
    citations: Mapped[list["AIPredictionCitation"]] = relationship(
        "AIPredictionCitation",
        back_populates="prediction",
        cascade="all, delete-orphan",
        order_by="AIPredictionCitation.similarity_score.desc()",
    )


class AIPredictionCitation(Base):
    __tablename__ = "ai_prediction_citations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    ai_prediction_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("ai_predictions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    document_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("documents.id", ondelete="SET NULL"), nullable=True
    )
    chunk_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("document_chunks.id", ondelete="SET NULL"), nullable=True
    )
    filename_snapshot: Mapped[str] = mapped_column(String(255), nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    snippet_snapshot: Mapped[str] = mapped_column(Text, nullable=False)
    similarity_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    prediction: Mapped[AIPrediction] = relationship("AIPrediction", back_populates="citations")


class ClinicianDiagnosis(Base):
    __tablename__ = "clinician_diagnoses"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    case_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("symptom_cases.id", ondelete="CASCADE"), nullable=False, index=True
    )
    clinician_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    clinician_role_snapshot: Mapped[str] = mapped_column(String(32), nullable=False)
    was_blinded: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    primary_disease: Mapped[str] = mapped_column(String(255), nullable=False)
    icd10_code: Mapped[str | None] = mapped_column(
        String(16), ForeignKey("disease_catalog.icd10_code", ondelete="SET NULL"), nullable=True
    )
    differential_diagnoses: Mapped[list | None] = mapped_column(JSONType, nullable=True)
    clinical_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    confidence_level: Mapped[int] = mapped_column(Integer, nullable=False, default=4)
    ai_review_rating: Mapped[str | None] = mapped_column(String(32), nullable=True)
    ai_review_comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    case: Mapped[SymptomCase] = relationship("SymptomCase", back_populates="clinician_diagnoses")
    clinician: Mapped[User] = relationship("User")


class CaseGroundTruth(Base):
    __tablename__ = "case_ground_truths"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    case_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("symptom_cases.id", ondelete="CASCADE"), unique=True, nullable=False, index=True
    )
    final_disease: Mapped[str] = mapped_column(String(255), nullable=False)
    final_icd10: Mapped[str | None] = mapped_column(
        String(16), ForeignKey("disease_catalog.icd10_code", ondelete="SET NULL"), nullable=True
    )
    source: Mapped[str] = mapped_column(String(32), nullable=False, default="specialist_consensus")
    adjudicated_by: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    finalized_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    case: Mapped[SymptomCase] = relationship("SymptomCase", back_populates="ground_truth")
    adjudicator: Mapped[User | None] = relationship("User")
