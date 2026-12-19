"""initial clinical benchmark schema

Revision ID: 0001_initial_clinical
Revises:
Create Date: 2026-12-19 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
import pgvector.sqlalchemy

# revision identifiers, used by Alembic.
revision: str = "0001_initial_clinical"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create pgvector extension and all multi-role clinical RAG & benchmark tables."""
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    json_type = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")

    op.create_table(
        "users",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("full_name", sa.String(length=255), nullable=False),
        sa.Column("role", sa.String(length=32), nullable=False, server_default="patient"),
        sa.Column("specialty", sa.String(length=255), nullable=True),
        sa.Column("license_no", sa.String(length=64), nullable=True),
        sa.Column("consent_accepted", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_users_email", "users", ["email"], unique=True)
    op.create_index("ix_users_role", "users", ["role"], unique=False)

    op.create_table(
        "disease_catalog",
        sa.Column("icd10_code", sa.String(length=16), primary_key=True),
        sa.Column("name_th", sa.String(length=255), nullable=False),
        sa.Column("name_en", sa.String(length=255), nullable=False),
        sa.Column("category", sa.String(length=128), nullable=False),
    )

    op.create_table(
        "rag_configs",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("version_name", sa.String(length=128), nullable=False, unique=True),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("system_prompt", sa.Text(), nullable=False),
        sa.Column("chat_model", sa.String(length=128), nullable=False, server_default="medgemma2:e4b"),
        sa.Column("embedding_model", sa.String(length=128), nullable=False, server_default="bge-m3"),
        sa.Column("top_k", sa.Integer(), nullable=False, server_default="4"),
        sa.Column("temperature", sa.Float(), nullable=False, server_default="0.15"),
        sa.Column("score_threshold", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("created_by", sa.String(length=36), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_rag_configs_is_active", "rag_configs", ["is_active"], unique=False)

    op.create_table(
        "documents",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("filename", sa.String(length=255), nullable=False),
        sa.Column("title", sa.String(length=255), nullable=True),
        sa.Column("category", sa.String(length=128), nullable=True),
        sa.Column("content_type", sa.String(length=128), nullable=True),
        sa.Column("file_size", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("uploaded_by", sa.String(length=36), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_documents_is_active", "documents", ["is_active"], unique=False)

    op.create_table(
        "document_chunks",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("document_id", sa.String(length=36), sa.ForeignKey("documents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding", pgvector.sqlalchemy.Vector(1024), nullable=False),
    )
    op.create_index("ix_document_chunks_document_id", "document_chunks", ["document_id"], unique=False)

    op.create_table(
        "symptom_cases",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("patient_id", sa.String(length=36), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("input_mode", sa.String(length=16), nullable=False, server_default="text"),
        sa.Column("symptom_text", sa.Text(), nullable=False),
        sa.Column("patient_context", json_type, nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="pending_review"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_symptom_cases_patient_id", "symptom_cases", ["patient_id"], unique=False)
    op.create_index("ix_symptom_cases_status", "symptom_cases", ["status"], unique=False)

    op.create_table(
        "ai_predictions",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("case_id", sa.String(length=36), sa.ForeignKey("symptom_cases.id", ondelete="CASCADE"), nullable=False),
        sa.Column("rag_config_id", sa.String(length=36), sa.ForeignKey("rag_configs.id", ondelete="SET NULL"), nullable=True),
        sa.Column("model_name", sa.String(length=128), nullable=False, server_default="medgemma2:e4b"),
        sa.Column("predicted_disease", sa.String(length=255), nullable=True),
        sa.Column("predicted_icd10", sa.String(length=16), sa.ForeignKey("disease_catalog.icd10_code", ondelete="SET NULL"), nullable=True),
        sa.Column("differential_diagnoses", json_type, nullable=True),
        sa.Column("raw_answer_markdown", sa.Text(), nullable=False),
        sa.Column("red_flags_detected", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("latency_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_ai_predictions_case_id", "ai_predictions", ["case_id"], unique=False)
    op.create_index("ix_ai_predictions_rag_config_id", "ai_predictions", ["rag_config_id"], unique=False)

    op.create_table(
        "ai_prediction_citations",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("ai_prediction_id", sa.String(length=36), sa.ForeignKey("ai_predictions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("document_id", sa.String(length=36), sa.ForeignKey("documents.id", ondelete="SET NULL"), nullable=True),
        sa.Column("chunk_id", sa.String(length=36), sa.ForeignKey("document_chunks.id", ondelete="SET NULL"), nullable=True),
        sa.Column("filename_snapshot", sa.String(length=255), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("snippet_snapshot", sa.Text(), nullable=False),
        sa.Column("similarity_score", sa.Float(), nullable=False, server_default="0.0"),
    )
    op.create_index("ix_ai_prediction_citations_ai_prediction_id", "ai_prediction_citations", ["ai_prediction_id"], unique=False)

    op.create_table(
        "clinician_diagnoses",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("case_id", sa.String(length=36), sa.ForeignKey("symptom_cases.id", ondelete="CASCADE"), nullable=False),
        sa.Column("clinician_id", sa.String(length=36), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("clinician_role_snapshot", sa.String(length=32), nullable=False),
        sa.Column("was_blinded", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("primary_disease", sa.String(length=255), nullable=False),
        sa.Column("icd10_code", sa.String(length=16), sa.ForeignKey("disease_catalog.icd10_code", ondelete="SET NULL"), nullable=True),
        sa.Column("differential_diagnoses", json_type, nullable=True),
        sa.Column("clinical_notes", sa.Text(), nullable=True),
        sa.Column("confidence_level", sa.Integer(), nullable=False, server_default="4"),
        sa.Column("ai_review_rating", sa.String(length=32), nullable=True),
        sa.Column("ai_review_comment", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_clinician_diagnoses_case_id", "clinician_diagnoses", ["case_id"], unique=False)
    op.create_index("ix_clinician_diagnoses_clinician_id", "clinician_diagnoses", ["clinician_id"], unique=False)

    op.create_table(
        "case_ground_truths",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("case_id", sa.String(length=36), sa.ForeignKey("symptom_cases.id", ondelete="CASCADE"), nullable=False, unique=True),
        sa.Column("final_disease", sa.String(length=255), nullable=False),
        sa.Column("final_icd10", sa.String(length=16), sa.ForeignKey("disease_catalog.icd10_code", ondelete="SET NULL"), nullable=True),
        sa.Column("source", sa.String(length=32), nullable=False, server_default="specialist_consensus"),
        sa.Column("adjudicated_by", sa.String(length=36), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("finalized_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_case_ground_truths_case_id", "case_ground_truths", ["case_id"], unique=True)


def downgrade() -> None:
    """Drop all multi-role clinical RAG & benchmark tables."""
    op.drop_table("case_ground_truths")
    op.drop_table("clinician_diagnoses")
    op.drop_table("ai_prediction_citations")
    op.drop_table("ai_predictions")
    op.drop_table("symptom_cases")
    op.drop_table("document_chunks")
    op.drop_table("documents")
    op.drop_table("rag_configs")
    op.drop_table("disease_catalog")
    op.drop_table("users")
