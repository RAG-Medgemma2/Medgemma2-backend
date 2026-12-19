from io import BytesIO
from sqlalchemy.dialects import postgresql

from app.config import Settings, normalize_database_url
from app.ingestion import chunk_text, extract_text, validate_filename
from app.llm import (
    ContextSnippet,
    SYMPTOM_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_rag_user_prompt,
    build_symptom_user_prompt,
)
from app.rag import build_similarity_query


def test_normalize_database_url():
    assert (
        normalize_database_url("postgresql://postgres:postgres@localhost:5432/ragdb")
        == "postgresql+psycopg://postgres:postgres@localhost:5432/ragdb"
    )
    assert (
        normalize_database_url("postgres://user:pass@db:5432/ragdb")
        == "postgresql+psycopg://user:pass@db:5432/ragdb"
    )
    assert (
        normalize_database_url("postgresql+psycopg://postgres:postgres@localhost:5432/ragdb")
        == "postgresql+psycopg://postgres:postgres@localhost:5432/ragdb"
    )
    assert normalize_database_url("sqlite:///:memory:") == "sqlite:///:memory:"


def test_default_settings(monkeypatch):
    for var in ("LLM_BASE_URL", "LLM_API_KEY", "CHAT_MODEL", "EMBEDDING_MODEL", "DATABASE_URL"):
        monkeypatch.delenv(var, raising=False)
    s = Settings(_env_file=None)
    assert s.llm_base_url == "http://host.docker.internal:11434/v1"
    assert s.llm_api_key == "ollama"
    assert s.chat_model == "medgemma2:e4b"
    assert s.embedding_model == "bge-m3"
    assert s.database_url == "postgresql://postgres:postgres@localhost:5432/ragdb"
    assert s.normalized_database_url == "postgresql+psycopg://postgres:postgres@localhost:5432/ragdb"


def test_validate_filename_extensions():
    assert validate_filename("guideline.PDF") == ".pdf"
    assert validate_filename("notes.txt") == ".txt"
    assert validate_filename("protocol.md") == ".md"

    for bad in ("", "report.docx", "image.png", "noext"):
        try:
            validate_filename(bad)
            assert False, f"Expected ValueError for {bad!r}"
        except ValueError:
            pass


def test_chunk_text_english_with_overlap():
    paragraph = " ".join([f"Clinical observation sentence number {i} indicates stable blood pressure." for i in range(45)])
    chunks = chunk_text(paragraph, chunk_size=800, chunk_overlap=150)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert len(chunk) <= 800
    # Verify overlap between consecutive chunks
    tail_tokens = chunks[0][-80:].split()
    assert any(tok in chunks[1] for tok in tail_tokens if len(tok) > 4)


def test_chunk_text_thai_without_spaces():
    thai_text = "แนวทางการรักษาโรคความดันโลหิตสูงสำหรับผู้ป่วยเบาหวานควรควบคุมความดันให้เหมาะสม" * 35
    chunks = chunk_text(thai_text, chunk_size=800, chunk_overlap=150)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert 1 <= len(chunk) <= 800
    # Ensure overlap carries over for continuous Thai text
    assert chunks[0][-100:] in chunks[1]


def test_extract_text_txt_and_md():
    text = extract_text("ความดันโลหิตสูง\n\nMetformin 500mg".encode("utf-8"), "guide.md")
    assert "ความดันโลหิตสูง" in text
    assert "Metformin 500mg" in text


def test_extract_text_pdf_via_pypdf():
    from pypdf import PdfWriter

    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    # Build a minimal valid PDF content stream containing readable text
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})})
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 20 200 Td (Hypertension target BP is below 130/80 mmHg) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)

    buf = BytesIO()
    writer.write(buf)
    extracted = extract_text(buf.getvalue(), "hypertension.pdf")
    assert "130/80 mmHg" in extracted


def test_pgvector_cosine_distance_query_compiles_with_operator():
    stmt = build_similarity_query([0.0] * 1024, top_k=4)
    compiled = str(stmt.compile(dialect=postgresql.dialect()))
    assert "<=>" in compiled
    assert "LIMIT" in compiled.upper()


def test_rag_prompt_contains_strict_citation_rules():
    assert "[filename, chunk N]" in SYSTEM_PROMPT
    user_prompt = build_rag_user_prompt(
        "What is the BP target?",
        [
            ContextSnippet(
                document_id="doc-1",
                filename="hypertension.pdf",
                chunk_index=2,
                content="Target blood pressure is < 130/80 mmHg.",
                score=0.92,
            )
        ],
    )
    assert "[hypertension.pdf, chunk 2]" in user_prompt
    assert "Target blood pressure is < 130/80 mmHg." in user_prompt


def test_symptom_prompt_contains_clinical_sections():
    assert "Possible Conditions" in SYMPTOM_SYSTEM_PROMPT
    assert "1669" in SYMPTOM_SYSTEM_PROMPT
    prompt = build_symptom_user_prompt("มีไข้ ไอแห้ง เจ็บคอมา 2 วัน")
    assert "มีไข้ ไอแห้ง เจ็บคอมา 2 วัน" in prompt

