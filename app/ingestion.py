from io import BytesIO
from pathlib import Path
import re

from pypdf import PdfReader

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}


def validate_filename(filename: str | None) -> str:
    """Validate uploaded filename and return its normalized lowercase extension."""
    if not filename or not filename.strip():
        raise ValueError("Filename is required.")
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{ext or 'unknown'}'. Allowed types: {allowed}.")
    return ext


def extract_text(content: bytes, filename: str) -> str:
    """Extract plain text from PDF, TXT, or Markdown bytes."""
    ext = validate_filename(filename)

    if not content:
        raise ValueError("Uploaded file is empty.")

    if ext == ".pdf":
        reader = PdfReader(BytesIO(content))
        pages: list[str] = []
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append(page_text.strip())
        extracted = "\n\n".join(pages)
    else:
        try:
            extracted = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            extracted = content.decode("latin-1")

    cleaned = normalize_whitespace(extracted)
    if not cleaned:
        raise ValueError("No readable text could be extracted from the uploaded file.")
    return cleaned


def normalize_whitespace(text: str) -> str:
    """Normalize line endings and collapse excessive blank lines while preserving paragraphs."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 800, chunk_overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks (~chunk_size chars with chunk_overlap overlap).

    Prefers natural paragraph/sentence/word boundaries when available near the target size,
    and falls back cleanly to exact character slices for continuous scripts such as Thai.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []

    total_len = len(cleaned)
    if total_len <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    min_split = start + int(chunk_size * 0.6)

    while start < total_len:
        end = min(start + chunk_size, total_len)

        if end < total_len:
            min_split = start + int(chunk_size * 0.6)
            window = cleaned[min_split:end]
            split_offset = -1
            for sep in ("\n\n", "\n", ". ", "。", "? ", "! ", " "):
                idx = window.rfind(sep)
                if idx != -1:
                    split_offset = min_split + idx + len(sep)
                    break
            if split_offset > start:
                end = split_offset

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        # Avoid starting mid-word when whitespace is immediately ahead
        if next_start > 0 and cleaned[next_start - 1] not in (" ", "\n") and cleaned[next_start] not in (" ", "\n"):
            ws_pos = cleaned.find(" ", next_start, min(next_start + 25, end))
            if ws_pos != -1 and ws_pos + 1 < end:
                next_start = ws_pos + 1

        start = next_start

    return chunks
