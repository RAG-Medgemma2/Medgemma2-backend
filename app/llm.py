from dataclasses import dataclass
from typing import Protocol

from openai import OpenAI

from app.config import Settings, get_settings

SYSTEM_PROMPT = """You are MedGemma 2, a strict, evidence-based Medical RAG Assistant fluent in Thai and English.

CRITICAL RULES:
1. Answer ONLY using the provided Medical Context Excerpts below. Do NOT use external medical knowledge, assumptions, or unverified facts.
2. Every factual claim, clinical threshold, dosage, recommendation, or explanation MUST include an inline citation in the exact format `[filename, chunk N]` matching the source header of the excerpt used (for example: `[hypertension_guideline.pdf, chunk 2]`).
3. Respond in the same language as the user's question (Thai if the question is in Thai, English if the question is in English).
4. If the provided context does NOT contain enough information to answer the question, explicitly state that the uploaded documents do not contain sufficient information to answer this question — do NOT guess or fabricate an answer.
5. Format clinical details clearly using Markdown (bullet points, bold key values, or tables when helpful)."""


@dataclass
class ContextSnippet:
    document_id: str
    filename: str
    chunk_index: int
    content: str
    score: float


class LLMProvider(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    def generate_answer(self, question: str, contexts: list[ContextSnippet]) -> str: ...


def build_rag_user_prompt(question: str, contexts: list[ContextSnippet]) -> str:
    """Format retrieved chunks with explicit [filename, chunk N] headers for strict grounded generation."""
    context_blocks: list[str] = []
    for ctx in contexts:
        header = f"[{ctx.filename}, chunk {ctx.chunk_index}]"
        context_blocks.append(f"### Source: {header}\n{ctx.content}")

    joined_context = "\n\n---\n\n".join(context_blocks)
    return (
        f"Medical Context Excerpts:\n\n{joined_context}\n\n"
        f"User Question:\n{question}\n\n"
        "Instructions: Answer strictly from the Medical Context Excerpts above in the same language as the question, "
        "and cite sources inline as [filename, chunk N]."
    )


class OllamaOpenAIClient:
    """OpenAI-compatible client targeting Ollama (medgemma2:e4b + bge-m3)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.client = OpenAI(
            base_url=self.settings.llm_base_url,
            api_key=self.settings.llm_api_key,
        )

    def embed_texts(self, texts: list[str], batch_size: int = 16) -> list[list[float]]:
        if not texts:
            return []

        embeddings: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = self.client.embeddings.create(
                model=self.settings.embedding_model,
                input=batch,
            )
            sorted_data = sorted(response.data, key=lambda item: item.index)
            for item in sorted_data:
                vector = list(item.embedding)
                if len(vector) != self.settings.embedding_dim:
                    raise ValueError(
                        f"Embedding dimension mismatch: expected {self.settings.embedding_dim}, "
                        f"got {len(vector)} from model '{self.settings.embedding_model}'."
                    )
                embeddings.append(vector)
        return embeddings

    def generate_answer(self, question: str, contexts: list[ContextSnippet]) -> str:
        user_prompt = build_rag_user_prompt(question, contexts)
        response = self.client.chat.completions.create(
            model=self.settings.chat_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
        )
        content = response.choices[0].message.content if response.choices else None
        return (content or "").strip()


_default_llm_client: OllamaOpenAIClient | None = None


def get_llm_client() -> LLMProvider:
    global _default_llm_client
    if _default_llm_client is None:
        _default_llm_client = OllamaOpenAIClient()
    return _default_llm_client
