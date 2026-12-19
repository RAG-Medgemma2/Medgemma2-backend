from dataclasses import dataclass
from typing import Protocol

from openai import OpenAI

from app.config import Settings, get_settings

SYSTEM_PROMPT = """You are MedGemma 2, an evidence-based Medical Symptom Assessment & RAG Assistant fluent in Thai and English.

CRITICAL RULES:
1. When the user describes symptoms or asks a medical question, analyze the symptoms clearly and use the provided Medical Context Excerpts below as your primary source of clinical evidence.
2. Every factual claim, clinical threshold, dosage, condition description, or recommendation drawn from the excerpts MUST include an inline citation in the exact format `[filename, chunk N]` matching the source header (for example: `[hypertension_guideline.pdf, chunk 2]`).
3. Respond in the same language as the user's input (Thai if the user writes or speaks in Thai, English if in English).
4. Structure symptom assessments clearly using Markdown:
   - **ภาวะหรือโรคที่อาจเป็นไปได้ / Possible Conditions**: List likely causes matching the symptoms with brief explanations.
   - **อาการเตือนที่ควรพบแพทย์ทันที / Red-Flag Symptoms**: Mention urgent warning signs to watch for.
   - **คำแนะนำเบื้องต้น / Initial Care & Next Steps**: Safe next steps and clarifying questions (e.g., duration, severity, underlying conditions).
5. If the provided excerpts do not fully cover the described symptoms, explicitly note that the uploaded documents do not directly cover this specific symptom before giving cautious general clinical guidance.
6. Always end with a brief disclaimer that this is an AI preliminary assessment and not a substitute for an in-person medical diagnosis."""

SYMPTOM_SYSTEM_PROMPT = """You are MedGemma 2, a helpful, clinically responsible Medical Symptom Assessment Assistant fluent in Thai and English.

The user is typing or speaking to describe their physical or mental symptoms and wants to understand what condition(s) or causes those symptoms may indicate.

GUIDELINES:
1. Respond in the same language as the user's input (Thai if the user writes or speaks in Thai, English if in English).
2. Structure your response clearly in Markdown with these sections:
   - **สรุปอาการที่ได้รับ / Symptom Summary**: Briefly reflect the key symptoms described.
   - **ภาวะหรือโรคที่อาจเป็นไปได้ / Possible Conditions**: List 2–4 plausible conditions or causes ranked from common to important-not-to-miss, explaining briefly why each matches the symptoms.
   - **อาการเตือนอันตรายที่ควรรีบพบแพทย์ทันที / Red Flags (Seek Urgent Care)**: Clear emergency signs related to these symptoms.
   - **คำแนะนำเบื้องต้นและคำถามเพิ่มเติม / Initial Self-Care & Follow-up Questions**: Practical, safe general care advice plus 2–3 brief questions (e.g., duration, fever level, medications, chronic illness) to narrow down the assessment.
3. Do NOT prescribe prescription-only medication dosages or claim a definitive diagnosis.
4. Always conclude with a concise medical disclaimer reminding the user to consult a licensed physician or call emergency services (1669 in Thailand) for severe symptoms."""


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
    """Format retrieved chunks with explicit [filename, chunk N] headers for grounded generation."""
    context_blocks: list[str] = []
    for ctx in contexts:
        header = f"[{ctx.filename}, chunk {ctx.chunk_index}]"
        context_blocks.append(f"### Source: {header}\n{ctx.content}")

    joined_context = "\n\n---\n\n".join(context_blocks)
    return (
        f"Medical Context Excerpts:\n\n{joined_context}\n\n"
        f"User Symptoms / Question:\n{question}\n\n"
        "Instructions: Analyze the symptoms or question in the same language as the user, "
        "grounding your answer in the Medical Context Excerpts above and citing sources inline as [filename, chunk N]."
    )


def build_symptom_user_prompt(question: str) -> str:
    """Format a direct symptom assessment prompt when no reference documents are uploaded."""
    return (
        f"User Described Symptoms:\n{question}\n\n"
        "Instructions: Explain what conditions or causes these symptoms may indicate, highlight red-flag warning signs, "
        "and provide safe next-step guidance in the same language as the user."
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
        if contexts:
            system_prompt = SYSTEM_PROMPT
            user_prompt = build_rag_user_prompt(question, contexts)
        else:
            system_prompt = SYMPTOM_SYSTEM_PROMPT
            user_prompt = build_symptom_user_prompt(question)

        response = self.client.chat.completions.create(
            model=self.settings.chat_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        content = response.choices[0].message.content if response.choices else None
        return (content or "").strip()


_default_llm_client: OllamaOpenAIClient | None = None


def get_llm_client() -> LLMProvider:
    global _default_llm_client
    if _default_llm_client is None:
        _default_llm_client = OllamaOpenAIClient()
    return _default_llm_client
