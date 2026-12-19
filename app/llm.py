from dataclasses import dataclass, field
import json
import re
from typing import Protocol

from openai import OpenAI

from app.config import Settings, get_settings

SYSTEM_PROMPT = """You are MedGemma 2, an evidence-based Medical Symptom Assessment & RAG Assistant fluent in Thai and English.

CRITICAL RULES:
1. When the user describes symptoms or asks a medical question, analyze the symptoms clearly and use the provided Medical Context Excerpts below as your primary source of clinical evidence.
2. Every factual claim, clinical threshold, dosage, condition description, or recommendation drawn from the excerpts MUST include an inline citation in the exact format `[filename, chunk N]` matching the source header (for example: `[hypertension_guideline.pdf, chunk 2]`).
3. Respond in the same language as the user's input (Thai if the user writes or speaks in Thai, English if in English).
4. Structure symptom assessments clearly using Markdown:
   - **สรุปอาการที่ได้รับ / Symptom Summary**
   - **ภาวะหรือโรคที่อาจเป็นไปได้ / Possible Conditions** (พร้อมรหัส ICD-10 ถ้าทราบ)
   - **อาการเตือนที่ควรพบแพทย์ทันที / Red-Flag Symptoms**
   - **คำแนะนำเบื้องต้น / Initial Care & Next Steps**
5. Always end with a brief medical disclaimer (ไม่ใช่การวินิจฉัยโรคแทนแพทย์ หากฉุกเฉินโทร 1669).
6. At the very end of your response, include a compact machine-readable block wrapped in `<assessment_json>...</assessment_json>` with keys: `predicted_disease`, `predicted_icd10`, `red_flags_detected` (boolean), and `differential_diagnoses` (array of `{ "disease", "icd10_code", "confidence", "rationale" }`)."""

SYMPTOM_SYSTEM_PROMPT = """You are MedGemma 2, a helpful, clinically responsible Medical Symptom Assessment Assistant fluent in Thai and English.

The user is typing or speaking to describe their physical or mental symptoms and wants to understand what condition(s) or causes those symptoms may indicate.

GUIDELINES:
1. Respond in the same language as the user's input (Thai if the user writes or speaks in Thai, English if in English).
2. Structure your response clearly in Markdown with these sections:
   - **สรุปอาการที่ได้รับ / Symptom Summary**: Briefly reflect the key symptoms described.
   - **ภาวะหรือโรคที่อาจเป็นไปได้ / Possible Conditions**: List 2–4 plausible conditions or causes ranked from common to important-not-to-miss, explaining briefly why each matches the symptoms.
   - **อาการเตือนอันตรายที่ควรรีบพบแพทย์ทันที / Red Flags (Seek Urgent Care)**: Clear emergency signs related to these symptoms.
   - **คำแนะนำเบื้องต้นและคำถามเพิ่มเติม / Initial Self-Care & Follow-up Questions**: Practical, safe general care advice plus 2–3 brief questions to narrow down the assessment.
3. Do NOT prescribe prescription-only medication dosages or claim a definitive diagnosis.
4. Always conclude with a concise medical disclaimer reminding the user to consult a licensed physician or call emergency services (1669 in Thailand) for severe symptoms.
5. At the very end, append `<assessment_json>{"predicted_disease":"...","predicted_icd10":"...","red_flags_detected":false,"differential_diagnoses":[{"disease":"...","icd10_code":"...","confidence":0.7,"rationale":"..."}]}</assessment_json>`."""

ASSESSMENT_JSON_RE = re.compile(r"<assessment_json>\s*(\{.*?\})\s*</assessment_json>", re.DOTALL)
RED_FLAG_KEYWORDS = (
    "เจ็บหน้าอก",
    "แน่นหน้าอก",
    "หายใจไม่อิ่ม",
    "หอบเหนื่อย",
    "แขนขาอ่อนแรง",
    "ปากเบี้ยว",
    "หมดสติ",
    "ชัก",
    "เลือดออก",
    "จุดเลือดออก",
    "อาเจียนเป็นเลือด",
    "chest pain",
    "shortness of breath",
    "stroke",
    "unconscious",
    "seizure",
    "1669",
)


@dataclass
class ContextSnippet:
    document_id: str
    filename: str
    chunk_index: int
    content: str
    score: float
    chunk_id: str | None = None


@dataclass
class ParsedAssessment:
    display_markdown: str
    predicted_disease: str | None = None
    predicted_icd10: str | None = None
    differential_diagnoses: list[dict] = field(default_factory=list)
    red_flags_detected: bool = False


class LLMProvider(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    def generate_answer(
        self,
        question: str,
        contexts: list[ContextSnippet],
        system_prompt_override: str | None = None,
        temperature: float = 0.2,
    ) -> str: ...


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


def parse_structured_assessment(
    raw_answer: str,
    symptom_text: str,
    disease_catalog: list[tuple[str, str, str]] | None = None,
) -> ParsedAssessment:
    """Extract optional <assessment_json> metadata from LLM output with graceful catalog fallback."""
    match = ASSESSMENT_JSON_RE.search(raw_answer)
    display_markdown = ASSESSMENT_JSON_RE.sub("", raw_answer).strip()

    predicted_disease: str | None = None
    predicted_icd10: str | None = None
    differentials: list[dict] = []
    red_flags_detected = False

    valid_codes = {code.upper(): (code, name_th, name_en) for code, name_th, name_en in (disease_catalog or [])}

    if match:
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                predicted_disease = parsed.get("predicted_disease") or None
                raw_code = parsed.get("predicted_icd10")
                if isinstance(raw_code, str) and raw_code.strip():
                    norm = raw_code.strip().upper()
                    if not valid_codes:
                        predicted_icd10 = norm
                    elif norm in valid_codes:
                        predicted_icd10 = valid_codes[norm][0]
                    else:
                        # Prefix match against 3-char ICD-10 family in catalog
                        for cat_code_upper, (cat_code, _, _) in valid_codes.items():
                            if cat_code_upper[:3] == norm[:3]:
                                predicted_icd10 = cat_code
                                break
                red_flags_detected = bool(parsed.get("red_flags_detected", False))
                raw_diffs = parsed.get("differential_diagnoses")
                if isinstance(raw_diffs, list):
                    for item in raw_diffs[:5]:
                        if isinstance(item, dict) and item.get("disease"):
                            differentials.append(
                                {
                                    "disease": str(item["disease"]),
                                    "icd10_code": item.get("icd10_code"),
                                    "confidence": item.get("confidence"),
                                    "rationale": item.get("rationale"),
                                }
                            )
        except json.JSONDecodeError:
            pass

    # Fallback catalog matching if LLM omitted <assessment_json>
    combined_lower = f"{display_markdown}\n{symptom_text}".lower()
    if not predicted_disease and disease_catalog:
        for code, name_th, name_en in disease_catalog:
            if (
                code.lower() in combined_lower
                or name_th.lower() in combined_lower
                or name_en.lower() in combined_lower
            ):
                predicted_disease = name_th
                predicted_icd10 = code
                if not differentials:
                    differentials.append(
                        {
                            "disease": name_th,
                            "icd10_code": code,
                            "confidence": 0.72,
                            "rationale": "Matched from MedGemma clinical response",
                        }
                    )
                break

    if not red_flags_detected:
        symptom_lower = symptom_text.lower()
        red_flags_detected = any(kw in symptom_lower for kw in RED_FLAG_KEYWORDS[:16])

    return ParsedAssessment(
        display_markdown=display_markdown or raw_answer.strip(),
        predicted_disease=predicted_disease,
        predicted_icd10=predicted_icd10,
        differential_diagnoses=differentials,
        red_flags_detected=red_flags_detected,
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

    def generate_answer(
        self,
        question: str,
        contexts: list[ContextSnippet],
        system_prompt_override: str | None = None,
        temperature: float = 0.2,
    ) -> str:
        if contexts:
            system_prompt = system_prompt_override or SYSTEM_PROMPT
            user_prompt = build_rag_user_prompt(question, contexts)
        else:
            system_prompt = system_prompt_override or SYMPTOM_SYSTEM_PROMPT
            user_prompt = build_symptom_user_prompt(question)

        response = self.client.chat.completions.create(
            model=self.settings.chat_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
        )
        content = response.choices[0].message.content if response.choices else None
        return (content or "").strip()


_default_llm_client: OllamaOpenAIClient | None = None


def get_llm_client() -> LLMProvider:
    global _default_llm_client
    if _default_llm_client is None:
        _default_llm_client = OllamaOpenAIClient()
    return _default_llm_client
