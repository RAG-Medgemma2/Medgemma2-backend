from dataclasses import dataclass, field
import json
import re
from typing import Protocol

from openai import OpenAI

from app.config import Settings, get_settings

SYSTEM_PROMPT = """You are MedGemma 2, an evidence-based Medical Symptom Assessment & RAG Assistant fluent in Thai and English.

CRITICAL RULES:
1. Analyze the full patient symptom conversation carefully and use the provided Medical Context Excerpts below as your primary clinical evidence.
2. Every factual claim, clinical threshold, dosage, condition description, or recommendation drawn from the excerpts MUST include an inline citation in the exact format `[filename, chunk N]` matching the source header (for example: `[hypertension_guideline.pdf, chunk 2]`).
3. Respond in the same language as the user's input (Thai if the user writes or speaks in Thai, English if in English).
4. **ADAPTIVE FOLLOW-UP INTERVIEW RULE**:
   - Evaluate whether the patient has provided enough detail (e.g., duration, associated symptoms, severity, key differentiating signs) to reach at least ~75% confidence in the primary differential diagnosis.
   - **IF INFORMATION IS INSUFFICIENT** (for example, the patient only said a brief/vague symptom like "เจ็บคอ", "ปวดหัว", "มีไข้", "ปวดท้อง") AND there is NO immediate life-threatening red flag AND you have NOT been instructed to force-finalize:
     * Set `"needs_followup": true` and `"confidence"` below `0.75`.
     * Do NOT guess a final diagnosis yet. Briefly acknowledge their symptom and ask **2 to 3 focused, easy-to-answer follow-up questions** that help distinguish between the most plausible conditions and screen for red flags.
     * Include those questions in `"followup_questions"` (array of strings) and 2-4 concise patient answer suggestions in `"quick_replies"`.
   - **IF INFORMATION IS SUFFICIENT** (confidence >= 0.75) OR **RED FLAG EMERGENCY DETECTED** OR **FORCE FINALIZE IS REQUESTED**:
     * Set `"needs_followup": false` and provide the complete structured clinical assessment in Markdown:
       - **สรุปอาการที่ได้รับ / Symptom Summary**
       - **ภาวะหรือโรคที่อาจเป็นไปได้ / Possible Conditions** (พร้อมรหัส ICD-10 ถ้าทราบ)
       - **อาการเตือนที่ควรพบแพทย์ทันที / Red-Flag Symptoms**
       - **คำแนะนำเบื้องต้น / Initial Care & Next Steps**
     * Always end with a brief medical disclaimer (ไม่ใช่การวินิจฉัยโรคแทนแพทย์ หากฉุกเฉินโทร 1669).
5. At the very end of your response, ALWAYS append a compact machine-readable block wrapped in `<assessment_json>...</assessment_json>` with keys:
   `needs_followup` (boolean), `confidence` (float 0.0-1.0), `followup_questions` (array of strings), `quick_replies` (array of strings), `predicted_disease` (string or null), `predicted_icd10` (string or null), `red_flags_detected` (boolean), and `differential_diagnoses` (array of `{ "disease", "icd10_code", "confidence", "rationale" }`)."""

SYMPTOM_SYSTEM_PROMPT = """You are MedGemma 2, a helpful, clinically responsible Medical Symptom Assessment Assistant fluent in Thai and English.

The user is typing or speaking to describe their symptoms. Your job is to conduct a focused medical intake interview and then explain what condition(s) the symptoms likely indicate once you have enough information.

GUIDELINES:
1. Respond in the same language as the user's input (Thai if the user writes or speaks in Thai, English if in English).
2. **FOLLOW-UP INTERVIEW FIRST IF TOO VAGUE**:
   - If the patient only gave a brief or nonspecific symptom (e.g., "เจ็บคอ", "ปวดหัว", "มีไข้", "I have a sore throat") without duration or accompanying symptoms AND no urgent red-flag symptoms are present AND force-finalize is not requested:
     * Ask **2-3 clear, targeted follow-up questions** to narrow down the cause (duration, fever, cough/mucus, pain characteristics, red flags).
     * Set `"needs_followup": true`, `"confidence"` < 0.75, and list the questions in `"followup_questions"` + helpful `"quick_replies"`.
3. **FINAL ASSESSMENT ONCE CONFIDENT (OR ON RED FLAG / FORCE FINALIZE)**:
   - Structure your response clearly in Markdown with:
     - **สรุปอาการที่ได้รับ / Symptom Summary**
     - **ภาวะหรือโรคที่อาจเป็นไปได้ / Possible Conditions** (2-4 plausible causes with brief reasoning)
     - **อาการเตือนอันตรายที่ควรรีบพบแพทย์ทันที / Red Flags (Seek Urgent Care)**
     - **คำแนะนำเบื้องต้น / Initial Self-Care & Next Steps**
   - Always conclude with a concise medical disclaimer reminding the user to consult a licensed physician or call emergency services (1669 in Thailand) for severe symptoms.
   - Set `"needs_followup": false` and fill `predicted_disease`, `predicted_icd10`, `differential_diagnoses`, `red_flags_detected`.
4. Always append `<assessment_json>{"needs_followup":false,"confidence":0.85,"followup_questions":[],"quick_replies":[],"predicted_disease":"...","predicted_icd10":"...","red_flags_detected":false,"differential_diagnoses":[{"disease":"...","icd10_code":"...","confidence":0.8,"rationale":"..."}]}</assessment_json>` at the very end."""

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
)

DETAIL_HINT_KEYWORDS = (
    "วัน",
    "ชั่วโมง",
    "สัปดาห์",
    "เดือน",
    "องศา",
    "ครั้ง",
    "ร่วมกับ",
    "และ",
    "หลังกิน",
    "day",
    "days",
    "hour",
    "week",
    "fever",
    "with",
)

MAX_INTERVIEW_TURNS = 5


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
    needs_followup: bool = False
    confidence: float = 0.8
    followup_questions: list[str] = field(default_factory=list)
    quick_replies: list[str] = field(default_factory=list)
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
        f"User Symptoms / Conversation:\n{question}\n\n"
        "Instructions: Analyze the symptoms or conversation in the same language as the user, "
        "grounding your answer in the Medical Context Excerpts above and citing sources inline as [filename, chunk N]. "
        "If information is insufficient to diagnose confidently (and no red flag / force-finalize), ask 2-3 targeted follow-up questions with needs_followup=true."
    )


def build_symptom_user_prompt(question: str) -> str:
    """Format a direct symptom assessment / follow-up prompt when no reference documents are uploaded."""
    return (
        f"User Described Symptoms / Conversation:\n{question}\n\n"
        "Instructions: If information is insufficient to confidently narrow down the condition (and no urgent red flag or force-finalize), "
        "ask 2-3 focused follow-up questions with needs_followup=true in <assessment_json>. "
        "Otherwise provide the full clinical assessment and set needs_followup=false."
    )


def build_interview_transcript(
    messages: list[tuple[str, str]],
    patient_context: dict | None = None,
    turn_count: int = 1,
    force_finalize: bool = False,
) -> str:
    """Format multi-turn patient/assistant Q&A into a single structured conversation context."""
    lines: list[str] = []
    for role, content in messages:
        label = "Patient" if role == "patient" else "MedGemma"
        lines.append(f"{label}: {content}")

    if patient_context:
        ctx_parts = [f"{k}={v}" for k, v in patient_context.items() if v not in (None, "")]
        if ctx_parts:
            lines.append(f"Patient Context: {', '.join(ctx_parts)}")

    lines.append(f"Interview Status: patient_turn={turn_count}/{MAX_INTERVIEW_TURNS}, force_finalize={str(force_finalize).lower()}")
    if force_finalize or turn_count >= MAX_INTERVIEW_TURNS:
        lines.append("CRITICAL INSTRUCTION: You MUST provide the final clinical assessment now and set needs_followup=false.")
    return "\n".join(lines)


def _default_followup_for_brief_symptom(symptom_text: str) -> tuple[str, list[str], list[str]]:
    is_thai = bool(re.search(r"[\u0E00-\u0E7F]", symptom_text))
    lower = symptom_text.lower()
    if is_thai:
        if "เจ็บคอ" in lower or "ไอ" in lower:
            questions = [
                "อาการนี้เป็นมากี่วันแล้วครับ?",
                "มีไข้สูง หนาวสั่น หรือปวดเมื่อยตามตัวร่วมด้วยไหมครับ?",
                "มีน้ำมูก ไอมีเสมหะ หรือกลืนน้ำลายแล้วเจ็บมาก/เห็นจุดหนองที่ลำคอไหมครับ?",
            ]
            replies = [
                "เป็นมา 2 วัน มีไข้ต่ำๆ และมีน้ำมูกใส",
                "เป็นมา 3 วัน มีไข้สูง ปวดเมื่อยตัว และไอแห้ง",
                "เจ็บคอมากเวลาลืน มีไข้ แต่ไม่มีไอหรือน้ำมูก",
            ]
        elif "ปวดท้อง" in lower or "ท้อง" in lower:
            questions = [
                "ปวดบริเวณไหนของท้องครับ (ลิ้นปี่ ขวาบน ขวาล่าง หรือปวดบิดทั่วท้อง)?",
                "มีคลื่นไส้ อาเจียน ถ่ายเหลว หรือเรอเปรี้ยวร่วมด้วยไหมครับ?",
                "เริ่มปวดหลังรับประทานอาหารหรือเป็นมากี่ชั่วโมง/กี่วันแล้วครับ?",
            ]
            replies = [
                "ปวดแสบลิ้นปี่ เรอเปรี้ยว หลังกินมื้อเย็น",
                "ปวดบิดท้อง ถ่ายเหลวหลายรอบหลังกินอาหารทะเล",
                "ปวดท้องขวาล่างมากขึ้นเรื่อยๆ ร่วมกับมีไข้",
            ]
        elif "ปวดหัว" in lower or "ปวดศีรษะ" in lower:
            questions = [
                "ปวดบริเวณไหนครับ (ข้างเดียวตุ้บๆ รอบศีรษะ หรือท้ายทอย)?",
                "มีอาการคลื่นไส้ แพ้แสง ไข้ หรือปวดกระบอกตาร่วมด้วยไหมครับ?",
                "เป็นมานานกี่ชั่วโมง/กี่วันแล้ว และเคยเป็นมาก่อนไหมครับ?",
            ]
            replies = [
                "ปวดตุ้บๆ ข้างเดียว แพ้แสง คลื่นไส้ มา 6 ชั่วโมง",
                "ปวดตึงรอบศีรษะและท้ายทอยช่วงทำงานหนัก ไม่มีไข้",
                "ปวดหัวร่วมกับไข้สูงและปวดกระบอกตามา 3 วัน",
            ]
        else:
            questions = [
                "อาการนี้เริ่มเป็นมานานกี่ชั่วโมงหรือกี่วันแล้วครับ?",
                "มีอาการอื่นร่วมด้วยไหมครับ เช่น ไข้ ไอ คลื่นไส้ เวียนศีรษะ หรือผื่น?",
                "อาการรุนแรงระดับไหน (1-10) และมีโรคประจำตัวหรือยาที่ทานประจำไหมครับ?",
            ]
            replies = [
                "เป็นมา 2 วัน มีไข้ต่ำๆ อ่อนเพลีย",
                "เป็นมา 3 วัน อาการค่อนข้างรบกวนชีวิตประจำวัน",
                "ไม่มีไข้ ไม่มีโรคประจำตัว",
            ]
        md = (
            f"รับทราบอาการ **“{symptom_text.strip()}”** แล้วครับ เพื่อให้ MedGemma 2 ประเมินโรคได้แม่นยำขึ้น "
            "รบกวนช่วยบอกข้อมูลเพิ่มเติมอีกเล็กน้อยนะครับ:\n\n"
            + "\n".join(f"{i}. {q}" for i, q in enumerate(questions, start=1))
        )
        return md, questions, replies

    questions = [
        "How long have you been experiencing this symptom (hours or days)?",
        "Are there any accompanying symptoms such as fever, cough, nausea, rash, or fatigue?",
        "How severe is it (1-10), and do you have any chronic conditions?",
    ]
    replies = [
        "Started 2 days ago with mild fever and runny nose",
        "Started 3 days ago with high fever and dry cough",
        "No fever, mild discomfort only",
    ]
    md = (
        f"I noted your symptom **\"{symptom_text.strip()}\"**. To narrow down the possible cause more accurately, "
        "could you answer a few quick follow-up questions?\n\n"
        + "\n".join(f"{i}. {q}" for i, q in enumerate(questions, start=1))
    )
    return md, questions, replies


def parse_structured_assessment(
    raw_answer: str,
    symptom_text: str,
    disease_catalog: list[tuple[str, str, str]] | None = None,
    turn_count: int = 1,
    force_finalize: bool = False,
) -> ParsedAssessment:
    """Extract optional <assessment_json> metadata from LLM output with graceful catalog & follow-up fallback."""
    match = ASSESSMENT_JSON_RE.search(raw_answer)
    display_markdown = ASSESSMENT_JSON_RE.sub("", raw_answer).strip()

    needs_followup: bool | None = None
    confidence: float | None = None
    followup_questions: list[str] = []
    quick_replies: list[str] = []
    predicted_disease: str | None = None
    predicted_icd10: str | None = None
    differentials: list[dict] = []
    red_flags_detected = False

    valid_codes = {code.upper(): (code, name_th, name_en) for code, name_th, name_en in (disease_catalog or [])}

    if match:
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                if "needs_followup" in parsed:
                    needs_followup = bool(parsed.get("needs_followup"))
                raw_conf = parsed.get("confidence")
                if isinstance(raw_conf, (int, float)):
                    confidence = max(0.0, min(1.0, float(raw_conf)))
                if isinstance(parsed.get("followup_questions"), list):
                    followup_questions = [str(q).strip() for q in parsed["followup_questions"] if str(q).strip()][:5]
                if isinstance(parsed.get("quick_replies"), list):
                    quick_replies = [str(r).strip() for r in parsed["quick_replies"] if str(r).strip()][:4]

                predicted_disease = parsed.get("predicted_disease") or None
                raw_code = parsed.get("predicted_icd10")
                if isinstance(raw_code, str) and raw_code.strip():
                    norm = raw_code.strip().upper()
                    if not valid_codes:
                        predicted_icd10 = norm
                    elif norm in valid_codes:
                        predicted_icd10 = valid_codes[norm][0]
                    else:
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

    if not red_flags_detected:
        symptom_lower = symptom_text.lower()
        red_flags_detected = any(kw in symptom_lower for kw in RED_FLAG_KEYWORDS)

    # Safety & turn-limit overrides: NEVER delay red-flag emergencies or force_finalize
    if force_finalize or red_flags_detected or turn_count >= MAX_INTERVIEW_TURNS:
        needs_followup = False

    # Fallback heuristic for very brief single-symptom inputs when LLM omitted needs_followup
    if needs_followup is None:
        trimmed = symptom_text.strip()
        has_detail_hint = any(hint in trimmed.lower() for hint in DETAIL_HINT_KEYWORDS)
        if turn_count == 1 and len(trimmed) < 28 and not has_detail_hint and not red_flags_detected:
            needs_followup = True
            confidence = confidence if confidence is not None else 0.35
            fallback_md, fallback_qs, fallback_replies = _default_followup_for_brief_symptom(trimmed)
            if not followup_questions:
                followup_questions = fallback_qs
            if not quick_replies:
                quick_replies = fallback_replies
            if not display_markdown:
                display_markdown = fallback_md
        else:
            needs_followup = False

    if needs_followup and not followup_questions:
        fallback_md, fallback_qs, fallback_replies = _default_followup_for_brief_symptom(symptom_text)
        followup_questions = fallback_qs
        if not quick_replies:
            quick_replies = fallback_replies
        if not display_markdown:
            display_markdown = fallback_md

    # Fallback catalog matching for final assessment when LLM omitted disease metadata
    if not needs_followup and not predicted_disease and disease_catalog:
        combined_lower = f"{display_markdown}\n{symptom_text}".lower()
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
                            "confidence": 0.78,
                            "rationale": "Matched from MedGemma clinical response",
                        }
                    )
                break

    effective_confidence = (
        confidence
        if confidence is not None
        else (0.35 if needs_followup else 0.82)
    )

    return ParsedAssessment(
        display_markdown=display_markdown or raw_answer.strip(),
        needs_followup=bool(needs_followup),
        confidence=round(effective_confidence, 2),
        followup_questions=followup_questions,
        quick_replies=quick_replies,
        predicted_disease=None if needs_followup else predicted_disease,
        predicted_icd10=None if needs_followup else predicted_icd10,
        differential_diagnoses=[] if needs_followup else differentials,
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
