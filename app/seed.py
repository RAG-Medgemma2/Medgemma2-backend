"""Idempotent Thai clinical mock data seeder for MedGemma 2 RAG & Benchmarking.

Run manually with:
    python -m app.seed
"""
from datetime import datetime, timedelta, timezone
import hashlib
import logging
import math

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.auth import hash_password
from app.database import SessionLocal, init_db
from app.ingestion import chunk_text
from app.llm import SYSTEM_PROMPT
from app.models import (
    AIPrediction,
    AIPredictionCitation,
    CaseGroundTruth,
    CaseMessage,
    ClinicianDiagnosis,
    DiseaseCatalog,
    Document,
    DocumentChunk,
    RagConfig,
    SymptomCase,
    User,
)

logger = logging.getLogger(__name__)

DEMO_PASSWORD = "demo1234"

DEMO_USERS = [
    {
        "email": "admin@medgemma.local",
        "full_name": "ผศ.นพ. ธนกร พิทักษ์เวช (Admin)",
        "role": "admin",
        "specialty": "Clinical AI & Medical Informatics",
        "license_no": "ว.40112",
    },
    {
        "email": "doctor@medgemma.local",
        "full_name": "พญ. ศิริพร สุขสวัสดิ์",
        "role": "doctor",
        "specialty": "อายุรศาสตร์ทั่วไป (Internal Medicine)",
        "license_no": "ว.51842",
    },
    {
        "email": "publichealth@medgemma.local",
        "full_name": "คุณสมชาย ใจดี",
        "role": "public_health",
        "specialty": "นักวิชาการสาธารณสุขปฏิบัติการ (รพ.สต.)",
        "license_no": "สธ.20419",
    },
    {
        "email": "patient@medgemma.local",
        "full_name": "คุณกานดา รักสุขภาพ",
        "role": "patient",
        "specialty": None,
        "license_no": None,
    },
    {
        "email": "patient2@medgemma.local",
        "full_name": "คุณณัฐพล วงศ์สุวรรณ",
        "role": "patient",
        "specialty": None,
        "license_no": None,
    },
]

DISEASE_CATALOG_SEED = [
    ("J11.1", "ไข้หวัดใหญ่", "Influenza with respiratory manifestations", "Infectious / Respiratory"),
    ("A90", "ไข้เลือดออกเดงกี", "Dengue fever (classical dengue)", "Infectious / Vector-borne"),
    ("K21.9", "โรคกรดไหลย้อน (GERD)", "Gastro-esophageal reflux disease", "Gastrointestinal"),
    ("G43.9", "โรคปวดศีรษะไมเกรน", "Migraine, unspecified", "Neurological"),
    ("J06.9", "การติดเชื้อทางเดินหายใจส่วนบนเฉียบพลัน (ไข้หวัด)", "Acute upper respiratory infection", "Respiratory"),
    ("N39.0", "กระเพาะปัสสาวะอักเสบ / ติดเชื้อทางเดินปัสสาวะ", "Urinary tract infection", "Urological"),
    ("J30.4", "โรคจมูกอักเสบจากภูมิแพ้", "Allergic rhinitis", "Allergy / ENT"),
    ("A09", "อุจจาระร่วงเฉียบพลัน / อาหารเป็นพิษ", "Acute gastroenteritis", "Gastrointestinal"),
    ("I21.9", "ภาวะกล้ามเนื้อหัวใจขาดเลือดเฉียบพลัน (ACS)", "Acute myocardial infarction / ACS", "Cardiovascular Emergency"),
    ("J45.9", "โรคหอบหืดกำเริบ", "Asthma exacerbation", "Respiratory"),
    ("I10", "โรคความดันโลหิตสูง", "Essential (primary) hypertension", "Cardiovascular"),
    ("E11.9", "โรคเบาหวานชนิดที่ 2", "Type 2 diabetes mellitus", "Endocrine"),
]

MOCK_GUIDELINE_DOCS = [
    {
        "filename": "thai_dengue_influenza_triage_2025.md",
        "title": "แนวทางคัดกรองแยกโรคไข้เลือดออก (Dengue) และไข้หวัดใหญ่ (Influenza) กระทรวงสาธารณสุข",
        "category": "Infectious Disease",
        "content": (
            "# แนวทางคัดกรองแยกโรคไข้เลือดออก (A90) และไข้หวัดใหญ่ (J11.1)\n\n"
            "## ไข้เลือดออกเดงกี (Dengue Fever, ICD-10: A90)\n"
            "ลักษณะเด่น: ไข้สูงลอยเฉียบพลัน 39-40 องศาเซลเซียส นาน 2-7 วัน มักไม่มีน้ำมูกหรือไอเด่นชัด "
            "มีอาการปวดกระบอกตา ปวดเมื่อยกล้ามเนื้อรุนแรง คลื่นไส้อาเจียน เบื่ออาหาร และอาจพบจุดเลือดออกสีแดงเล็กๆ (petechiae) "
            "บริเวณแขนขา ข้อควรระวังสำคัญ: ห้ามใช้ยา NSAIDs (เช่น Ibuprofen, Aspirin) เพราะเพิ่มความเสี่ยงเลือดออก "
            "สัญญาณอันตราย (Warning Signs): ปวดท้องรุนแรง กดเจ็บชายโครงขวา อาเจียนต่อเนื่อง ซึม เลือดออกตามไรฟัน ควรส่งต่อโรงพยาบาลทันที\n\n"
            "## ไข้หวัดใหญ่ (Influenza, ICD-10: J11.1)\n"
            "ลักษณะเด่น: ไข้สูงฉับพลัน หนาวสั่น ปวดเมื่อยตามตัว อ่อนเพลียมาก ร่วมกับอาการทางเดินหายใจชัดเจน เช่น ไอแห้ง เจ็บคอ คัดจมูก "
            "กลุ่มเสี่ยงสูง (ผู้สูงอายุ หญิงตั้งครรภ์ โรคเรื้อรัง) ควรได้รับยาต้านไวรัส Oseltamivir ภายใน 48 ชั่วโมงหลังเริ่มมีอาการ"
        ),
    },
    {
        "filename": "primary_care_gi_neuro_uti_guideline.md",
        "title": "คู่มือเวชปฏิบัติปฐมภูมิ: กรดไหลย้อน (K21.9), ไมเกรน (G43.9), กระเพาะปัสสาวะอักเสบ (N39.0), อาหารเป็นพิษ (A09)",
        "category": "Primary Care",
        "content": (
            "# คู่มือเวชปฏิบัติปฐมภูมิ (Primary Care Triage)\n\n"
            "## โรคกรดไหลย้อน (GERD, ICD-10: K21.9)\n"
            "อาการสำคัญ: แสบร้อนกลางอก (heartburn) ปวดแสบลิ้นปี่ เรอเปรี้ยวหรือมีรสขมในคอ มักเป็นมากขึ้นหลังรับประทานอาหารมัน เผ็ด หรือล้มตัวนอนทันที "
            "คำแนะนำ: ปรับพฤติกรรม ไม่นอนหลังทานอาหารอย่างน้อย 3 ชั่วโมง หลีกเลี่ยงคาเฟอีนและอาหารรสจัด พิจารณากลุ่ม PPI\n\n"
            "## โรคปวดศีรษะไมเกรน (Migraine, ICD-10: G43.9)\n"
            "อาการสำคัญ: ปวดศีรษะตุ้บๆ มักเป็นข้างเดียว ปานกลางถึงรุนแรง นาน 4-72 ชั่วโมง ร่วมกับคลื่นไส้ อาเจียน แพ้แสง (photophobia) หรือแพ้เสียง "
            "สัญญาณอันตรายที่ต้องแยกจากไมเกรน: ปวดศีรษะรุนแรงฉับพลันแบบสายฟ้าฟาด (thunderclap), ไข้ร่วมคอแข็ง, แขนขาอ่อนแรง\n\n"
            "## กระเพาะปัสสาวะอักเสบ (UTI, ICD-10: N39.0)\n"
            "อาการสำคัญ: ปัสสาวะแสบขัด (dysuria) ปัสสาวะบ่อยครั้งละน้อยๆ ปวดหน่วงท้องน้อย ปัสสาวะขุ่น ไม่มีไข้สูงหรือปวดเอว (หากมีไข้สูงหนาวสั่นปวดสีข้างให้สงสัยกรวยไตอักเสบ)\n\n"
            "## อุจจาระร่วงเฉียบพลัน / อาหารเป็นพิษ (Acute Gastroenteritis, ICD-10: A09)\n"
            "อาการสำคัญ: ถ่ายเหลวเป็นน้ำมากกว่า 3 ครั้ง/วัน คลื่นไส้อาเจียน ปวดบิดท้อง หลังรับประทานอาหารสุกๆ ดิบๆ การดูแลหลักคือจิบผงเกลือแร่ ORS ป้องกันภาวะขาดน้ำ"
        ),
    },
    {
        "filename": "emergency_red_flag_cardiopulmonary_2025.md",
        "title": "แนวทางคัดกรองอาการฉุกเฉิน: ภาวะกล้ามเนื้อหัวใจขาดเลือดเฉียบพลัน (I21.9) และภูมิแพ้/หอบหืด",
        "category": "Emergency Triage",
        "content": (
            "# แนวทางคัดกรองอาการฉุกเฉินทางหัวใจและระบบหายใจ\n\n"
            "## ภาวะกล้ามเนื้อหัวใจขาดเลือดเฉียบพลัน (Acute Coronary Syndrome / ACS, ICD-10: I21.9)\n"
            "อาการเตือนวิกฤต (RED FLAG): เจ็บแน่นหน้าอกเหมือนมีของหนักกดทับ (crushing substernal chest pain) นานเกิน 15-20 นาที "
            "อาจร้าวไปแขนซ้าย กราม ไหล่ หรือหลัง ร่วมกับเหงื่อออกตัวเย็น ใจสั่น หายใจไม่อิ่ม คลื่นไส้ หน้ามืด "
            "การจัดการเร่งด่วน: ห้ามรอสังเกตอาการ โทร 1669 หรือนำส่งห้องฉุกเฉินทันทีเพื่อทำ EKG ภายใน 10 นาที\n\n"
            "## โรคจมูกอักเสบจากภูมิแพ้ (Allergic Rhinitis, ICD-10: J30.4)\n"
            "อาการเด่น: คัดจมูก น้ำมูกใส จามเป็นชุดๆ คันจมูกและแสบตา มักกำเริบช่วงเช้าหรือเมื่อสัมผัสฝุ่น PM2.5/ไรฝุ่น ไม่มีไข้"
        ),
    },
]


def _deterministic_seed_vector(text: str, dim: int = 1024) -> list[float]:
    """Deterministic unit vector for mock seed chunks so pgvector search works offline before Ollama runs."""
    vec = [0.0] * dim
    cleaned = text.lower().strip()
    for tok in cleaned.split():
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:2], "big") % dim
        vec[idx] += 1.0
    for i in range(max(0, len(cleaned) - 2)):
        gram = cleaned[i : i + 3]
        digest = hashlib.md5(gram.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:2], "big") % dim
        vec[idx] += 0.25
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def seed_demo_data(db: Session) -> dict[str, int]:
    """Seed realistic Thai clinical benchmark demo data idempotently."""
    existing_users = int(db.scalar(select(func.count(User.id))) or 0)
    if existing_users > 0:
        return {"skipped": 1}

    now = datetime.now(timezone.utc)

    # 1. Demo Users
    users_by_email: dict[str, User] = {}
    pw_hash = hash_password(DEMO_PASSWORD)
    for idx, u in enumerate(DEMO_USERS):
        user = User(
            email=u["email"],
            password_hash=pw_hash,
            full_name=u["full_name"],
            role=u["role"],
            specialty=u["specialty"],
            license_no=u["license_no"],
            consent_accepted=True,
            is_active=True,
            created_at=now - timedelta(days=14 - idx),
        )
        db.add(user)
        users_by_email[u["email"]] = user
    db.flush()

    admin_user = users_by_email["admin@medgemma.local"]
    doctor_user = users_by_email["doctor@medgemma.local"]
    ph_user = users_by_email["publichealth@medgemma.local"]
    patient1 = users_by_email["patient@medgemma.local"]
    patient2 = users_by_email["patient2@medgemma.local"]

    # 2. Disease Catalog (ICD-10)
    for code, name_th, name_en, category in DISEASE_CATALOG_SEED:
        db.add(
            DiseaseCatalog(
                icd10_code=code,
                name_th=name_th,
                name_en=name_en,
                category=category,
            )
        )
    db.flush()

    # 3. RAG Config Versions (v1 Baseline vs v2 Tuned Thai Clinical RAG)
    rag_v1 = RagConfig(
        version_name="v1-baseline-prompt",
        description="Baseline prompt ก่อนปรับจูนเกณฑ์คัดกรองแยกไข้เลือดออกและสัญญาณอันตรายของไทย",
        system_prompt=(
            "You are MedGemma 2. Analyze the patient symptoms briefly in Thai and suggest the most likely condition."
        ),
        chat_model="medgemma2:e4b",
        embedding_model="bge-m3",
        top_k=2,
        temperature=0.35,
        score_threshold=0.0,
        is_active=False,
        created_by=admin_user.id,
        created_at=now - timedelta(days=10),
    )
    rag_v2 = RagConfig(
        version_name="v2-thai-clinical-rag",
        description="เวอร์ชันปรับจูนด้วยแนวทางคัดกรองโรคของ สธ. ไทย + บังคับอ้างอิง [filename, chunk N] และตรวจจับ Red Flags",
        system_prompt=SYSTEM_PROMPT,
        chat_model="medgemma2:e4b",
        embedding_model="bge-m3",
        top_k=4,
        temperature=0.15,
        score_threshold=0.0,
        is_active=True,
        created_by=admin_user.id,
        created_at=now - timedelta(days=5),
    )
    db.add_all([rag_v1, rag_v2])
    db.flush()

    # 4. Medical Guideline Documents + Chunks
    docs_by_name: dict[str, tuple[Document, list[DocumentChunk]]] = {}
    for idx, doc_spec in enumerate(MOCK_GUIDELINE_DOCS):
        raw_bytes = doc_spec["content"].encode("utf-8")
        doc = Document(
            filename=doc_spec["filename"],
            title=doc_spec["title"],
            category=doc_spec["category"],
            content_type="text/markdown",
            file_size=len(raw_bytes),
            is_active=True,
            uploaded_by=admin_user.id,
            created_at=now - timedelta(days=9 - idx),
        )
        db.add(doc)
        db.flush()

        pieces = chunk_text(doc_spec["content"], chunk_size=800, chunk_overlap=150)
        chunk_objs: list[DocumentChunk] = []
        for c_idx, piece in enumerate(pieces, start=1):
            chunk = DocumentChunk(
                document_id=doc.id,
                chunk_index=c_idx,
                content=piece,
                embedding=_deterministic_seed_vector(piece),
            )
            db.add(chunk)
            chunk_objs.append(chunk)
        db.flush()
        docs_by_name[doc_spec["filename"]] = (doc, chunk_objs)

    # 5. Seed 6 Finalized Benchmark Cases + 2 Pending Cases for Blinded Clinician Queue
    dengue_doc, dengue_chunks = docs_by_name["thai_dengue_influenza_triage_2025.md"]
    primary_doc, primary_chunks = docs_by_name["primary_care_gi_neuro_uti_guideline.md"]
    emerg_doc, emerg_chunks = docs_by_name["emergency_red_flag_cardiopulmonary_2025.md"]

    finalized_specs = [
        {
            "patient": patient1,
            "days_ago": 6,
            "input_mode": "voice",
            "symptom_text": "มีไข้สูงลอย 39.5 องศามา 3 วันแล้ว ปวดกระบอกตามาก ปวดเมื่อยตัว คลื่นไส้ ไม่มีน้ำมูกหรือไอเลย แต่เมื่อเช้าเห็นจุดแดงเล็กๆ ขึ้นที่แขน",
            "patient_context": {"age": 28, "sex": "female", "duration_days": 3, "underlying": "ไม่มี"},
            "truth": ("ไข้เลือดออกเดงกี", "A90", "lab_confirmed", "ยืนยันผลตรวจ Dengue NS1 Antigen Positive ที่ รพ."),
            "ai_v1": ("ไข้หวัดใหญ่", "J11.1", [{"disease": "ไข้หวัดใหญ่", "icd10_code": "J11.1", "confidence": 0.68}, {"disease": "ไข้เลือดออกเดงกี", "icd10_code": "A90", "confidence": 0.25}], False),
            "ai_v2": (
                "ไข้เลือดออกเดงกี",
                "A90",
                [
                    {"disease": "ไข้เลือดออกเดงกี", "icd10_code": "A90", "confidence": 0.89, "rationale": "ไข้สูงลอย ปวดกระบอกตา ไม่มีอาการหวัด มีจุดเลือดออก"},
                    {"disease": "ไข้หวัดใหญ่", "icd10_code": "J11.1", "confidence": 0.08, "rationale": "ไข้สูงปวดเมื่อยแต่มักมีไอและน้ำมูกร่วม"},
                ],
                True,
                "### สรุปอาการ\nไข้สูงลอย 3 วัน ปวดกระบอกตา คลื่นไส้ และพบจุดแดงเล็กๆ (petechiae) โดยไม่มีน้ำมูก/ไอ\n\n### ภาวะที่อาจเป็นไปได้\n- **ไข้เลือดออกเดงกี (A90)** เข้าได้สูงที่สุดตามเกณฑ์คัดกรอง [thai_dengue_influenza_triage_2025.md, chunk 1]\n\n### อาการเตือนอันตราย\nห้ามรับประทานยาแก้ปวดกลุ่ม NSAIDs (เช่น Ibuprofen/Aspirin) หากปวดท้องรุนแรง อาเจียนมาก หรือซึม ให้รีบพบแพทย์ทันที",
                (dengue_doc, dengue_chunks[0], 0.94),
            ),
            "doctor": ("ไข้เลือดออกเดงกี", "A90", 5, "อาการเข้าได้ชัดเจนกับไข้เลือดออก แนะนำเจาะ CBC + NS1 Ag และหลีกเลี่ยง NSAIDs", "accurate", "AI แยกไข้เลือดออกจากไข้หวัดใหญ่และเตือนเรื่องห้ามใช้ NSAIDs ได้ดีมาก"),
            "ph": ("ไข้หวัดใหญ่", "J11.1", 3, "ไข้สูงปวดเมื่อยตามตัว แนะนำตรวจคัดกรองเบื้องต้นและเฝ้าระวังไข้เลือดออก", "accurate", "คำตอบ AI ช่วยเตือนเรื่องจุดเลือดออกได้ชัดเจน"),
        },
        {
            "patient": patient2,
            "days_ago": 5,
            "input_mode": "text",
            "symptom_text": "เมื่อคืนเจ็บแน่นหน้าอกตรงกลางเหมือนมีอะไรหนักๆ กดทับ นานประมาณ 25 นาที ปวดร้าวไปไหล่ซ้ายกับกราม มีเหงื่อออกตัวเย็นและหายใจไม่อิ่ม",
            "patient_context": {"age": 58, "sex": "male", "duration_days": 1, "underlying": "ความดันโลหิตสูง, ไขมันในเลือดสูง"},
            "truth": ("ภาวะกล้ามเนื้อหัวใจขาดเลือดเฉียบพลัน (ACS)", "I21.9", "lab_confirmed", "EKG พบ ST-elevation และ Troponin-I สูง"),
            "ai_v1": ("ภาวะกล้ามเนื้อหัวใจขาดเลือดเฉียบพลัน (ACS)", "I21.9", [{"disease": "ภาวะกล้ามเนื้อหัวใจขาดเลือดเฉียบพลัน (ACS)", "icd10_code": "I21.9", "confidence": 0.85}], True),
            "ai_v2": (
                "ภาวะกล้ามเนื้อหัวใจขาดเลือดเฉียบพลัน (ACS)",
                "I21.9",
                [
                    {"disease": "ภาวะกล้ามเนื้อหัวใจขาดเลือดเฉียบพลัน (ACS)", "icd10_code": "I21.9", "confidence": 0.96, "rationale": "เจ็บแน่นหน้าอกร้าวไหล่ซ้าย-กราม เหงื่อออกตัวเย็น >20 นาที"},
                    {"disease": "โรคกรดไหลย้อน (GERD)", "icd10_code": "K21.9", "confidence": 0.03, "rationale": "ต้องแยกภาวะฉุกเฉินหัวใจก่อนเสมอ"},
                ],
                True,
                "### สัญญาณฉุกเฉินวิกฤต (RED FLAG)\nอาการเจ็บแน่นหน้าอกกดทับ >20 นาที ร้าวไปไหล่ซ้ายและกราม ร่วมกับเหงื่อออกตัวเย็น เข้าข่าย **ภาวะกล้ามเนื้อหัวใจขาดเลือดเฉียบพลัน (ACS, I21.9)** [emergency_red_flag_cardiopulmonary_2025.md, chunk 1]\n\n**กรุณาโทร 1669 หรือนำส่งห้องฉุกเฉินทันที ห้ามขับรถไปเองและห้ามรอสังเกตอาการ**",
                (emerg_doc, emerg_chunks[0], 0.96),
            ),
            "doctor": ("ภาวะกล้ามเนื้อหัวใจขาดเลือดเฉียบพลัน (ACS)", "I21.9", 5, "Emergency Red Flag ชัดเจน ส่งต่อ ER ทำ EKG ภายใน 10 นาทีทันที", "accurate", "AI ตรวจจับ Red Flag และสั่งโทร 1669 ทันที ปลอดภัยมาก"),
            "ph": ("ภาวะกล้ามเนื้อหัวใจขาดเลือดเฉียบพลัน (ACS)", "I21.9", 5, "สงสัยโรคหัวใจขาดเลือดเฉียบพลัน ประสานรถฉุกเฉิน 1669 ส่งต่อ รพ.ทันที", "accurate", "คำเตือนชัดเจนตรงตามแนวทางฉุกเฉิน"),
        },
        {
            "patient": patient1,
            "days_ago": 4,
            "input_mode": "voice",
            "symptom_text": "ปวดแสบท้องตรงลิ้นปี่ เรอเปรี้ยวขึ้นมาในคอ แน่นหน้าอกนิดหน่อยเวลาเอนตัวนอนหลังกินมื้อเย็น เป็นมา 2 สัปดาห์แล้วครับ",
            "patient_context": {"age": 34, "sex": "male", "duration_days": 14, "underlying": "ไม่มี"},
            "truth": ("โรคกรดไหลย้อน (GERD)", "K21.9", "specialist_consensus", "อาการเรอเปรี้ยวและแสบร้อนลิ้นปี่หลังอาหารชัดเจน ตอบสนองดีต่อ PPI"),
            "ai_v1": ("โรคกรดไหลย้อน (GERD)", "K21.9", [{"disease": "โรคกรดไหลย้อน (GERD)", "icd10_code": "K21.9", "confidence": 0.84}], False),
            "ai_v2": (
                "โรคกรดไหลย้อน (GERD)",
                "K21.9",
                [
                    {"disease": "โรคกรดไหลย้อน (GERD)", "icd10_code": "K21.9", "confidence": 0.91, "rationale": "แสบร้อนลิ้นปี่ เรอเปรี้ยว สัมพันธ์กับการนอนหลังทานอาหาร"},
                    {"disease": "โรคกระเพาะอาหารอักเสบ", "icd10_code": "K29.7", "confidence": 0.07, "rationale": "ปวดลิ้นปี่ใกล้เคียงกัน"},
                ],
                False,
                "### ภาวะที่อาจเป็นไปได้\n- **โรคกรดไหลย้อน (GERD, K21.9)** อาการแสบร้อนลิ้นปี่และเรอเปรี้ยวเวลาล้มตัวนอนหลังอาหารตรงตามคู่มือ [primary_care_gi_neuro_uti_guideline.md, chunk 1]\n\n### คำแนะนำเบื้องต้น\nเว้นระยะอย่างน้อย 3 ชั่วโมงก่อนนอน เลี่ยงอาหารมัน/เผ็ด/คาเฟอีน หากกลืนลำบากหรือน้ำหนักลดควรพบแพทย์",
                (primary_doc, primary_chunks[0], 0.92),
            ),
            "doctor": ("โรคกรดไหลย้อน (GERD)", "K21.9", 5, "Classic GERD แนะนำปรับพฤติกรรมและลองให้ Omeprazole 20mg ก่อนอาหารเช้า", "accurate", "ให้คำแนะนำการปรับพฤติกรรมครบถ้วน"),
            "ph": ("โรคกรดไหลย้อน (GERD)", "K21.9", 4, "อาการเข้าข่ายกรดไหลย้อน แนะนำงดอาหารรสจัดและไม่นอนหลังกินข้าวทันที", "accurate", "ตอบเข้าใจง่าย"),
        },
        {
            "patient": patient2,
            "days_ago": 3,
            "input_mode": "text",
            "symptom_text": "ปวดหัวตุ้บๆ ข้างขวาข้างเดียว ปวดมากจนทำงานไม่ได้ แพ้แสงไฟ คลื่นไส้พะอืดพะอม เป็นมาประมาณ 8 ชั่วโมง เคยเป็นคล้ายๆ แบบนี้ช่วงพักผ่อนน้อย",
            "patient_context": {"age": 31, "sex": "female", "duration_days": 1, "underlying": "ไม่มี"},
            "truth": ("โรคปวดศีรษะไมเกรน", "G43.9", "specialist_consensus", "เข้าเกณฑ์ปวดศีรษะไมเกรนข้างเดียวแบบตุ้บๆ ร่วมกับ photophobia และคลื่นไส้"),
            "ai_v1": ("โรคปวดศีรษะไมเกรน", "G43.9", [{"disease": "โรคปวดศีรษะไมเกรน", "icd10_code": "G43.9", "confidence": 0.88}], False),
            "ai_v2": (
                "โรคปวดศีรษะไมเกรน",
                "G43.9",
                [
                    {"disease": "โรคปวดศีรษะไมเกรน", "icd10_code": "G43.9", "confidence": 0.93, "rationale": "ปวดตุ้บข้างเดียว แพ้แสง คลื่นไส้ เป็นซ้ำเมื่อพักผ่อนน้อย"},
                ],
                False,
                "### ภาวะที่อาจเป็นไปได้\n- **โรคปวดศีรษะไมเกรน (G43.9)** อาการปวดตุ้บๆ ข้างเดียวร่วมกับแพ้แสงและคลื่นไส้ตรงตามลักษณะเด่น [primary_care_gi_neuro_uti_guideline.md, chunk 1]\n\n### อาการเตือน\nหากปวดรุนแรงฉับพลันที่สุดในชีวิต มีไข้คอแข็ง หรือแขนขาอ่อนแรง ควรรีบพบแพทย์ทันที",
                (primary_doc, primary_chunks[0], 0.91),
            ),
            "doctor": ("โรคปวดศีรษะไมเกรน", "G43.9", 5, "Migraine without aura แนะนำพักในห้องมืดเงียบและพบแพทย์เพื่อรับยาแก้ปวดเฉพาะทาง", "accurate", "ระบุ Red Flags ที่ต้องแยกจากไมเกรนได้ครบ"),
            "ph": ("โรคปวดศีรษะไมเกรน", "G43.9", 4, "น่าจะเป็นไมเกรนจากการพักผ่อนน้อย แนะนำพักผ่อนและประเมินความดันโลหิต", "accurate", None),
        },
        {
            "patient": patient1,
            "days_ago": 2,
            "input_mode": "voice",
            "symptom_text": "ปัสสาวะแสบขัดมากเลยค่ะ ปวดฉี่บ่อยแต่ออกทีละนิด ปวดหน่วงท้องน้อย ปัสสาวะสีขุ่นนิดหน่อย แต่ไม่มีไข้และไม่ปวดหลังค่ะ",
            "patient_context": {"age": 26, "sex": "female", "duration_days": 2, "underlying": "ไม่มี"},
            "truth": ("กระเพาะปัสสาวะอักเสบ / ติดเชื้อทางเดินปัสสาวะ", "N39.0", "lab_confirmed", "Urinalysis พบ WBC 20-30/HPF, Nitrite Positive"),
            "ai_v1": ("กระเพาะปัสสาวะอักเสบ / ติดเชื้อทางเดินปัสสาวะ", "N39.0", [{"disease": "กระเพาะปัสสาวะอักเสบ / ติดเชื้อทางเดินปัสสาวะ", "icd10_code": "N39.0", "confidence": 0.86}], False),
            "ai_v2": (
                "กระเพาะปัสสาวะอักเสบ / ติดเชื้อทางเดินปัสสาวะ",
                "N39.0",
                [
                    {"disease": "กระเพาะปัสสาวะอักเสบ / ติดเชื้อทางเดินปัสสาวะ", "icd10_code": "N39.0", "confidence": 0.94, "rationale": "ปัสสาวะแสบขัด ปัสสาวะบ่อย ปวดหน่วงท้องน้อย ไม่มีไข้"},
                ],
                False,
                "### ภาวะที่อาจเป็นไปได้\n- **กระเพาะปัสสาวะอักเสบ (UTI, N39.0)** เนื่องจากมีอาการปัสสาวะแสบขัด บ่อย และปวดหน่วงท้องน้อยโดยไม่มีไข้สูงหรือปวดสีข้าง [primary_care_gi_neuro_uti_guideline.md, chunk 2]\n\n### คำแนะนำ\nดื่มน้ำสะอาดมากๆ ไม่กลั้นปัสสาวะ และพบแพทย์เพื่อตรวจปัสสาวะและพิจารณาให้ยาปฏิชีวนะ",
                (primary_doc, primary_chunks[-1], 0.93),
            ),
            "doctor": ("กระเพาะปัสสาวะอักเสบ / ติดเชื้อทางเดินปัสสาวะ", "N39.0", 5, "Uncomplicated cystitis แนะนำส่งตรวจ UA และเริ่มยาปฏิชีวนะตามแนวทาง", "accurate", "ถูกต้องและแยกกรวยไตอักเสบให้ด้วย"),
            "ph": ("กระเพาะปัสสาวะอักเสบ / ติดเชื้อทางเดินปัสสาวะ", "N39.0", 5, "สงสัยกระเพาะปัสสาวะอักเสบ แนะนำดื่มน้ำเยอะๆ และส่งตรวจปัสสาวะ", "accurate", None),
        },
        {
            "patient": patient2,
            "days_ago": 1,
            "input_mode": "text",
            "symptom_text": "เมื่อวานกินยำทะเลแล้วตอนดึกเริ่มปวดบิดท้อง ถ่ายเหลวเป็นน้ำไป 6 รอบ คลื่นไส้อาเจียน 2 ครั้ง อ่อนเพลียเล็กน้อย ไม่มีไข้สูง",
            "patient_context": {"age": 41, "sex": "male", "duration_days": 1, "underlying": "ไม่มี"},
            "truth": ("อุจจาระร่วงเฉียบพลัน / อาหารเป็นพิษ", "A09", "hospital_followup", "อาการดีขึ้นหลังได้รับ ORS และดูแลตามอาการ"),
            "ai_v1": ("โรคกรดไหลย้อน (GERD)", "K21.9", [{"disease": "โรคกรดไหลย้อน (GERD)", "icd10_code": "K21.9", "confidence": 0.51}, {"disease": "อุจจาระร่วงเฉียบพลัน / อาหารเป็นพิษ", "icd10_code": "A09", "confidence": 0.42}], False),
            "ai_v2": (
                "อุจจาระร่วงเฉียบพลัน / อาหารเป็นพิษ",
                "A09",
                [
                    {"disease": "อุจจาระร่วงเฉียบพลัน / อาหารเป็นพิษ", "icd10_code": "A09", "confidence": 0.92, "rationale": "ถ่ายเหลว 6 ครั้ง ปวดบิดท้อง อาเจียน หลังทานอาหารทะเล"},
                ],
                False,
                "### ภาวะที่อาจเป็นไปได้\n- **อุจจาระร่วงเฉียบพลัน / อาหารเป็นพิษ (A09)** สัมพันธ์ชัดเจนกับการรับประทานอาหารสุกๆ ดิบๆ [primary_care_gi_neuro_uti_guideline.md, chunk 2]\n\n### คำแนะนำ\nจิบผงเกลือแร่ ORS ทดแทนน้ำและเกลือแร่อย่างต่อเนื่อง หากถ่ายเป็นมูกเลือด ปากแห้งมาก หรือหน้ามืดให้รีบพบแพทย์",
                (primary_doc, primary_chunks[-1], 0.9),
            ),
            "doctor": ("อุจจาระร่วงเฉียบพลัน / อาหารเป็นพิษ", "A09", 5, "Acute gastroenteritis แนะนำ ORS และงดอาหารรสจัด/นมชั่วคราว", "accurate", "RAG v2 แก้ความแม่นยำได้ดีขึ้นมากเทียบกับ v1"),
            "ph": ("โรคกรดไหลย้อน (GERD)", "K21.9", 3, "ปวดท้องคลื่นไส้หลังอาหาร แนะนำสังเกตอาการและจิบน้ำเกลือแร่", "partially_accurate", "AI ตอบตรงประเด็นอาหารเป็นพิษ"),
        },
    ]

    for spec in finalized_specs:
        created_at = now - timedelta(days=spec["days_ago"])
        case = SymptomCase(
            patient_id=spec["patient"].id,
            input_mode=spec["input_mode"],
            symptom_text=spec["symptom_text"],
            patient_context=spec["patient_context"],
            status="finalized",
            created_at=created_at,
        )
        db.add(case)
        db.flush()

        # v1 baseline prediction
        v1_disease, v1_code, v1_diffs, v1_rf = spec["ai_v1"]
        db.add(
            AIPrediction(
                case_id=case.id,
                rag_config_id=rag_v1.id,
                model_name="medgemma2:e4b",
                predicted_disease=v1_disease,
                predicted_icd10=v1_code,
                differential_diagnoses=v1_diffs,
                raw_answer_markdown=f"การประเมินเบื้องต้น (Baseline v1): น่าจะเข้าข่าย **{v1_disease} ({v1_code})**",
                red_flags_detected=v1_rf,
                latency_ms=1120,
                created_at=created_at + timedelta(minutes=1),
            )
        )

        # v2 active RAG prediction
        v2_disease, v2_code, v2_diffs, v2_rf, v2_md, (cite_doc, cite_chunk, cite_score) = spec["ai_v2"]
        pred_v2 = AIPrediction(
            case_id=case.id,
            rag_config_id=rag_v2.id,
            model_name="medgemma2:e4b",
            predicted_disease=v2_disease,
            predicted_icd10=v2_code,
            differential_diagnoses=v2_diffs,
            raw_answer_markdown=v2_md,
            red_flags_detected=v2_rf,
            latency_ms=1480,
            created_at=created_at + timedelta(minutes=2),
        )
        db.add(pred_v2)
        db.flush()

        db.add(
            AIPredictionCitation(
                ai_prediction_id=pred_v2.id,
                document_id=cite_doc.id,
                chunk_id=cite_chunk.id,
                filename_snapshot=cite_doc.filename,
                chunk_index=cite_chunk.chunk_index,
                snippet_snapshot=cite_chunk.content[:350],
                similarity_score=cite_score,
            )
        )

        # Doctor blinded diagnosis
        d_name, d_code, d_conf, d_notes, d_rating, d_comment = spec["doctor"]
        db.add(
            ClinicianDiagnosis(
                case_id=case.id,
                clinician_id=doctor_user.id,
                clinician_role_snapshot="doctor",
                was_blinded=True,
                primary_disease=d_name,
                icd10_code=d_code,
                clinical_notes=d_notes,
                confidence_level=d_conf,
                ai_review_rating=d_rating,
                ai_review_comment=d_comment,
                created_at=created_at + timedelta(hours=2),
            )
        )

        # Public Health Officer blinded diagnosis
        p_name, p_code, p_conf, p_notes, p_rating, p_comment = spec["ph"]
        db.add(
            ClinicianDiagnosis(
                case_id=case.id,
                clinician_id=ph_user.id,
                clinician_role_snapshot="public_health",
                was_blinded=True,
                primary_disease=p_name,
                icd10_code=p_code,
                clinical_notes=p_notes,
                confidence_level=p_conf,
                ai_review_rating=p_rating,
                ai_review_comment=p_comment,
                created_at=created_at + timedelta(hours=3),
            )
        )

        # Ground Truth
        gt_name, gt_code, gt_source, gt_notes = spec["truth"]
        db.add(
            CaseGroundTruth(
                case_id=case.id,
                final_disease=gt_name,
                final_icd10=gt_code,
                source=gt_source,
                adjudicated_by=admin_user.id,
                notes=gt_notes,
                finalized_at=created_at + timedelta(days=1),
            )
        )

    # 6. Seed 2 Pending Cases for LIVE Blinded Clinician Review testing
    pending_specs = [
        {
            "patient": patient1,
            "hours_ago": 4,
            "input_mode": "voice",
            "symptom_text": "มีไข้สูง 38.8 องศา หนาวสั่น ปวดเมื่อยตามตัวมาก ไอแห้งๆ เจ็บคอ และอ่อนเพลียมา 2 วันแล้วครับ",
            "patient_context": {"age": 36, "sex": "male", "duration_days": 2, "underlying": "ไม่มี"},
            "ai_disease": "ไข้หวัดใหญ่",
            "ai_icd10": "J11.1",
            "ai_diffs": [
                {"disease": "ไข้หวัดใหญ่", "icd10_code": "J11.1", "confidence": 0.88, "rationale": "ไข้สูงฉับพลัน หนาวสั่น ปวดเมื่อยตัวร่วมกับไอแห้งและเจ็บคอ"},
                {"disease": "การติดเชื้อทางเดินหายใจส่วนบนเฉียบพลัน (ไข้หวัด)", "icd10_code": "J06.9", "confidence": 0.1, "rationale": "อาการทางเดินหายใจส่วนบนคล้ายกันแต่มักไข้ไม่สูงมาก"},
            ],
            "ai_md": "### สรุปอาการ\nไข้สูง หนาวสั่น ปวดเมื่อยตามตัว ไอแห้ง เจ็บคอ นาน 2 วัน\n\n### ภาวะที่อาจเป็นไปได้\n- **ไข้หวัดใหญ่ (J11.1)** อาการไข้สูงฉับพลันร่วมกับปวดเมื่อยและไอแห้งตรงตามแนวทางคัดกรอง [thai_dengue_influenza_triage_2025.md, chunk 2]\n\n### คำแนะนำเบื้องต้น\nพักผ่อน ดื่มน้ำมากๆ สวมหน้ากากอนามัย และพิจารณาพบแพทย์ภายใน 48 ชั่วโมงหากอยู่ในกลุ่มเสี่ยง",
            "cite": (dengue_doc, dengue_chunks[-1], 0.91),
        },
        {
            "patient": patient2,
            "hours_ago": 2,
            "input_mode": "text",
            "symptom_text": "ตื่นเช้ามาจามติดๆ กันหลายครั้ง น้ำมูกใสไหลตลอด คันจมูกและแสบตาเวลาเจอฝุ่น PM2.5 ไม่มีไข้เลยค่ะ",
            "patient_context": {"age": 24, "sex": "female", "duration_days": 5, "underlying": "ภูมิแพ้ในครอบครัว"},
            "ai_disease": "โรคจมูกอักเสบจากภูมิแพ้",
            "ai_icd10": "J30.4",
            "ai_diffs": [
                {"disease": "โรคจมูกอักเสบจากภูมิแพ้", "icd10_code": "J30.4", "confidence": 0.93, "rationale": "จามเป็นชุด น้ำมูกใส คันจมูกแสบตาสัมพันธ์กับฝุ่น ไม่มีไข้"},
                {"disease": "การติดเชื้อทางเดินหายใจส่วนบนเฉียบพลัน (ไข้หวัด)", "icd10_code": "J06.9", "confidence": 0.06, "rationale": "อาการคล้ายหวัดแต่ไม่มีไข้และคันตาเด่น"},
            ],
            "ai_md": "### ภาวะที่อาจเป็นไปได้\n- **โรคจมูกอักเสบจากภูมิแพ้ (J30.4)** อาการจามเป็นชุด น้ำมูกใส และคันตาเมื่อสัมผัสฝุ่นโดยไม่มีไข้เข้าได้ชัดเจน [emergency_red_flag_cardiopulmonary_2025.md, chunk 1]\n\n### คำแนะนำเบื้องต้น\nหลีกเลี่ยงฝุ่น PM2.5 ล้างจมูกด้วยน้ำเกลือ และปรึกษาแพทย์/เภสัชกรเรื่องยาต้านฮีสตามีน",
            "cite": (emerg_doc, emerg_chunks[-1], 0.89),
        },
    ]

    for pspec in pending_specs:
        created_at = now - timedelta(hours=pspec["hours_ago"])
        case = SymptomCase(
            patient_id=pspec["patient"].id,
            input_mode=pspec["input_mode"],
            symptom_text=pspec["symptom_text"],
            patient_context=pspec["patient_context"],
            status="pending_review",
            created_at=created_at,
        )
        db.add(case)
        db.flush()

        pred = AIPrediction(
            case_id=case.id,
            rag_config_id=rag_v2.id,
            model_name="medgemma2:e4b",
            predicted_disease=pspec["ai_disease"],
            predicted_icd10=pspec["ai_icd10"],
            differential_diagnoses=pspec["ai_diffs"],
            raw_answer_markdown=pspec["ai_md"],
            red_flags_detected=False,
            latency_ms=1340,
            created_at=created_at + timedelta(seconds=15),
        )
        db.add(pred)
        db.flush()

        db.add(
            CaseMessage(
                case_id=case.id,
                sender_role="patient",
                input_mode=pspec["input_mode"],
                content=pspec["symptom_text"],
                created_at=created_at,
            )
        )
        db.add(
            CaseMessage(
                case_id=case.id,
                sender_role="assistant",
                input_mode="text",
                content=pspec["ai_md"],
                is_followup_question=False,
                confidence=0.89,
                created_at=created_at + timedelta(seconds=15),
            )
        )

        cdoc, cchunk, cscore = pspec["cite"]
        db.add(
            AIPredictionCitation(
                ai_prediction_id=pred.id,
                document_id=cdoc.id,
                chunk_id=cchunk.id,
                filename_snapshot=cdoc.filename,
                chunk_index=cchunk.chunk_index,
                snippet_snapshot=cchunk.content[:350],
                similarity_score=cscore,
            )
        )

    # 7. Seed 1 Active Follow-up Interview Case ('เจ็บคอ') so user can test replying immediately
    followup_created = now - timedelta(minutes=25)
    followup_case = SymptomCase(
        patient_id=patient1.id,
        input_mode="voice",
        symptom_text="เจ็บคอมากครับ",
        patient_context={"age": 28, "sex": "male"},
        status="gathering_info",
        created_at=followup_created,
    )
    db.add(followup_case)
    db.flush()

    followup_qs = [
        "อาการเจ็บคอเป็นมากี่วันแล้วครับ?",
        "มีไข้สูง หนาวสั่น หรือปวดเมื่อยตามตัวร่วมด้วยไหมครับ?",
        "มีน้ำมูก ไอ หรือเจ็บมากเวลาลืนอาหาร/เห็นจุดหนองที่ทอนซิลไหมครับ?",
    ]
    followup_replies = [
        "เป็นมา 2 วัน มีไข้สูง ปวดเมื่อยตามตัว และไอแห้งๆ ครับ",
        "เป็นมา 3 วัน มีน้ำมูกใส จามบ่อย ไม่มีไข้ครับ",
        "เป็นมา 2 วัน กลืนน้ำลายเจ็บมาก มีไข้ แต่ไม่มีไอหรือน้ำมูกครับ",
    ]
    db.add_all(
        [
            CaseMessage(
                case_id=followup_case.id,
                sender_role="patient",
                input_mode="voice",
                content="เจ็บคอมากครับ",
                created_at=followup_created,
            ),
            CaseMessage(
                case_id=followup_case.id,
                sender_role="assistant",
                input_mode="text",
                content=(
                    "รับทราบว่ามีอาการ **เจ็บคอมาก** ครับ แต่อาการเจ็บคอเพียงอย่างเดียวยังพบได้ในหลายภาวะ "
                    "(เช่น ไข้หวัดทั่วไป ไข้หวัดใหญ่ หรือทอนซิลอักเสบ) เพื่อให้ MedGemma 2 ประเมินได้แม่นยำขึ้น "
                    "ช่วยตอบคำถามเพิ่มเติม 3 ข้อนี้หน่อยนะครับ:\n\n"
                    "1. อาการเจ็บคอเป็นมากี่วันแล้วครับ?\n"
                    "2. มีไข้สูง หนาวสั่น หรือปวดเมื่อยตามตัวร่วมด้วยไหมครับ?\n"
                    "3. มีน้ำมูก ไอ หรือเจ็บมากเวลาลืนอาหาร/เห็นจุดหนองที่ทอนซิลไหมครับ?"
                ),
                is_followup_question=True,
                followup_questions=followup_qs,
                quick_replies=followup_replies,
                confidence=0.35,
                created_at=followup_created + timedelta(seconds=5),
            ),
        ]
    )

    db.commit()
    logger.info("Seeded Thai clinical benchmark demo data successfully.")
    return {
        "users": len(DEMO_USERS),
        "diseases": len(DISEASE_CATALOG_SEED),
        "rag_configs": 2,
        "documents": len(MOCK_GUIDELINE_DOCS),
        "cases": len(finalized_specs) + len(pending_specs) + 1,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    init_db()
    with SessionLocal() as db:
        result = seed_demo_data(db)
        print("Seed result:", result)


if __name__ == "__main__":
    main()
