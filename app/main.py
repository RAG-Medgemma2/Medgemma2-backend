from contextlib import asynccontextmanager
import logging
import time

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import func, or_, select, text
from sqlalchemy.orm import Session, selectinload

from app.auth import (
    create_access_token,
    get_current_user,
    get_optional_user,
    hash_password,
    require_roles,
    verify_password,
)
from app.config import get_settings
from app.database import SessionLocal, get_db, init_db
from app.evaluation import build_evaluation_summary
from app.ingestion import chunk_text, extract_text, validate_filename
from app.llm import (
    LLMProvider,
    build_interview_transcript,
    get_llm_client,
    parse_structured_assessment,
)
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
from app.rag import retrieve_similar_chunks
from app.schemas import (
    AIPredictionResponse,
    AIReviewUpdate,
    AuthResponse,
    CaseCreateRequest,
    CaseMessageCreate,
    CaseMessageResponse,
    ChatRequest,
    ChatResponse,
    Citation,
    ClinicianDiagnosisCreate,
    ClinicianDiagnosisResponse,
    DeleteDocumentResponse,
    DemoAccountInfo,
    DemoLoginRequest,
    DifferentialItem,
    DiseaseItem,
    DocumentResponse,
    DocumentUpdateRequest,
    EvaluationSummaryResponse,
    GroundTruthResponse,
    GroundTruthUpsert,
    HealthResponse,
    LoginRequest,
    RagConfigCreate,
    RagConfigResponse,
    RegisterRequest,
    SymptomCaseResponse,
    UserPublic,
)
from app.seed import DEMO_PASSWORD, DEMO_USERS, seed_demo_data

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    settings = get_settings()
    if settings.auto_seed_demo:
        try:
            with SessionLocal() as db:
                seed_demo_data(db)
        except Exception as exc:  # pragma: no cover - startup best-effort seed
            logger.warning("Auto-seed skipped or failed: %s", exc)
    yield


def _case_load_options():
    return (
        selectinload(SymptomCase.patient),
        selectinload(SymptomCase.messages),
        selectinload(SymptomCase.ai_predictions).selectinload(AIPrediction.rag_config),
        selectinload(SymptomCase.ai_predictions).selectinload(AIPrediction.citations),
        selectinload(SymptomCase.clinician_diagnoses).selectinload(ClinicianDiagnosis.clinician),
        selectinload(SymptomCase.ground_truth).selectinload(CaseGroundTruth.adjudicator),
    )


def _load_case_with_relations(db: Session, case_id: str) -> SymptomCase | None:
    return db.scalar(
        select(SymptomCase)
        .where(SymptomCase.id == case_id)
        .options(*_case_load_options())
    )


def _serialize_message(msg: CaseMessage) -> CaseMessageResponse:
    return CaseMessageResponse(
        id=msg.id,
        case_id=msg.case_id,
        sender_role=msg.sender_role,
        input_mode=msg.input_mode,
        content=msg.content,
        is_followup_question=msg.is_followup_question,
        followup_questions=list(msg.followup_questions or []),
        quick_replies=list(msg.quick_replies or []),
        confidence=msg.confidence,
        created_at=msg.created_at,
    )


def _serialize_prediction(pred: AIPrediction) -> AIPredictionResponse:
    diffs = []
    for item in pred.differential_diagnoses or []:
        if isinstance(item, dict) and item.get("disease"):
            diffs.append(
                DifferentialItem(
                    disease=str(item["disease"]),
                    icd10_code=item.get("icd10_code"),
                    confidence=item.get("confidence"),
                    rationale=item.get("rationale"),
                )
            )
    citations = [
        Citation(
            document_id=c.document_id,
            filename=c.filename_snapshot,
            chunk_index=c.chunk_index,
            snippet=c.snippet_snapshot,
            score=c.similarity_score,
        )
        for c in pred.citations
    ]
    return AIPredictionResponse(
        id=pred.id,
        case_id=pred.case_id,
        rag_config_id=pred.rag_config_id,
        rag_version_name=pred.rag_config.version_name if pred.rag_config else None,
        model_name=pred.model_name,
        predicted_disease=pred.predicted_disease,
        predicted_icd10=pred.predicted_icd10,
        confidence_score=pred.confidence_score,
        differential_diagnoses=diffs,
        raw_answer_markdown=pred.raw_answer_markdown,
        red_flags_detected=pred.red_flags_detected,
        latency_ms=pred.latency_ms,
        citations=citations,
        created_at=pred.created_at,
    )


def _serialize_clinician_diagnosis(diag: ClinicianDiagnosis) -> ClinicianDiagnosisResponse:
    diffs = []
    for item in diag.differential_diagnoses or []:
        if isinstance(item, dict) and item.get("disease"):
            diffs.append(
                DifferentialItem(
                    disease=str(item["disease"]),
                    icd10_code=item.get("icd10_code"),
                    confidence=item.get("confidence"),
                    rationale=item.get("rationale"),
                )
            )
    return ClinicianDiagnosisResponse(
        id=diag.id,
        case_id=diag.case_id,
        clinician_id=diag.clinician_id,
        clinician_name=diag.clinician.full_name if diag.clinician else "Clinician",
        clinician_role_snapshot=diag.clinician_role_snapshot,
        clinician_specialty=diag.clinician.specialty if diag.clinician else None,
        was_blinded=diag.was_blinded,
        primary_disease=diag.primary_disease,
        icd10_code=diag.icd10_code,
        differential_diagnoses=diffs,
        clinical_notes=diag.clinical_notes,
        confidence_level=diag.confidence_level,
        ai_review_rating=diag.ai_review_rating,
        ai_review_comment=diag.ai_review_comment,
        created_at=diag.created_at,
    )


def _serialize_ground_truth(gt: CaseGroundTruth | None) -> GroundTruthResponse | None:
    if gt is None:
        return None
    return GroundTruthResponse(
        id=gt.id,
        case_id=gt.case_id,
        final_disease=gt.final_disease,
        final_icd10=gt.final_icd10,
        source=gt.source,
        adjudicated_by=gt.adjudicated_by,
        adjudicator_name=gt.adjudicator.full_name if gt.adjudicator else None,
        notes=gt.notes,
        finalized_at=gt.finalized_at,
    )


def _serialize_case_for_user(case: SymptomCase, viewer: User) -> SymptomCaseResponse:
    """Serialize a case with Blinded Review enforcement for doctors/public health officers.

    In blinded mode, clinicians still see all patient symptom replies and follow-up intake
    questions so they have the same clinical history as the AI, while the AI's final
    diagnosis message and AIPrediction remain strictly hidden until they submit their diagnosis.
    """
    is_clinician = viewer.role in ("doctor", "public_health")
    viewer_has_diagnosed = any(d.clinician_id == viewer.id for d in case.clinician_diagnoses)
    blinded = is_clinician and not viewer_has_diagnosed and case.ground_truth is None

    serialized_preds = [] if blinded else [_serialize_prediction(p) for p in case.ai_predictions]
    latest_pred = serialized_preds[0] if serialized_preds else None

    visible_messages = [
        _serialize_message(m)
        for m in case.messages
        if not blinded or m.sender_role == "patient" or m.is_followup_question
    ]

    visible_diags = (
        []
        if blinded
        else [_serialize_clinician_diagnosis(d) for d in case.clinician_diagnoses]
    )

    return SymptomCaseResponse(
        id=case.id,
        patient_id=case.patient_id,
        patient_name=case.patient.full_name if case.patient else "ผู้รับบริการทั่วไป",
        input_mode=case.input_mode,
        symptom_text=case.symptom_text,
        patient_context=case.patient_context,
        status=case.status,
        needs_followup=(case.status == "gathering_info"),
        blinded=blinded,
        messages=visible_messages,
        latest_ai_prediction=latest_pred,
        ai_predictions=serialized_preds,
        clinician_diagnoses=visible_diags,
        ground_truth=None if blinded else _serialize_ground_truth(case.ground_truth),
        created_at=case.created_at,
    )


def _process_interview_turn(
    db: Session,
    llm: LLMProvider,
    case: SymptomCase,
    force_finalize: bool = False,
    top_k_override: int | None = None,
    record_assistant_message: bool = True,
) -> tuple[AIPrediction | None, CaseMessage | None]:
    """Run one adaptive symptom-interview turn: ask follow-up questions if uncertain, or finalize AI prediction."""
    settings = get_settings()
    active_rag = db.scalar(select(RagConfig).where(RagConfig.is_active.is_(True)))
    effective_top_k = top_k_override or (active_rag.top_k if active_rag else 4)
    effective_temp = active_rag.temperature if active_rag else 0.2
    effective_threshold = active_rag.score_threshold if active_rag else 0.0
    effective_prompt = active_rag.system_prompt if active_rag else None

    history_rows = list(
        db.scalars(
            select(CaseMessage)
            .where(CaseMessage.case_id == case.id)
            .order_by(CaseMessage.created_at.asc())
        ).all()
    )

    if history_rows:
        transcript_pairs = [(m.sender_role, m.content) for m in history_rows]
        patient_messages = [m.content for m in history_rows if m.sender_role == "patient"]
        turn_count = max(1, len(patient_messages))
        combined_patient_text = "\n".join(patient_messages)
    else:
        transcript_pairs = [("patient", case.symptom_text)]
        turn_count = 1
        combined_patient_text = case.symptom_text

    active_chunk_total = int(
        db.scalar(
            select(func.count(DocumentChunk.id))
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(Document.is_active.is_(True))
        )
        or 0
    )

    started = time.perf_counter()
    contexts = []
    if active_chunk_total > 0:
        try:
            query_embedding = llm.embed_texts([combined_patient_text])[0]
            contexts = retrieve_similar_chunks(
                db,
                query_embedding,
                top_k=effective_top_k,
                score_threshold=effective_threshold,
            )
        except Exception as exc:
            logger.exception("Failed to embed user symptoms")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Embedding service error: {exc}",
            ) from exc

    enriched_question = build_interview_transcript(
        transcript_pairs,
        patient_context=case.patient_context,
        turn_count=turn_count,
        force_finalize=force_finalize,
    )

    try:
        raw_answer = llm.generate_answer(
            enriched_question,
            contexts,
            system_prompt_override=effective_prompt if contexts else None,
            temperature=effective_temp,
        )
    except TypeError:
        raw_answer = llm.generate_answer(enriched_question, contexts)
    except Exception as exc:
        logger.exception("Failed to generate answer from chat model")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Chat model service error: {exc}",
        ) from exc

    latency_ms = int((time.perf_counter() - started) * 1000)

    catalog_rows = [
        (d.icd10_code, d.name_th, d.name_en)
        for d in db.scalars(select(DiseaseCatalog)).all()
    ]
    parsed = parse_structured_assessment(
        raw_answer,
        combined_patient_text,
        catalog_rows,
        turn_count=turn_count,
        force_finalize=force_finalize,
    )

    assistant_msg: CaseMessage | None = None
    if record_assistant_message:
        assistant_msg = CaseMessage(
            case_id=case.id,
            sender_role="assistant",
            input_mode="text",
            content=parsed.display_markdown,
            is_followup_question=parsed.needs_followup,
            followup_questions=parsed.followup_questions if parsed.needs_followup else None,
            quick_replies=parsed.quick_replies if parsed.needs_followup else None,
            confidence=parsed.confidence,
        )
        db.add(assistant_msg)

    if parsed.needs_followup and not force_finalize:
        case.status = "gathering_info"
        db.commit()
        db.expire_all()
        return None, assistant_msg

    catalog_code_set = {code for code, _, _ in catalog_rows}
    db_icd10 = parsed.predicted_icd10 if parsed.predicted_icd10 in catalog_code_set else None

    pred = AIPrediction(
        case_id=case.id,
        rag_config_id=active_rag.id if active_rag else None,
        model_name=active_rag.chat_model if active_rag else settings.chat_model,
        predicted_disease=parsed.predicted_disease,
        predicted_icd10=db_icd10,
        confidence_score=parsed.confidence,
        differential_diagnoses=parsed.differential_diagnoses,
        raw_answer_markdown=parsed.display_markdown,
        red_flags_detected=parsed.red_flags_detected,
        latency_ms=latency_ms,
    )
    db.add(pred)
    db.flush()

    for ctx in contexts:
        db.add(
            AIPredictionCitation(
                ai_prediction_id=pred.id,
                document_id=ctx.document_id,
                chunk_id=ctx.chunk_id,
                filename_snapshot=ctx.filename,
                chunk_index=ctx.chunk_index,
                snippet_snapshot=ctx.content,
                similarity_score=ctx.score,
            )
        )

    if case.status == "gathering_info":
        case.status = "pending_review"

    db.commit()
    db.expire_all()
    return pred, assistant_msg


def create_app() -> FastAPI:
    app = FastAPI(
        title="MedGemma 2 Clinical RAG & Benchmark API",
        description="Multi-role Medical Symptom Triage, Adaptive Follow-up Interview, Admin RAG Tuning, Blinded Clinician Review, and Accuracy Evaluation API.",
        version="2.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- Health ---
    @app.get("/health", response_model=HealthResponse, tags=["Health"])
    def health_check(db: Session = Depends(get_db)) -> HealthResponse:
        settings = get_settings()
        try:
            db.execute(text("SELECT 1"))
            db_status = "connected"
        except Exception as exc:
            logger.error("Database health check failed: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Database connection unavailable.",
            ) from exc

        return HealthResponse(
            status="ok",
            database=db_status,
            chat_model=settings.chat_model,
            embedding_model=settings.embedding_model,
        )

    # --- Auth & Users ---
    def _get_or_ensure_demo_user(
        db: Session, role: str = "patient", email: str | None = None
    ) -> User:
        target_spec = None
        if email:
            target_spec = next(
                (u for u in DEMO_USERS if u["email"].lower() == email.strip().lower()),
                None,
            )
        if target_spec is None:
            target_spec = next((u for u in DEMO_USERS if u["role"] == role), DEMO_USERS[0])

        user = db.scalar(select(User).where(User.email == target_spec["email"]))
        if user is None:
            seed_demo_data(db)
            user = db.scalar(select(User).where(User.email == target_spec["email"]))
        if user is None:
            user = User(
                email=target_spec["email"],
                password_hash=hash_password(DEMO_PASSWORD),
                full_name=target_spec["full_name"],
                role=target_spec["role"],
                specialty=target_spec["specialty"],
                license_no=target_spec["license_no"],
                consent_accepted=True,
                is_active=True,
            )
            db.add(user)
            db.commit()
            db.refresh(user)
        return user

    @app.get("/api/auth/demo-accounts", response_model=list[DemoAccountInfo], tags=["Auth"])
    def list_demo_accounts() -> list[DemoAccountInfo]:
        return [
            DemoAccountInfo(
                email=u["email"],
                password=DEMO_PASSWORD,
                full_name=u["full_name"],
                role=u["role"],
                specialty=u["specialty"],
            )
            for u in DEMO_USERS
        ]

    @app.post("/api/auth/demo-login", response_model=AuthResponse, tags=["Auth"])
    def demo_login(payload: DemoLoginRequest, db: Session = Depends(get_db)) -> AuthResponse:
        """One-click demo account sign-in (auto-seeds demo user if DB is fresh)."""
        user = _get_or_ensure_demo_user(db, role=payload.role, email=payload.email)
        return AuthResponse(access_token=create_access_token(user), user=UserPublic.model_validate(user))

    @app.post("/api/auth/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED, tags=["Auth"])
    def register(payload: RegisterRequest, db: Session = Depends(get_db)) -> AuthResponse:
        email = payload.email.strip().lower()
        existing = db.scalar(select(User).where(User.email == email))
        if existing is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Email is already registered.",
            )

        user = User(
            email=email,
            password_hash=hash_password(payload.password),
            full_name=payload.full_name.strip(),
            role=payload.role,
            specialty=payload.specialty,
            license_no=payload.license_no,
            consent_accepted=payload.consent_accepted,
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        return AuthResponse(access_token=create_access_token(user), user=UserPublic.model_validate(user))

    @app.post("/api/auth/login", response_model=AuthResponse, tags=["Auth"])
    def login(payload: LoginRequest, db: Session = Depends(get_db)) -> AuthResponse:
        email = payload.email.strip().lower()
        user = db.scalar(select(User).where(User.email == email))
        if user is None or not verify_password(payload.password, user.password_hash):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email or password.",
            )
        if not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="User account is inactive.",
            )
        return AuthResponse(access_token=create_access_token(user), user=UserPublic.model_validate(user))

    @app.get("/api/auth/me", response_model=UserPublic, tags=["Auth"])
    def get_me(user: User = Depends(get_current_user)) -> UserPublic:
        return UserPublic.model_validate(user)

    # --- Disease Catalog ---
    @app.get("/api/diseases", response_model=list[DiseaseItem], tags=["Catalog"])
    def list_diseases(
        q: str | None = Query(default=None, max_length=100),
        db: Session = Depends(get_db),
    ) -> list[DiseaseItem]:
        stmt = select(DiseaseCatalog).order_by(DiseaseCatalog.icd10_code.asc())
        if q and q.strip():
            term = f"%{q.strip()}%"
            stmt = stmt.where(
                or_(
                    DiseaseCatalog.icd10_code.ilike(term),
                    DiseaseCatalog.name_th.ilike(term),
                    DiseaseCatalog.name_en.ilike(term),
                    DiseaseCatalog.category.ilike(term),
                )
            )
        rows = db.scalars(stmt).all()
        return [DiseaseItem.model_validate(r) for r in rows]

    # --- Documents (Admin RAG Knowledge Base) ---
    @app.post(
        "/api/documents",
        response_model=DocumentResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Documents"],
    )
    async def upload_document(
        file: UploadFile = File(...),
        title: str | None = Form(default=None),
        category: str | None = Form(default=None),
        db: Session = Depends(get_db),
        llm: LLMProvider = Depends(get_llm_client),
        admin: User = Depends(require_roles("admin")),
    ) -> DocumentResponse:
        settings = get_settings()
        filename = file.filename or ""

        try:
            validate_filename(filename)
            raw_bytes = await file.read()
            extracted_text = extract_text(raw_bytes, filename)
            chunks = chunk_text(
                extracted_text,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
            if not chunks:
                raise ValueError("Document produced zero text chunks.")
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        try:
            embeddings = llm.embed_texts(chunks)
        except Exception as exc:
            logger.exception("Failed to generate embeddings for '%s'", filename)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Embedding service error: {exc}",
            ) from exc

        doc = Document(
            filename=filename,
            title=(title or filename).strip(),
            category=(category or "Clinical Guideline").strip(),
            content_type=file.content_type,
            file_size=len(raw_bytes),
            is_active=True,
            uploaded_by=admin.id,
        )
        db.add(doc)
        db.flush()

        for idx, (chunk_content, vector) in enumerate(zip(chunks, embeddings), start=1):
            db.add(
                DocumentChunk(
                    document_id=doc.id,
                    chunk_index=idx,
                    content=chunk_content,
                    embedding=vector,
                )
            )

        db.commit()
        db.refresh(doc)

        return DocumentResponse(
            id=doc.id,
            filename=doc.filename,
            title=doc.title,
            category=doc.category,
            content_type=doc.content_type,
            file_size=doc.file_size,
            is_active=doc.is_active,
            chunk_count=len(chunks),
            created_at=doc.created_at,
        )

    @app.get("/api/documents", response_model=list[DocumentResponse], tags=["Documents"])
    def list_documents(db: Session = Depends(get_db)) -> list[DocumentResponse]:
        stmt = (
            select(
                Document,
                func.count(DocumentChunk.id).label("chunk_count"),
            )
            .outerjoin(DocumentChunk, DocumentChunk.document_id == Document.id)
            .group_by(Document.id)
            .order_by(Document.created_at.desc())
        )
        rows = db.execute(stmt).all()
        return [
            DocumentResponse(
                id=doc.id,
                filename=doc.filename,
                title=doc.title,
                category=doc.category,
                content_type=doc.content_type,
                file_size=doc.file_size,
                is_active=doc.is_active,
                chunk_count=int(chunk_count),
                created_at=doc.created_at,
            )
            for doc, chunk_count in rows
        ]

    @app.patch("/api/documents/{doc_id}", response_model=DocumentResponse, tags=["Documents"])
    def update_document(
        doc_id: str,
        payload: DocumentUpdateRequest,
        db: Session = Depends(get_db),
        _admin: User = Depends(require_roles("admin")),
    ) -> DocumentResponse:
        doc = db.get(Document, doc_id)
        if doc is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document '{doc_id}' not found.")

        if payload.title is not None:
            doc.title = payload.title.strip()
        if payload.category is not None:
            doc.category = payload.category.strip()
        if payload.is_active is not None:
            doc.is_active = payload.is_active

        db.commit()
        db.refresh(doc)
        chunk_count = int(
            db.scalar(select(func.count(DocumentChunk.id)).where(DocumentChunk.document_id == doc.id)) or 0
        )
        return DocumentResponse(
            id=doc.id,
            filename=doc.filename,
            title=doc.title,
            category=doc.category,
            content_type=doc.content_type,
            file_size=doc.file_size,
            is_active=doc.is_active,
            chunk_count=chunk_count,
            created_at=doc.created_at,
        )

    @app.delete(
        "/api/documents/{doc_id}",
        response_model=DeleteDocumentResponse,
        tags=["Documents"],
    )
    def delete_document(
        doc_id: str,
        db: Session = Depends(get_db),
        _admin: User = Depends(require_roles("admin")),
    ) -> DeleteDocumentResponse:
        doc = db.get(Document, doc_id)
        if doc is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{doc_id}' not found.",
            )

        filename = doc.filename
        db.delete(doc)
        db.commit()
        return DeleteDocumentResponse(status="deleted", id=doc_id, filename=filename)

    # --- Admin RAG Config Versioning ---
    @app.get("/api/admin/rag-configs", response_model=list[RagConfigResponse], tags=["Admin RAG"])
    def list_rag_configs(
        db: Session = Depends(get_db),
        _user: User = Depends(require_roles("admin", "doctor", "public_health")),
    ) -> list[RagConfigResponse]:
        configs = db.scalars(select(RagConfig).order_by(RagConfig.created_at.desc())).all()
        return [RagConfigResponse.model_validate(c) for c in configs]

    @app.post(
        "/api/admin/rag-configs",
        response_model=RagConfigResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Admin RAG"],
    )
    def create_rag_config(
        payload: RagConfigCreate,
        db: Session = Depends(get_db),
        admin: User = Depends(require_roles("admin")),
    ) -> RagConfigResponse:
        existing = db.scalar(select(RagConfig).where(RagConfig.version_name == payload.version_name.strip()))
        if existing is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"RAG config version '{payload.version_name}' already exists.",
            )

        if payload.activate:
            for prev in db.scalars(select(RagConfig).where(RagConfig.is_active.is_(True))).all():
                prev.is_active = False

        config = RagConfig(
            version_name=payload.version_name.strip(),
            description=payload.description,
            system_prompt=payload.system_prompt,
            chat_model=payload.chat_model,
            embedding_model=payload.embedding_model,
            top_k=payload.top_k,
            temperature=payload.temperature,
            score_threshold=payload.score_threshold,
            is_active=payload.activate,
            created_by=admin.id,
        )
        db.add(config)
        db.commit()
        db.refresh(config)
        return RagConfigResponse.model_validate(config)

    @app.post("/api/admin/rag-configs/{config_id}/activate", response_model=RagConfigResponse, tags=["Admin RAG"])
    def activate_rag_config(
        config_id: str,
        db: Session = Depends(get_db),
        _admin: User = Depends(require_roles("admin")),
    ) -> RagConfigResponse:
        target = db.get(RagConfig, config_id)
        if target is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="RAG config not found.")

        for prev in db.scalars(select(RagConfig).where(RagConfig.is_active.is_(True))).all():
            prev.is_active = False
        target.is_active = True
        db.commit()
        db.refresh(target)
        return RagConfigResponse.model_validate(target)

    # --- Symptom Cases, Follow-up Interview & Clinician Blinded Review ---
    @app.post("/api/cases", response_model=SymptomCaseResponse, status_code=status.HTTP_201_CREATED, tags=["Cases"])
    def create_case(
        payload: CaseCreateRequest,
        db: Session = Depends(get_db),
        llm: LLMProvider = Depends(get_llm_client),
        optional_user: User | None = Depends(get_optional_user),
    ) -> SymptomCaseResponse:
        user = optional_user or _get_or_ensure_demo_user(db, role="patient")
        symptom_text = payload.symptom_text.strip()
        if not symptom_text:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Symptom text is required.")

        case = SymptomCase(
            patient_id=user.id,
            input_mode=payload.input_mode,
            symptom_text=symptom_text,
            patient_context=payload.patient_context,
            status="pending_review",
        )
        db.add(case)
        db.flush()

        db.add(
            CaseMessage(
                case_id=case.id,
                sender_role="patient",
                input_mode=payload.input_mode,
                content=symptom_text,
            )
        )
        db.flush()

        _process_interview_turn(
            db,
            llm,
            case,
            force_finalize=payload.force_finalize,
            top_k_override=payload.top_k,
        )

        loaded = _load_case_with_relations(db, case.id)
        assert loaded is not None
        return _serialize_case_for_user(loaded, user)

    @app.post(
        "/api/cases/{case_id}/messages",
        response_model=SymptomCaseResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Cases"],
    )
    def reply_to_case_followup(
        case_id: str,
        payload: CaseMessageCreate,
        db: Session = Depends(get_db),
        llm: LLMProvider = Depends(get_llm_client),
        optional_user: User | None = Depends(get_optional_user),
    ) -> SymptomCaseResponse:
        user = optional_user or _get_or_ensure_demo_user(db, role="patient")
        case = db.get(SymptomCase, case_id)
        if case is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found.")
        if user.role == "patient" and case.patient_id != user.id:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to this case.")
        if case.status == "finalized":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="This case has already been finalized.",
            )

        content = payload.content.strip()
        if not content:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Reply content is required.")

        db.add(
            CaseMessage(
                case_id=case.id,
                sender_role="patient",
                input_mode=payload.input_mode,
                content=content,
            )
        )
        db.flush()

        _process_interview_turn(
            db,
            llm,
            case,
            force_finalize=payload.force_finalize,
        )

        loaded = _load_case_with_relations(db, case.id)
        assert loaded is not None
        return _serialize_case_for_user(loaded, user)

    @app.post(
        "/api/cases/{case_id}/finalize-interview",
        response_model=SymptomCaseResponse,
        tags=["Cases"],
    )
    def finalize_case_interview(
        case_id: str,
        db: Session = Depends(get_db),
        llm: LLMProvider = Depends(get_llm_client),
        optional_user: User | None = Depends(get_optional_user),
    ) -> SymptomCaseResponse:
        user = optional_user or _get_or_ensure_demo_user(db, role="patient")
        case = db.get(SymptomCase, case_id)
        if case is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found.")
        if user.role == "patient" and case.patient_id != user.id:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to this case.")

        _process_interview_turn(db, llm, case, force_finalize=True)

        loaded = _load_case_with_relations(db, case.id)
        assert loaded is not None
        return _serialize_case_for_user(loaded, user)

    @app.get("/api/cases", response_model=list[SymptomCaseResponse], tags=["Cases"])
    def list_cases(
        status_filter: str | None = Query(default=None, alias="status"),
        db: Session = Depends(get_db),
        user: User = Depends(get_current_user),
    ) -> list[SymptomCaseResponse]:
        stmt = (
            select(SymptomCase)
            .options(*_case_load_options())
            .order_by(SymptomCase.created_at.desc())
        )
        if user.role == "patient":
            stmt = stmt.where(SymptomCase.patient_id == user.id)
        if status_filter:
            stmt = stmt.where(SymptomCase.status == status_filter)

        rows = db.scalars(stmt).all()
        return [_serialize_case_for_user(c, user) for c in rows]

    @app.get("/api/cases/{case_id}", response_model=SymptomCaseResponse, tags=["Cases"])
    def get_case(
        case_id: str,
        db: Session = Depends(get_db),
        user: User = Depends(get_current_user),
    ) -> SymptomCaseResponse:
        case = _load_case_with_relations(db, case_id)
        if case is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found.")
        if user.role == "patient" and case.patient_id != user.id:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to this case.")
        return _serialize_case_for_user(case, user)

    @app.post(
        "/api/cases/{case_id}/diagnoses",
        response_model=SymptomCaseResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Clinician Review"],
    )
    def submit_clinician_diagnosis(
        case_id: str,
        payload: ClinicianDiagnosisCreate,
        db: Session = Depends(get_db),
        clinician: User = Depends(require_roles("doctor", "public_health", "admin")),
    ) -> SymptomCaseResponse:
        case = db.scalar(
            select(SymptomCase)
            .where(SymptomCase.id == case_id)
            .options(
                selectinload(SymptomCase.clinician_diagnoses),
                selectinload(SymptomCase.ground_truth),
            )
        )
        if case is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found.")

        already_submitted = any(d.clinician_id == clinician.id for d in case.clinician_diagnoses)
        was_blinded = (
            clinician.role in ("doctor", "public_health")
            and not already_submitted
            and case.ground_truth is None
        )

        icd_code = payload.icd10_code.strip().upper() if payload.icd10_code else None
        if icd_code and db.get(DiseaseCatalog, icd_code) is None:
            icd_code = None

        role_snapshot = clinician.role if clinician.role in ("doctor", "public_health") else "doctor"

        diag = ClinicianDiagnosis(
            case_id=case.id,
            clinician_id=clinician.id,
            clinician_role_snapshot=role_snapshot,
            was_blinded=was_blinded,
            primary_disease=payload.primary_disease.strip(),
            icd10_code=icd_code,
            differential_diagnoses=(
                [item.model_dump() for item in payload.differential_diagnoses]
                if payload.differential_diagnoses
                else None
            ),
            clinical_notes=payload.clinical_notes.strip() if payload.clinical_notes else None,
            confidence_level=payload.confidence_level,
        )
        db.add(diag)

        if case.status in ("gathering_info", "pending_review"):
            case.status = "reviewed"

        db.commit()
        db.expire_all()

        loaded = _load_case_with_relations(db, case.id)
        assert loaded is not None
        return _serialize_case_for_user(loaded, clinician)

    @app.patch(
        "/api/cases/{case_id}/diagnoses/{diagnosis_id}/ai-review",
        response_model=ClinicianDiagnosisResponse,
        tags=["Clinician Review"],
    )
    def rate_ai_prediction(
        case_id: str,
        diagnosis_id: str,
        payload: AIReviewUpdate,
        db: Session = Depends(get_db),
        clinician: User = Depends(require_roles("doctor", "public_health", "admin")),
    ) -> ClinicianDiagnosisResponse:
        diag = db.scalar(
            select(ClinicianDiagnosis)
            .where(ClinicianDiagnosis.id == diagnosis_id, ClinicianDiagnosis.case_id == case_id)
            .options(selectinload(ClinicianDiagnosis.clinician))
        )
        if diag is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Diagnosis not found.")
        if clinician.role != "admin" and diag.clinician_id != clinician.id:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cannot edit another clinician's review.")

        diag.ai_review_rating = payload.ai_review_rating
        diag.ai_review_comment = payload.ai_review_comment.strip() if payload.ai_review_comment else None
        db.commit()
        db.refresh(diag)
        return _serialize_clinician_diagnosis(diag)

    @app.put("/api/cases/{case_id}/ground-truth", response_model=GroundTruthResponse, tags=["Evaluation"])
    def upsert_ground_truth(
        case_id: str,
        payload: GroundTruthUpsert,
        db: Session = Depends(get_db),
        admin: User = Depends(require_roles("admin")),
    ) -> GroundTruthResponse:
        case = db.get(SymptomCase, case_id)
        if case is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found.")

        icd_code = payload.final_icd10.strip().upper() if payload.final_icd10 else None
        if icd_code and db.get(DiseaseCatalog, icd_code) is None:
            icd_code = None

        existing = db.scalar(select(CaseGroundTruth).where(CaseGroundTruth.case_id == case_id))
        if existing is None:
            gt = CaseGroundTruth(
                case_id=case_id,
                final_disease=payload.final_disease.strip(),
                final_icd10=icd_code,
                source=payload.source,
                adjudicated_by=admin.id,
                notes=payload.notes.strip() if payload.notes else None,
            )
            db.add(gt)
        else:
            existing.final_disease = payload.final_disease.strip()
            existing.final_icd10 = icd_code
            existing.source = payload.source
            existing.adjudicated_by = admin.id
            existing.notes = payload.notes.strip() if payload.notes else None
            gt = existing

        case.status = "finalized"
        db.commit()
        loaded = db.scalar(
            select(CaseGroundTruth)
            .where(CaseGroundTruth.id == gt.id)
            .options(selectinload(CaseGroundTruth.adjudicator))
        )
        assert loaded is not None
        serialized = _serialize_ground_truth(loaded)
        assert serialized is not None
        return serialized

    @app.post("/api/cases/{case_id}/rerun-ai", response_model=AIPredictionResponse, tags=["Admin RAG"])
    def rerun_ai_on_case(
        case_id: str,
        db: Session = Depends(get_db),
        llm: LLMProvider = Depends(get_llm_client),
        _admin: User = Depends(require_roles("admin")),
    ) -> AIPredictionResponse:
        case = db.get(SymptomCase, case_id)
        if case is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found.")

        pred, _ = _process_interview_turn(
            db,
            llm,
            case,
            force_finalize=True,
            record_assistant_message=False,
        )
        assert pred is not None
        loaded = db.scalar(
            select(AIPrediction)
            .where(AIPrediction.id == pred.id)
            .options(
                selectinload(AIPrediction.rag_config),
                selectinload(AIPrediction.citations),
            )
        )
        assert loaded is not None
        return _serialize_prediction(loaded)

    # --- Evaluation Summary ---
    @app.get("/api/evaluation/summary", response_model=EvaluationSummaryResponse, tags=["Evaluation"])
    def get_evaluation_summary(
        db: Session = Depends(get_db),
        _user: User = Depends(require_roles("admin", "doctor", "public_health")),
    ) -> EvaluationSummaryResponse:
        return build_evaluation_summary(db)

    # --- Backward-Compatible Chat Endpoint ---
    @app.post("/api/chat", response_model=ChatResponse, tags=["Chat"])
    def chat(
        payload: ChatRequest,
        db: Session = Depends(get_db),
        llm: LLMProvider = Depends(get_llm_client),
        user: User | None = Depends(get_optional_user),
    ) -> ChatResponse:
        question = payload.question.strip()
        if not question:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Question must not be empty.",
            )

        if payload.save_case:
            case = SymptomCase(
                patient_id=user.id if user else None,
                input_mode=payload.input_mode,
                symptom_text=question,
                patient_context=payload.patient_context,
                status="pending_review",
            )
            db.add(case)
            db.flush()
            db.add(
                CaseMessage(
                    case_id=case.id,
                    sender_role="patient",
                    input_mode=payload.input_mode,
                    content=question,
                )
            )
            db.flush()

            pred, assistant_msg = _process_interview_turn(
                db,
                llm,
                case,
                force_finalize=False,
                top_k_override=payload.top_k,
            )
            if pred is None and assistant_msg is not None:
                return ChatResponse(
                    answer=assistant_msg.content,
                    citations=[],
                    case_id=case.id,
                    needs_followup=True,
                    followup_questions=list(assistant_msg.followup_questions or []),
                )
            assert pred is not None
            loaded = db.scalar(
                select(AIPrediction)
                .where(AIPrediction.id == pred.id)
                .options(selectinload(AIPrediction.citations))
            )
            assert loaded is not None
            return ChatResponse(
                answer=loaded.raw_answer_markdown,
                citations=[
                    Citation(
                        document_id=c.document_id,
                        filename=c.filename_snapshot,
                        chunk_index=c.chunk_index,
                        snippet=c.snippet_snapshot,
                        score=c.similarity_score,
                    )
                    for c in loaded.citations
                ],
                case_id=case.id,
                needs_followup=False,
                predicted_disease=loaded.predicted_disease,
                predicted_icd10=loaded.predicted_icd10,
                red_flags_detected=loaded.red_flags_detected,
            )

        contexts = []
        active_chunks = int(
            db.scalar(
                select(func.count(DocumentChunk.id))
                .join(Document, DocumentChunk.document_id == Document.id)
                .where(Document.is_active.is_(True))
            )
            or 0
        )
        if active_chunks > 0:
            query_embedding = llm.embed_texts([question])[0]
            contexts = retrieve_similar_chunks(db, query_embedding, top_k=payload.top_k)
        raw_answer = llm.generate_answer(question, contexts)
        parsed = parse_structured_assessment(raw_answer, question)
        return ChatResponse(
            answer=parsed.display_markdown,
            citations=[
                Citation(
                    document_id=ctx.document_id,
                    filename=ctx.filename,
                    chunk_index=ctx.chunk_index,
                    snippet=ctx.content,
                    score=ctx.score,
                )
                for ctx in contexts
            ],
            needs_followup=parsed.needs_followup,
            followup_questions=parsed.followup_questions,
            predicted_disease=parsed.predicted_disease,
            predicted_icd10=parsed.predicted_icd10,
            red_flags_detected=parsed.red_flags_detected,
        )

    return app


app = create_app()
