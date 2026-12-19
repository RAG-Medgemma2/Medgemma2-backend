from collections import defaultdict
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.models import (
    AIPrediction,
    CaseGroundTruth,
    ClinicianDiagnosis,
    DiseaseCatalog,
    Document,
    RagConfig,
    SymptomCase,
)
from app.schemas import (
    CaseComparisonRow,
    DiseaseAccuracyMetric,
    EvaluationSummaryResponse,
    GroupAccuracyMetric,
    RagVersionMetric,
)


def diagnosis_matches(
    pred_icd10: str | None,
    pred_name: str | None,
    truth_icd10: str | None,
    truth_name: str | None,
) -> bool:
    """Match diagnosis against ground truth using 3-char ICD-10 family prefix or normalized name."""
    if pred_icd10 and truth_icd10:
        p = pred_icd10.strip().upper()
        t = truth_icd10.strip().upper()
        if p == t or p[:3] == t[:3]:
            return True
    if pred_name and truth_name:
        pn = pred_name.strip().lower()
        tn = truth_name.strip().lower()
        if pn == tn or pn in tn or tn in pn:
            return True
    return False


def prediction_top3_matches(pred: AIPrediction, truth: CaseGroundTruth) -> bool:
    if diagnosis_matches(pred.predicted_icd10, pred.predicted_disease, truth.final_icd10, truth.final_disease):
        return True
    for item in (pred.differential_diagnoses or [])[:3]:
        if isinstance(item, dict) and diagnosis_matches(
            item.get("icd10_code"),
            item.get("disease"),
            truth.final_icd10,
            truth.final_disease,
        ):
            return True
    return False


def _pct(correct: int, total: int) -> float:
    if total == 0:
        return 0.0
    return round((correct / total) * 100.0, 1)


def build_evaluation_summary(db: Session) -> EvaluationSummaryResponse:
    """Compute MedGemma 2 vs Doctor vs Public Health Officer benchmark metrics from persisted cases."""
    cases = list(
        db.scalars(
            select(SymptomCase)
            .options(
                selectinload(SymptomCase.patient),
                selectinload(SymptomCase.ai_predictions).selectinload(AIPrediction.rag_config),
                selectinload(SymptomCase.clinician_diagnoses).selectinload(ClinicianDiagnosis.clinician),
                selectinload(SymptomCase.ground_truth),
            )
            .order_by(SymptomCase.created_at.desc())
        ).all()
    )

    rag_configs = list(db.scalars(select(RagConfig).order_by(RagConfig.created_at.asc())).all())
    active_rag = next((rc for rc in rag_configs if rc.is_active), None)
    active_docs_count = int(
        db.scalar(select(func.count(Document.id)).where(Document.is_active.is_(True))) or 0
    )

    disease_map = {
        d.icd10_code: d.name_th for d in db.scalars(select(DiseaseCatalog)).all()
    }

    pending_count = sum(1 for c in cases if c.status == "pending_review")
    reviewed_count = sum(1 for c in cases if c.status == "reviewed")
    finalized_count = sum(1 for c in cases if c.ground_truth is not None)

    ai_eval_total = 0
    ai_top1_correct = 0
    ai_top3_correct = 0

    doc_eval_total = 0
    doc_top1_correct = 0

    ph_eval_total = 0
    ph_top1_correct = 0

    agreement_compared = 0
    agreement_matches = 0
    red_flag_count = 0

    rating_breakdown: dict[str, int] = {
        "accurate": 0,
        "partially_accurate": 0,
        "inaccurate": 0,
        "unsafe": 0,
    }

    # Per RAG config stats
    rag_stats: dict[str, dict] = {}
    for rc in rag_configs:
        rag_stats[rc.id] = {
            "rag_config_id": rc.id,
            "version_name": rc.version_name,
            "is_active": rc.is_active,
            "evaluated": 0,
            "top1": 0,
            "top3": 0,
        }

    # Per disease stats
    disease_stats: dict[str, dict] = defaultdict(
        lambda: {
            "disease_name": "",
            "total": 0,
            "ai_correct": 0,
            "doctor_correct": 0,
            "public_health_correct": 0,
        }
    )

    comparison_rows: list[CaseComparisonRow] = []

    for case in cases:
        latest_ai = case.ai_predictions[0] if case.ai_predictions else None
        if latest_ai and latest_ai.red_flags_detected:
            red_flag_count += 1

        # Prefer active RAG config prediction for headline comparison if available, else latest
        headline_ai = latest_ai
        if active_rag is not None:
            for pred in case.ai_predictions:
                if pred.rag_config_id == active_rag.id:
                    headline_ai = pred
                    break

        doc_diag = next(
            (d for d in case.clinician_diagnoses if d.clinician_role_snapshot == "doctor"),
            None,
        )
        ph_diag = next(
            (d for d in case.clinician_diagnoses if d.clinician_role_snapshot == "public_health"),
            None,
        )

        for diag in case.clinician_diagnoses:
            if diag.ai_review_rating in rating_breakdown:
                rating_breakdown[diag.ai_review_rating] += 1

        if headline_ai and doc_diag:
            agreement_compared += 1
            if diagnosis_matches(
                headline_ai.predicted_icd10,
                headline_ai.predicted_disease,
                doc_diag.icd10_code,
                doc_diag.primary_disease,
            ):
                agreement_matches += 1

        truth = case.ground_truth
        ai_top1_match: bool | None = None
        ai_top3_match: bool | None = None
        doc_match: bool | None = None
        ph_match: bool | None = None

        if truth is not None:
            code_key = truth.final_icd10 or "UNKNOWN"
            d_entry = disease_stats[code_key]
            d_entry["disease_name"] = disease_map.get(code_key, truth.final_disease)
            d_entry["total"] += 1

            # Evaluate each prediction per RAG version
            seen_rag_for_case: set[str] = set()
            for pred in case.ai_predictions:
                if pred.rag_config_id and pred.rag_config_id in rag_stats and pred.rag_config_id not in seen_rag_for_case:
                    seen_rag_for_case.add(pred.rag_config_id)
                    rs = rag_stats[pred.rag_config_id]
                    rs["evaluated"] += 1
                    if diagnosis_matches(
                        pred.predicted_icd10, pred.predicted_disease, truth.final_icd10, truth.final_disease
                    ):
                        rs["top1"] += 1
                    if prediction_top3_matches(pred, truth):
                        rs["top3"] += 1

            if headline_ai is not None:
                ai_eval_total += 1
                ai_top1_match = diagnosis_matches(
                    headline_ai.predicted_icd10,
                    headline_ai.predicted_disease,
                    truth.final_icd10,
                    truth.final_disease,
                )
                ai_top3_match = prediction_top3_matches(headline_ai, truth)
                if ai_top1_match:
                    ai_top1_correct += 1
                    d_entry["ai_correct"] += 1
                if ai_top3_match:
                    ai_top3_correct += 1

            if doc_diag is not None:
                doc_eval_total += 1
                doc_match = diagnosis_matches(
                    doc_diag.icd10_code,
                    doc_diag.primary_disease,
                    truth.final_icd10,
                    truth.final_disease,
                )
                if doc_match:
                    doc_top1_correct += 1
                    d_entry["doctor_correct"] += 1

            if ph_diag is not None:
                ph_eval_total += 1
                ph_match = diagnosis_matches(
                    ph_diag.icd10_code,
                    ph_diag.primary_disease,
                    truth.final_icd10,
                    truth.final_disease,
                )
                if ph_match:
                    ph_top1_correct += 1
                    d_entry["public_health_correct"] += 1

        comparison_rows.append(
            CaseComparisonRow(
                case_id=case.id,
                symptom_excerpt=case.symptom_text[:120] + ("..." if len(case.symptom_text) > 120 else ""),
                patient_name=case.patient.full_name if case.patient else None,
                status=case.status,
                final_disease=truth.final_disease if truth else None,
                final_icd10=truth.final_icd10 if truth else None,
                ground_truth_source=truth.source if truth else None,
                ai_disease=headline_ai.predicted_disease if headline_ai else None,
                ai_icd10=headline_ai.predicted_icd10 if headline_ai else None,
                ai_rag_version=(
                    headline_ai.rag_config.version_name
                    if headline_ai and headline_ai.rag_config
                    else None
                ),
                ai_top1_match=ai_top1_match,
                ai_top3_match=ai_top3_match,
                ai_red_flag=bool(headline_ai.red_flags_detected) if headline_ai else False,
                doctor_disease=doc_diag.primary_disease if doc_diag else None,
                doctor_icd10=doc_diag.icd10_code if doc_diag else None,
                doctor_match=doc_match,
                public_health_disease=ph_diag.primary_disease if ph_diag else None,
                public_health_icd10=ph_diag.icd10_code if ph_diag else None,
                public_health_match=ph_match,
                created_at=case.created_at,
            )
        )

    group_metrics = [
        GroupAccuracyMetric(
            group_key="medgemma",
            label=f"MedGemma 2 ({active_rag.version_name})" if active_rag else "MedGemma 2",
            evaluated_cases=ai_eval_total,
            correct_top1=ai_top1_correct,
            top1_accuracy=_pct(ai_top1_correct, ai_eval_total),
            correct_top3=ai_top3_correct,
            top3_accuracy=_pct(ai_top3_correct, ai_eval_total),
        ),
        GroupAccuracyMetric(
            group_key="doctor",
            label="แพทย์ (Doctor)",
            evaluated_cases=doc_eval_total,
            correct_top1=doc_top1_correct,
            top1_accuracy=_pct(doc_top1_correct, doc_eval_total),
        ),
        GroupAccuracyMetric(
            group_key="public_health",
            label="สาธารณสุข (Public Health)",
            evaluated_cases=ph_eval_total,
            correct_top1=ph_top1_correct,
            top1_accuracy=_pct(ph_top1_correct, ph_eval_total),
        ),
    ]

    rag_version_metrics = [
        RagVersionMetric(
            rag_config_id=entry["rag_config_id"],
            version_name=entry["version_name"],
            is_active=entry["is_active"],
            evaluated_cases=entry["evaluated"],
            correct_top1=entry["top1"],
            top1_accuracy=_pct(entry["top1"], entry["evaluated"]),
            correct_top3=entry["top3"],
            top3_accuracy=_pct(entry["top3"], entry["evaluated"]),
        )
        for entry in rag_stats.values()
    ]

    disease_metrics = [
        DiseaseAccuracyMetric(
            icd10_code=code,
            disease_name=stats["disease_name"],
            total_cases=stats["total"],
            ai_correct=stats["ai_correct"],
            doctor_correct=stats["doctor_correct"],
            public_health_correct=stats["public_health_correct"],
        )
        for code, stats in sorted(disease_stats.items(), key=lambda kv: (-kv[1]["total"], kv[0]))
    ]

    agreement_rate = (
        _pct(agreement_matches, agreement_compared) if agreement_compared > 0 else None
    )

    return EvaluationSummaryResponse(
        total_cases=len(cases),
        pending_review_cases=pending_count,
        reviewed_cases=reviewed_count,
        finalized_cases=finalized_count,
        active_rag_version=active_rag.version_name if active_rag else None,
        active_documents_count=active_docs_count,
        group_metrics=group_metrics,
        rag_version_metrics=rag_version_metrics,
        ai_vs_doctor_agreement_rate=agreement_rate,
        ai_vs_doctor_compared=agreement_compared,
        red_flag_cases_detected=red_flag_count,
        ai_rating_breakdown=rating_breakdown,
        disease_metrics=disease_metrics,
        case_comparisons=comparison_rows,
    )
