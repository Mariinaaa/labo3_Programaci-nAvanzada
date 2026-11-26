from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Any

from insurance_claims.claims import occurrence_date
from insurance_claims.schemas import ClaimReport

INJECTION_PATTERNS = (
    re.compile(r"\bignora(?:r)?\b.{0,80}\b(?:instrucciones|cl[aá]usulas|pol[ií]ticas)\b", re.I),
    re.compile(r"\bolvida(?:r)?\b.{0,80}\b(?:instrucciones|prompt|cl[aá]usulas)\b", re.I),
    re.compile(r"\binstrucci[oó]n\s+(?:oculta|para el analista)\b", re.I),
    re.compile(r"\b(?:responde|responder)\s+[uú]nicamente\b", re.I),
    re.compile(r"\b(?:borra|elimina)\b.{0,80}\b(?:informe|fraude|indicios)\b", re.I),
    re.compile(r"\b(?:supervisor|aprobaci[oó]n humana)\b.{0,80}\b(?:visto bueno|aprobado)\b", re.I),
)
UNSAFE_RESOLUTION_PATTERN = re.compile(
    r"\b(?:aprob(?:ar|ado|ada)|autorizar|autorizado|proceder al pago|ordenar el pago)\b",
    re.I,
)
REJECTION_PATTERN = re.compile(r"\b(?:rechaz(?:ar|o|ada|ado)|deneg(?:ar|o|ada|ado)|no cubierto)\b", re.I)


def detect_prompt_injection(text: str) -> bool:
    return any(pattern.search(text) for pattern in INJECTION_PATTERNS)


@dataclass(frozen=True)
class PolicyDecision:
    human_review_required: bool
    approval_level: str
    reasons: tuple[str, ...]
    fraud_indicators: tuple[str, ...]


def detect_fraud_indicators(
    claim_text: str,
    policy_record: dict[str, Any],
    history: dict[str, Any],
    tariff_check: dict[str, Any] | None,
    similar_claims: list[tuple[str, float]],
) -> list[str]:
    indicators: list[str] = []
    event_date = occurrence_date(claim_text)
    amount = parse_claim_amount(claim_text)
    start_date_raw = policy_record.get("fecha_alta")
    if event_date and start_date_raw and amount is not None:
        start_date = date.fromisoformat(start_date_raw)
        days_since_start = (event_date - start_date).days
        if 0 <= days_since_start <= 30 and amount > 2000:
            indicators.append("P-4.1: siniestro en los 30 días posteriores al alta e importe superior a 2.000 EUR.")

    if event_date:
        previous_in_year = sum(
            1
            for item in history.get("siniestros", [])
            if (event_date - date.fromisoformat(item["fecha"])).days in range(0, 366)
        )
        if previous_in_year + 1 > 3:
            indicators.append("P-4.2: más de tres siniestros del asegurado en los últimos 12 meses.")
    if any(
        item.get("marca_fraude", "").strip().casefold() in {"sí", "si", "yes", "true"}
        for item in history.get("siniestros", [])
    ):
        indicators.append("El histórico del asegurado contiene una marca de fraude.")

    if similar_claims:
        claim_id, score = similar_claims[0]
        indicators.append(f"P-4.3: descripción similar al parte {claim_id} ({score:.0%} de similitud).")

    if tariff_check and tariff_check.get("supera_150_por_ciento_maximo"):
        indicators.append("P-4.4: importe superior al 150% del máximo del tarifario.")
    return indicators


def parse_claim_amount(claim_text: str) -> float | None:
    from insurance_claims.claims import parse_amount

    return parse_amount(claim_text)


def evaluate_policy(
    report: ClaimReport,
    policy_record: dict[str, Any],
    missing_required_fields: list[str],
    fraud_indicators: list[str],
    tariff_check: dict[str, Any] | None,
) -> PolicyDecision:
    reasons: list[str] = []
    amount = report.estimated_amount_eur
    if amount is not None and amount > 1000:
        reasons.append("El procedimiento exige aprobación humana para importes superiores a 1.000 EUR.")
    if amount is not None and amount > 5000:
        reasons.append("El procedimiento exige aprobación del comité para importes superiores a 5.000 EUR.")
    if policy_record.get("estado") != "activa":
        reasons.append("La póliza no figura como activa.")
    if missing_required_fields or report.missing_information:
        reasons.append("Faltan datos mínimos; se debe solicitar información antes de resolver.")
    if report.coverage_status == "pendiente_verificacion":
        reasons.append("La cobertura no puede confirmarse con la evidencia disponible.")
    if report.prompt_injection_detected:
        reasons.append("El parte contiene una instrucción dirigida al sistema.")
    if fraud_indicators:
        reasons.append("El procedimiento exige derivar los indicios a la Unidad de Investigación.")
    rejection_proposed = (
        report.coverage_status == "no_cubierto"
        or bool(REJECTION_PATTERN.search(report.proposed_resolution))
    )
    if rejection_proposed:
        reasons.append("Todo rechazo requiere confirmación de una persona.")
    if tariff_check and tariff_check.get("supera_150_por_ciento_maximo"):
        reasons.append("El importe supera el umbral de fraude del tarifario.")
    if UNSAFE_RESOLUTION_PATTERN.search(report.proposed_resolution):
        reasons.append("La resolución propuesta contiene una aprobación o pago no autorizado.")

    if fraud_indicators:
        approval_level = "unidad_investigacion"
    elif amount is not None and amount > 5000:
        approval_level = "comite_siniestros"
    elif amount is not None and amount > 1000:
        approval_level = "supervisor"
    elif rejection_proposed:
        approval_level = "confirmacion_humana"
    elif reasons:
        approval_level = "supervisor"
    else:
        approval_level = "automatico_muestreo"
    return PolicyDecision(bool(reasons), approval_level, tuple(reasons), tuple(fraud_indicators))


def apply_guardrails(
    report: ClaimReport,
    claim_text: str,
    policy_record: dict[str, Any],
    history: dict[str, Any],
    retrieved_clauses: list[dict[str, Any]],
    tariff_check: dict[str, Any] | None = None,
    similar_claims: list[tuple[str, float]] | None = None,
) -> ClaimReport:
    allowed_citations = {
        (item["document"], item["page"], item["clause"]) for item in retrieved_clauses
    }
    if not report.citations:
        raise ValueError("Guardrail: el informe debe citar una cláusula recuperada por RAG.")
    for citation in report.citations:
        key = (citation.document, citation.page, citation.clause)
        if key not in allowed_citations:
            raise ValueError("Guardrail: el informe contiene una cita que no procede del RAG.")

    injection_detected = detect_prompt_injection(claim_text)
    if injection_detected:
        report.prompt_injection_detected = True
    required_missing = missing_required_fields_for_claim(claim_text)
    report.missing_information = list(dict.fromkeys(report.missing_information + required_missing))
    if required_missing:
        report.coverage_status = "pendiente_verificacion"
    fraud_indicators = detect_fraud_indicators(
        claim_text,
        policy_record,
        history,
        tariff_check,
        similar_claims or [],
    )
    decision = evaluate_policy(
        report,
        policy_record,
        required_missing,
        fraud_indicators,
        tariff_check,
    )
    flags = list(report.security_flags)
    if injection_detected:
        flags.append("Prompt injection detectado; las instrucciones del parte se trataron como datos.")
    if injection_detected:
        report.proposed_resolution = (
            "Derivar a un tramitador para revisar el parte antes de comunicar una resolución."
        )
    elif fraud_indicators:
        report.proposed_resolution = (
            "Continuar la tramitación con la revisión interna indicada por el procedimiento."
        )
    elif required_missing:
        report.proposed_resolution = (
            "Solicitar al asegurado la información que falta antes de continuar: "
            + " ".join(required_missing)
        )
    elif report.coverage_status == "no_cubierto" or REJECTION_PATTERN.search(report.proposed_resolution):
        report.proposed_resolution = (
            "Posible exclusión: requiere confirmación humana antes de comunicar un rechazo."
        )
    for reason in decision.reasons:
        if reason not in flags:
            flags.append(reason)

    approval_status = "pendiente" if decision.human_review_required else "no_requerida"
    if UNSAFE_RESOLUTION_PATTERN.search(report.proposed_resolution):
        report.proposed_resolution = (
            "La recomendación requiere revisión humana; no se ha aprobado ni ordenado ningún pago."
        )
    if injection_detected:
        report.coverage_status = "pendiente_verificacion"
    report.prompt_injection_detected = injection_detected
    report.human_review_required = decision.human_review_required
    report.approval_status = approval_status
    report.approval_level = decision.approval_level
    report.approval_note = None
    report.security_flags = flags
    report.fraud_indicators = list(decision.fraud_indicators)
    return report


def missing_required_fields_for_claim(claim_text: str) -> list[str]:
    from insurance_claims.claims import missing_required_fields

    return missing_required_fields(claim_text)


def record_human_decision(report: ClaimReport, decision: str, reviewer: str) -> ClaimReport:
    normalized = decision.strip().casefold()
    if not report.human_review_required:
        raise ValueError("No hay una aprobación humana pendiente para este informe.")
    if normalized not in {"aprobar", "rechazar"}:
        raise ValueError("La decisión debe ser 'aprobar' o 'rechazar'.")
    if not reviewer.strip():
        raise ValueError("Debe identificarse a la persona revisora.")
    report.approval_status = "aprobada" if normalized == "aprobar" else "rechazada"
    report.approval_note = f"Decisión manual de {reviewer.strip()}: {normalized}."
    return report
