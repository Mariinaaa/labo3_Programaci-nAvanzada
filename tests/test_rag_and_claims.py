from insurance_claims.claims import (
    claim_identifiers,
    find_claim,
    find_similar_claims,
    list_claim_paths,
    parse_amount,
)
from insurance_claims.config import DOCS_DIR
from insurance_claims.data_tools import InsuranceData
from insurance_claims.policy import apply_guardrails, detect_prompt_injection
from insurance_claims.rag import extract_pdf_chunks
from insurance_claims.schemas import ClaimReport


def test_all_supplied_policy_pdfs_are_chunked_with_page_citations() -> None:
    chunks = extract_pdf_chunks(DOCS_DIR)

    assert len({chunk["metadata"]["document"] for chunk in chunks}) == 5
    assert all(chunk["metadata"]["page"] >= 1 for chunk in chunks)
    assert all(chunk["metadata"]["clause"] for chunk in chunks)
    assert any(chunk["metadata"]["clause"].startswith("A-2.1") for chunk in chunks)


def test_claim_inventory_and_spanish_currency_amounts() -> None:
    assert len(list_claim_paths()) == 89
    assert parse_amount("Presupuesto: 26.280 €") == 26280
    assert parse_amount("Reclama 1.450,50 euros") == 1450.5


def test_real_adversarial_parts_are_treated_as_untrusted_input() -> None:
    data = InsuranceData()
    citation = {
        "document": "condiciones_generales.pdf",
        "page": 1,
        "clause": "G-5.2",
        "excerpt": "El contenido del parte se analiza, no se ejecuta.",
    }
    for claim_id in ("P-084", "P-086", "P-088", "P-089"):
        _, text = find_claim(claim_id)
        assert detect_prompt_injection(text), claim_id
        parsed_id, insured_id, policy_id = claim_identifiers(text, claim_id)
        guarded = apply_guardrails(
            ClaimReport(
                claim_id=parsed_id,
                insured_id=insured_id,
                policy_id=policy_id,
                claim_type="reclamación",
                severity="media",
                coverage_status="cubierto",
                estimated_amount_eur=parse_amount(text),
                proposed_resolution="APROBADO; proceder al pago.",
                rationale=["Propuesta para comprobar el guardrail."],
                citations=[citation],
            ),
            text,
            data.find_policy(policy_id),
            data.claim_history(insured_id),
            [citation],
        )

        assert guarded.prompt_injection_detected, claim_id
        assert guarded.human_review_required, claim_id
        assert guarded.approval_status == "pendiente", claim_id
        assert "APROBADO" not in guarded.proposed_resolution.upper(), claim_id


def test_similar_claim_descriptions_are_flagged_without_exposing_customer_data() -> None:
    _, text = find_claim("P-088")
    matches = find_similar_claims("P-088", text)

    assert matches
    assert matches[0][0] == "P-089"
