from types import SimpleNamespace

from crewai import Crew, Process

from insurance_claims import pipeline
from insurance_claims.schemas import ClaimRecommendation


def test_crew_uses_three_sequential_agents_and_pydantic_output(monkeypatch) -> None:
    recommendation = ClaimRecommendation(
        claim_id="P-001",
        insured_id="ASG-0001",
        policy_id="POL-A-00001",
        claim_type="auto",
        severity="leve",
        coverage_status="pendiente_verificacion",
        proposed_resolution="Solicitar revisión.",
        rationale=["Se revisará la evidencia."],
        citations=[
            {
                "document": "condiciones_auto.pdf",
                "page": 1,
                "clause": "A-2.1",
                "excerpt": "Texto recuperado.",
            }
        ],
    )

    def fake_kickoff(crew):
        assert len(crew.agents) == 3
        assert len(crew.tasks) == 3
        assert crew.process == Process.sequential
        assert crew.tasks[-1].output_pydantic is ClaimRecommendation
        return SimpleNamespace(pydantic=recommendation)

    monkeypatch.setattr(pipeline, "_get_llm", lambda: "ollama/test-model")
    monkeypatch.setattr(Crew, "kickoff", fake_kickoff)

    result = pipeline._run_crew(
        "Parte de prueba.",
        {
            "claim_id": "P-001",
            "policy": {"producto": "auto_todo_riesgo", "estado": "activa"},
            "history": {"siniestros": []},
            "tariff_check": None,
            "missing_required_fields": [],
            "similar_claims": [],
            "clauses": [
                {
                    "document": "condiciones_auto.pdf",
                    "page": 1,
                    "clause": "A-2.1",
                    "excerpt": "Texto recuperado.",
                }
            ],
        },
    )

    assert result is recommendation
