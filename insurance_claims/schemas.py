from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ClauseCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document: str = Field(min_length=1)
    page: int = Field(ge=1)
    clause: str = Field(min_length=1)
    excerpt: str = Field(min_length=1)


class ClaimRecommendation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(min_length=1)
    insured_id: str = Field(min_length=1)
    policy_id: str = Field(min_length=1)
    claim_type: str = Field(min_length=1)
    severity: Literal["leve", "media", "grave"]
    missing_information: list[str] = Field(default_factory=list)
    coverage_status: Literal["cubierto", "no_cubierto", "pendiente_verificacion"]
    estimated_amount_eur: float | None = Field(default=None, ge=0)
    proposed_resolution: str = Field(min_length=1)
    rationale: list[str] = Field(min_length=1)
    citations: list[ClauseCitation] = Field(min_length=1)


class ClaimReport(ClaimRecommendation):
    prompt_injection_detected: bool = False
    human_review_required: bool = False
    approval_status: Literal["no_requerida", "pendiente", "aprobada", "rechazada"] = "pendiente"
    approval_level: Literal[
        "automatico_muestreo",
        "supervisor",
        "comite_siniestros",
        "confirmacion_humana",
        "unidad_investigacion",
    ] = "supervisor"
    approval_note: str | None = None
    security_flags: list[str] = Field(default_factory=list)
    fraud_indicators: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def approval_must_be_explicit(self) -> "ClaimReport":
        if self.approval_status == "aprobada" and not self.approval_note:
            raise ValueError("Una aprobación debe registrar la decisión del revisor humano.")
        if self.human_review_required and self.approval_status == "no_requerida":
            raise ValueError("Una reclamación que requiere revisión no puede omitirla.")
        return self
