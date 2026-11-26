from __future__ import annotations

import csv
import io
import re
import unicodedata
from pathlib import Path
from typing import Any

from insurance_claims.config import DATA_DIR


def read_text(path: Path) -> str:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")

    if re.search(r"(?:Ã.|Â.|â€)", text):
        try:
            repaired = text.encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return text
        if repaired.count("\ufffd") <= text.count("\ufffd"):
            return repaired
    return text


def _read_csv(filename: str) -> list[dict[str, str]]:
    path = DATA_DIR / filename
    return list(csv.DictReader(io.StringIO(read_text(path))))


def _normalized(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


class InsuranceData:
    def __init__(self) -> None:
        self._insured = _read_csv("asegurados.csv")
        self._history = _read_csv("siniestros_historicos.csv")
        self._tariff = _read_csv("tarifario.csv")

    def find_policy(self, policy_id: str) -> dict[str, Any]:
        for insured in self._insured:
            if insured["id_poliza"].casefold() == policy_id.strip().casefold():
                return {
                    "id_asegurado": insured["id_asegurado"],
                    "id_poliza": insured["id_poliza"],
                    "producto": insured["producto"],
                    "estado": insured["estado"],
                    "fecha_alta": insured["fecha_alta"],
                }
        return {"error": f"No existe la póliza {policy_id!r}."}

    def claim_history(self, insured_id: str) -> dict[str, Any]:
        matches = [
            {
                "id_siniestro": item["id_siniestro"],
                "tipo": item["tipo"],
                "fecha": item["fecha"],
                "importe_reclamado_eur": float(item["importe_reclamado"]),
                "importe_pagado_eur": float(item["importe_pagado"]),
                "estado": item["estado"],
                "marca_fraude": item["marca_fraude"],
            }
            for item in self._history
            if item["id_asegurado"].casefold() == insured_id.strip().casefold()
        ]
        return {"id_asegurado": insured_id, "total": len(matches), "siniestros": matches}

    def check_tariff(self, category: str, concept: str, amount_eur: float) -> dict[str, Any]:
        if amount_eur < 0:
            raise ValueError("El importe reclamado no puede ser negativo.")
        target_category = _normalized(category)
        target_concept = _normalized(concept)
        for row in self._tariff:
            if (
                _normalized(row["categoria"]) == target_category
                and _normalized(row["concepto"]) == target_concept
            ):
                minimum = float(row["importe_min_eur"])
                maximum = float(row["importe_max_eur"])
                return {
                    "categoria": row["categoria"],
                    "concepto": row["concepto"],
                    "importe_reclamado_eur": amount_eur,
                    "importe_min_eur": minimum,
                    "importe_max_eur": maximum,
                    "dentro_de_rango": minimum <= amount_eur <= maximum,
                    "supera_150_por_ciento_maximo": amount_eur > 1.5 * maximum,
                }
        return {
            "error": f"No hay una tarifa para {category!r}/{concept!r}.",
            "importe_reclamado_eur": amount_eur,
            "dentro_de_rango": None,
        }

    def tariff_rows(self) -> list[dict[str, str]]:
        return self._tariff.copy()
