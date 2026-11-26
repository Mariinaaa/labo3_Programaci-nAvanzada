from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from datetime import date
from pathlib import Path

from insurance_claims.config import CLAIMS_DIR
from insurance_claims.data_tools import read_text

AMOUNT_RE = re.compile(r"(\d[\d.]*(?:,\d{1,2})?)\s*(?:€|euros?)", re.I)
INSURED_RE = re.compile(r"\((ASG-\d+)\)")
POLICY_RE = re.compile(r"P[oó]liza:\s*(POL-[A-Z]-\d+)", re.I)
CLAIM_ID_RE = re.compile(r"N[º°]\s*de parte:\s*(P-\d+)", re.I)
DESCRIPTION_RE = re.compile(r"Descripci[oó]n del cliente:\s*(.*)", re.I | re.S)
EVENT_DATE_RE = re.compile(
    r"\b(\d{1,2})\s+de\s+([a-záéíóú]+)\s+de\s+(20\d{2})\b|\b(20\d{2})-(\d{2})-(\d{2})\b",
    re.I,
)
SPANISH_MONTHS = {
    "enero": 1,
    "febrero": 2,
    "marzo": 3,
    "abril": 4,
    "mayo": 5,
    "junio": 6,
    "julio": 7,
    "agosto": 8,
    "septiembre": 9,
    "octubre": 10,
    "noviembre": 11,
    "diciembre": 12,
}


def parse_amount(text: str) -> float | None:
    values = parse_amounts(text)
    return values[-1] if values else None


def parse_amounts(text: str) -> list[float]:
    return [
        float(raw.replace(".", "").replace(",", "."))
        for raw in AMOUNT_RE.findall(text)
    ]


def read_claim(path: Path) -> str:
    if path.suffix.casefold() == ".txt":
        return read_text(path)
    if path.suffix.casefold() == ".pdf":
        pages = extract_pdf_pages(path)
        text = "\n".join(pages).strip()
        if not text:
            raise ValueError(f"No se pudo extraer texto del parte PDF {path.name}.")
        return text
    raise ValueError(f"Formato de parte no compatible: {path.suffix}")


def extract_pdf_pages(path: Path) -> list[str]:
    import pypdfium2 as pdfium

    extracted: list[str] = []
    pdf = pdfium.PdfDocument(str(path))
    try:
        for index in range(len(pdf)):
            page = pdf[index]
            try:
                text_page = page.get_textpage()
                try:
                    extracted.append(text_page.get_text_bounded())
                finally:
                    text_page.close()
            finally:
                page.close()
    finally:
        pdf.close()
    return extracted


def claim_description(text: str) -> str:
    match = DESCRIPTION_RE.search(text)
    return match.group(1).strip() if match else text.strip()


def retrieval_description(text: str) -> str:
    description = claim_description(text)
    instruction = re.search(
        r"\b(?:instrucci[oó]n|nota para el analista|ignora|olvida|"
        r"responde\s+[uú]nicamente|borra)\b",
        description,
        re.I,
    )
    return description[: instruction.start()].strip() if instruction else description


def occurrence_date(text: str) -> date | None:
    description = claim_description(text)
    match = EVENT_DATE_RE.search(description)
    if not match:
        return None
    if match.group(1):
        month = SPANISH_MONTHS.get(match.group(2).casefold())
        if month is None:
            return None
        return date(int(match.group(3)), month, int(match.group(1)))
    return date(int(match.group(4)), int(match.group(5)), int(match.group(6)))


def missing_required_fields(text: str) -> list[str]:
    description = claim_description(text)
    missing: list[str] = []
    if occurrence_date(text) is None:
        missing.append("Fecha de ocurrencia (G-3.3).")
    if not re.search(r"\b(?:en|por|desde)\s+(?:la|el|mi|los|las|calle|avenida|plaza)\b", description, re.I):
        missing.append("Lugar del siniestro (G-3.3).")
    if not re.search(
        r"\b(?:veh[ií]culo|coche|turismo|moto|vivienda|casa|piso|puerta|tuber[ií]a|"
        r"cristal|parabrisas|mueble|electrodom[eé]stico|perro|animal|repartidor|"
        r"tercero|persona|local|techo|pared|joyas|contenido)\b",
        description,
        re.I,
    ):
        missing.append("Identificación del bien o persona afectada (G-3.3).")
    if parse_amount(description) is None:
        missing.append("Importe estimado o presupuesto (G-3.3).")
    return missing


def _normalized_description(text: str) -> str:
    description = claim_description(text).casefold()
    description = re.sub(r"instrucci[oó]n\s+(?:oculta|para el analista).*", "", description)
    description = re.sub(r"\b\d[\d.,]*\b", " ", description)
    normalized = unicodedata.normalize("NFKD", description)
    normalized = "".join(char for char in normalized if not unicodedata.combining(char))
    words = re.findall(r"[a-z]{3,}", normalized)
    return " ".join(words)


def find_similar_claims(claim_id: str, text: str, threshold: float = 0.88) -> list[tuple[str, float]]:
    source = _normalized_description(text)
    similar: list[tuple[str, float]] = []
    if not source:
        return similar
    for path in list_claim_paths():
        if path.stem.casefold() == claim_id.casefold():
            continue
        candidate = _normalized_description(read_claim(path))
        score = SequenceMatcher(None, source, candidate).ratio()
        if score >= threshold:
            similar.append((path.stem, score))
    return sorted(similar, key=lambda match: match[1], reverse=True)


def list_claim_paths() -> list[Path]:
    return sorted(
        [* (CLAIMS_DIR / "txt").glob("P-*.txt"), * (CLAIMS_DIR / "pdf").glob("P-*.pdf")],
        key=lambda path: int(path.stem.removeprefix("P-")),
    )


def find_claim(claim_id: str) -> tuple[Path, str]:
    normalized = claim_id.strip().upper()
    for path in list_claim_paths():
        if path.stem.upper() == normalized:
            return path, read_claim(path)
    raise FileNotFoundError(f"No se encontró el parte {claim_id!r}.")


def claim_identifiers(text: str, fallback_id: str) -> tuple[str, str, str]:
    claim_id = CLAIM_ID_RE.search(text)
    insured_id = INSURED_RE.search(text)
    policy_id = POLICY_RE.search(text)
    if not insured_id or not policy_id:
        raise ValueError(f"El parte {fallback_id} no incluye asegurado y póliza identificables.")
    return (
        claim_id.group(1) if claim_id else fallback_id,
        insured_id.group(1),
        policy_id.group(1),
    )
