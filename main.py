from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from insurance_claims.claims import find_claim, list_claim_paths
from insurance_claims.data_tools import InsuranceData
from insurance_claims.pipeline import analyze_claim
from insurance_claims.policy import record_human_decision
from insurance_claims.rag import PolicyKnowledgeBase


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analiza partes de siniestro con RAG, CrewAI y guardrails."
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--claim", help="Identificador de parte, por ejemplo P-088.")
    selection.add_argument("--list", action="store_true", help="Lista los partes disponibles.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Usa una recomendación local determinista, sin invocar un LLM.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Solicita una decisión humana si la policy exige revisión.",
    )
    parser.add_argument("--output", type=Path, help="Guarda el informe JSON en este archivo.")
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.list:
        for path in list_claim_paths():
            print(path.stem)
        return 0

    path, text = find_claim(args.claim)
    data = InsuranceData()
    knowledge_base = PolicyKnowledgeBase()
    report = analyze_claim(text, data, knowledge_base, use_demo=args.demo)
    if args.interactive and report.human_review_required:
        decision = input("Revisión humana requerida. Decisión (aprobar/rechazar): ")
        reviewer = input("Identificador del revisor: ")
        record_human_decision(report, decision, reviewer)

    serialized = report.model_dump_json(indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
        print(f"Informe guardado: {args.output}")
    else:
        print(serialized)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error al analizar el parte: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
