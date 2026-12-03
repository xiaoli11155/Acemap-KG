"""Claim-level two-pass citation-faithfulness evaluation for a saved RAG run."""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

from evaluate_retrieval import deepseek_json

ROOT = pathlib.Path(__file__).resolve().parent.parent


def extract_claims(answer: str) -> list[dict]:
    kept_lines = []
    for line in answer.splitlines():
        stripped = line.strip()
        if re.fullmatch(r"\*\*\d+\.\s+.*\*\*", stripped):
            continue
        stripped = re.sub(r"^\*\*[^*]+\*\*\s*", "", stripped)
        if stripped:
            kept_lines.append(stripped)
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", "\n".join(kept_lines))
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n+", cleaned)
    claims = []
    for part in parts:
        text = part.strip(" -\t")
        if len(text.split()) < 6 or text.endswith(":"):
            continue
        citations = [int(value) for value in re.findall(r"\[(\d+)\]", text)]
        claim_text = re.sub(r"\s*\[\d+\]", "", text).strip()
        claims.append({"id": f"C{len(claims) + 1:02d}", "claim": claim_text, "citations": citations})
    return claims


def judge_claims(question: str, claims: list[dict], sources: list[dict], model: str, pass_number: int) -> dict:
    source_blocks = []
    for source in sources:
        source_blocks.append(
            f"[{source['index']}] {source['title']}\nYear: {source.get('year')}\n"
            f"Abstract: {(source.get('abstract') or 'No abstract available.')[:3500]}"
        )
    claim_blocks = "\n".join(
        f"{item['id']} | citations={item['citations']} | {item['claim']}" for item in claims
    )
    emphasis = (
        "Use a strict entailment standard; matching topic alone is insufficient."
        if pass_number == 1 else
        "Independently verify whether the cited evidence entails each claim and its strength."
    )
    prompt = f"""Question: {question}

Evaluate each claim against its cited sources. If a claim has no citation, assess it against all supplied sources.
Verdicts:
- supported: the evidence directly supports the full claim at the stated strength.
- partial: only part of the claim is supported or the wording is stronger than the evidence.
- unsupported: the supplied evidence does not support it.
- contradicted: the evidence conflicts with it.
{emphasis}

Return exactly:
{{"claims":[{{"id":"C01","verdict":"supported","rationale":"brief source-grounded reason"}}]}}

Claims:
{claim_blocks}

Sources:
{chr(10).join(chr(10) + block for block in source_blocks)}
"""
    payload = deepseek_json(prompt, model)
    result = {item["id"]: item for item in payload.get("claims", [])}
    expected = {item["id"] for item in claims}
    if set(result) != expected:
        raise ValueError(f"claim judge mismatch; missing={sorted(expected - set(result))}")
    allowed = {"supported", "partial", "unsupported", "contradicted"}
    for item in result.values():
        if item.get("verdict") not in allowed:
            raise ValueError(f"invalid verdict: {item.get('verdict')}")
    return result


def adjudicate_claims(question: str, claims: list[dict], sources: list[dict], first: dict, second: dict, model: str) -> dict:
    disagreements = [item for item in claims if first[item["id"]]["verdict"] != second[item["id"]]["verdict"]]
    if not disagreements:
        return {}
    return judge_claims(question, disagreements, sources, model, pass_number=3)


def compute_metrics(claims: list[dict], final: dict, source_count: int) -> dict:
    weights = {"supported": 1.0, "partial": 0.5, "unsupported": 0.0, "contradicted": 0.0}
    valid_claims = []
    invalid_citations = set()
    utilized = set()
    for item in claims:
        valid = [value for value in item["citations"] if 1 <= value <= source_count]
        invalid_citations.update(value for value in item["citations"] if value < 1 or value > source_count)
        utilized.update(valid)
        valid_claims.append(bool(valid))
    verdicts = [final[item["id"]]["verdict"] for item in claims]
    cited_indices = [index for index, item in enumerate(claims) if item["citations"]]
    citation_correctness = (
        sum(weights[verdicts[index]] for index in cited_indices) / max(len(cited_indices), 1)
    )
    return {
        "claims": len(claims),
        "supported_claims": verdicts.count("supported"),
        "partial_claims": verdicts.count("partial"),
        "unsupported_claims": verdicts.count("unsupported"),
        "contradicted_claims": verdicts.count("contradicted"),
        "claim_faithfulness": sum(weights[verdict] for verdict in verdicts) / max(len(verdicts), 1),
        "citation_completeness": sum(valid_claims) / max(len(valid_claims), 1),
        "citation_correctness": citation_correctness,
        "source_utilization": len(utilized) / max(source_count, 1),
        "invalid_citations": sorted(invalid_citations),
    }


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=pathlib.Path, nargs="?", default=ROOT / "out" / "rag_live_test.json")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--output", type=pathlib.Path, default=ROOT / "out" / "rag_metrics_strict.json")
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    claims = extract_claims(payload["answer"])
    first = judge_claims(payload["plan"]["question"], claims, payload["sources"], args.model, 1)
    second = judge_claims(payload["plan"]["question"], claims, payload["sources"], args.model, 2)
    adjudicated = adjudicate_claims(
        payload["plan"]["question"], claims, payload["sources"], first, second, args.model
    )
    final = {item["id"]: adjudicated.get(item["id"]) or first[item["id"]] for item in claims}
    result = {
        "metadata": {
            "annotation_type": "two-pass LLM-assisted claim audit with disagreement adjudication",
            "model": args.model,
            "human_annotation": False,
        },
        "metrics": compute_metrics(claims, final, len(payload["sources"])),
        "claims": [
            {
                **item,
                "pass1": first[item["id"]],
                "pass2": second[item["id"]],
                "agreement": first[item["id"]]["verdict"] == second[item["id"]]["verdict"],
                "final": final[item["id"]],
            }
            for item in claims
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
