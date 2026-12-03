"""Blind two-pass LLM annotation and strict pooled retrieval metrics.

Generate qrels and metrics:
    python evaluate_retrieval.py --annotate

Recompute metrics from saved qrels without API calls:
    python evaluate_retrieval.py
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import pathlib
import random
import statistics
import sys
from typing import Iterable

import requests

from acemap_client import AcemapClient
from enhance_search import KG_PATH, enhance, load_kg
from final_search import enhance_final

QUERIES = [
    "plate tectonics", "subduction", "orogeny", "seismology", "geochemistry",
    "mineralogy", "volcano", "earthquake", "rock",
]
ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_QRELS = ROOT / "evaluation" / "qrels_llm.json"
DEFAULT_OUTPUT = ROOT / "out" / "retrieval_metrics_strict.json"
GRADE_THRESHOLD = 2

RUBRIC = """Use this four-level topical-relevance rubric:
3 = highly relevant: the paper directly studies the query topic as a central subject.
2 = relevant: the paper substantively addresses the topic, but it is not the sole central subject.
1 = marginal/background: broad context or a weak indirect connection only.
0 = irrelevant: no substantive connection, including accidental lexical overlap.
Judge topical relevance, not paper quality, citation count, or recency."""


def collect_runs(client: AcemapClient, kg: dict) -> tuple[dict, dict]:
    runs: dict[str, dict[str, list[dict]]] = {}
    pools: dict[str, list[dict]] = {}
    for query in QUERIES:
        baseline = client.search_work(query, size=20).get("results", [])
        pilot = enhance(client, kg, query)["enhanced"]
        final = enhance_final(client, kg, query)["enhanced"]
        runs[query] = {
            "baseline": baseline[:10],
            "pilot": pilot[:10],
            "final": final[:10],
        }
        by_id: dict[str, dict] = {}
        for system in ("baseline", "pilot", "final"):
            for paper in runs[query][system]:
                if paper.get("id"):
                    by_id.setdefault(paper["id"], paper)
        pools[query] = list(by_id.values())
    return runs, pools


def paper_text(label: str, paper: dict) -> str:
    concepts = ", ".join(
        concept.get("display_name", "") for concept in paper.get("concepts", [])[:12]
        if concept.get("display_name")
    )
    abstract = (paper.get("abstract") or "No abstract available.").strip()[:1400]
    return (
        f"{label}\nTitle: {paper.get('display_name', 'Untitled')}\n"
        f"Year: {paper.get('publication_year') or 'unknown'}\n"
        f"Concepts: {concepts}\nAbstract: {abstract}"
    )


def parse_json_object(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1]
        cleaned = cleaned.rsplit("```", 1)[0]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("judge response did not contain a JSON object")
    return json.loads(cleaned[start:end + 1])


def deepseek_json(prompt: str, model: str, attempts: int = 2) -> dict:
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set")
    url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/") + "/chat/completions"
    last_error: Exception | None = None
    for _ in range(attempts):
        try:
            response = requests.post(
                url,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": "Return valid JSON only. Apply the rubric consistently."},
                        {"role": "user", "content": prompt},
                    ],
                },
                timeout=120,
            )
            response.raise_for_status()
            return parse_json_object(response.json()["choices"][0]["message"]["content"])
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise RuntimeError(f"DeepSeek judge failed: {last_error}")


def judge_pass(query: str, papers: list[dict], model: str, pass_number: int) -> dict[str, dict]:
    order = list(range(len(papers)))
    random.Random(3602 + pass_number * 1009 + sum(map(ord, query))).shuffle(order)
    label_to_paper = {f"D{position + 1:02d}": papers[index] for position, index in enumerate(order)}
    documents = "\n\n".join(paper_text(label, paper) for label, paper in label_to_paper.items())
    emphasis = (
        "Be conservative: do not reward broad field overlap." if pass_number == 1
        else "Independently assess substantive topical relevance; do not infer the first pass."
    )
    prompt = f"""Query: {query}

{RUBRIC}
{emphasis}

The document order is randomized and system provenance is hidden.
Return exactly one judgment per label as:
{{"judgments":[{{"label":"D01","grade":0,"rationale":"brief evidence-based reason"}}]}}

Documents:
{documents}
"""
    payload = deepseek_json(prompt, model)
    raw = {item["label"]: item for item in payload.get("judgments", []) if item.get("label") in label_to_paper}
    if set(raw) != set(label_to_paper):
        missing = sorted(set(label_to_paper) - set(raw))
        raise ValueError(f"judge omitted labels: {missing}")
    result = {}
    for label, paper in label_to_paper.items():
        grade = int(raw[label]["grade"])
        if grade not in (0, 1, 2, 3):
            raise ValueError(f"invalid grade {grade} for {label}")
        result[paper["id"]] = {"grade": grade, "rationale": str(raw[label].get("rationale", ""))}
    return result


def adjudicate(query: str, papers: list[dict], first: dict, second: dict, model: str) -> dict[str, dict]:
    disagreements = [paper for paper in papers if first[paper["id"]]["grade"] != second[paper["id"]]["grade"]]
    if not disagreements:
        return {}
    label_map = {f"A{index + 1:02d}": paper for index, paper in enumerate(disagreements)}
    blocks = []
    for label, paper in label_map.items():
        work_id = paper["id"]
        blocks.append(
            paper_text(label, paper)
            + f"\nFirst grade: {first[work_id]['grade']} ({first[work_id]['rationale']})"
            + f"\nSecond grade: {second[work_id]['grade']} ({second[work_id]['rationale']})"
        )
    prompt = f"""Adjudicate relevance disagreements for query: {query}

{RUBRIC}
Choose the final grade from the evidence, not by averaging the two grades.
Return: {{"judgments":[{{"label":"A01","grade":0,"rationale":"adjudication reason"}}]}}

{chr(10).join(chr(10) + block for block in blocks)}
"""
    payload = deepseek_json(prompt, model)
    raw = {item["label"]: item for item in payload.get("judgments", []) if item.get("label") in label_map}
    if set(raw) != set(label_map):
        raise ValueError("adjudicator omitted one or more disagreement labels")
    return {
        paper["id"]: {"grade": int(raw[label]["grade"]), "rationale": raw[label].get("rationale", "")}
        for label, paper in label_map.items()
    }


def annotate(pools: dict[str, list[dict]], model: str, destination: pathlib.Path) -> dict:
    qrels = {
        "metadata": {
            "annotation_type": "two-pass LLM-assisted blind annotation with disagreement adjudication",
            "model": model,
            "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "rubric": RUBRIC,
            "relevant_threshold": GRADE_THRESHOLD,
            "human_annotation": False,
        },
        "queries": {},
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    for index, query in enumerate(QUERIES, 1):
        papers = pools[query]
        print(f"annotating {index}/{len(QUERIES)}: {query} ({len(papers)} pooled papers)")
        first = judge_pass(query, papers, model, pass_number=1)
        second = judge_pass(query, papers, model, pass_number=2)
        adjudicated = adjudicate(query, papers, first, second, model)
        documents = {}
        for paper in papers:
            work_id = paper["id"]
            final = adjudicated.get(work_id) or first[work_id]
            documents[work_id] = {
                "title": paper.get("display_name"),
                "year": paper.get("publication_year"),
                "pass1_grade": first[work_id]["grade"],
                "pass2_grade": second[work_id]["grade"],
                "agreement": first[work_id]["grade"] == second[work_id]["grade"],
                "final_grade": final["grade"],
                "final_rationale": final["rationale"],
            }
        qrels["queries"][query] = {
            "pool_size": len(papers),
            "disagreements": len(adjudicated),
            "documents": documents,
        }
        destination.write_text(json.dumps(qrels, ensure_ascii=False, indent=2), encoding="utf-8")
    return qrels


def export_qrels_csv(qrels: dict, destination: pathlib.Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "query", "work_id", "title", "year", "pass1_grade", "pass2_grade",
                "agreement", "final_grade", "final_rationale",
            ],
        )
        writer.writeheader()
        for query, query_data in qrels["queries"].items():
            for work_id, document in query_data["documents"].items():
                writer.writerow({"query": query, "work_id": work_id, **document})


def dcg(grades: list[int]) -> float:
    return sum((2 ** grade - 1) / math.log2(rank + 2) for rank, grade in enumerate(grades))


def metrics_for_run(ids: list[str], grades: dict[str, int], k: int = 10) -> dict:
    ranked = ids[:k]
    values = [grades.get(work_id, 0) for work_id in ranked]
    binary = [grade >= GRADE_THRESHOLD for grade in values]
    total_relevant = sum(grade >= GRADE_THRESHOLD for grade in grades.values())
    precision = sum(binary) / k
    recall = sum(binary) / max(total_relevant, 1)
    precisions = []
    relevant_seen = 0
    reciprocal_rank = 0.0
    for rank, is_relevant in enumerate(binary, 1):
        if is_relevant:
            relevant_seen += 1
            precisions.append(relevant_seen / rank)
            if reciprocal_rank == 0.0:
                reciprocal_rank = 1.0 / rank
    average_precision = sum(precisions) / max(min(total_relevant, k), 1)
    ideal = sorted(grades.values(), reverse=True)[:k]
    ndcg = dcg(values) / max(dcg(ideal), 1e-12)
    return {
        "precision_at_10": precision,
        "pooled_recall_at_10": recall,
        "map_at_10": average_precision,
        "mrr_at_10": reciprocal_rank,
        "ndcg_at_10": ndcg,
    }


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(max(int(round((len(ordered) - 1) * fraction)), 0), len(ordered) - 1)
    return ordered[index]


def bootstrap_ci(values: list[float], samples: int = 5000) -> list[float]:
    rng = random.Random(3602)
    means = [statistics.mean(rng.choice(values) for _ in values) for _ in range(samples)]
    return [percentile(means, 0.025), percentile(means, 0.975)]


def quadratic_weighted_kappa(pairs: Iterable[tuple[int, int]], categories: int = 4) -> float | None:
    pairs = list(pairs)
    if not pairs:
        return None
    first_counts = [0] * categories
    second_counts = [0] * categories
    observed = [[0] * categories for _ in range(categories)]
    for first, second in pairs:
        first_counts[first] += 1
        second_counts[second] += 1
        observed[first][second] += 1
    total = len(pairs)
    denominator = max((categories - 1) ** 2, 1)
    observed_disagreement = sum(
        ((i - j) ** 2 / denominator) * observed[i][j] / total
        for i in range(categories) for j in range(categories)
    )
    expected_disagreement = sum(
        ((i - j) ** 2 / denominator) * (first_counts[i] / total) * (second_counts[j] / total)
        for i in range(categories) for j in range(categories)
    )
    if expected_disagreement == 0:
        return 1.0 if observed_disagreement == 0 else None
    return 1.0 - observed_disagreement / expected_disagreement


def evaluate(runs: dict, qrels: dict) -> dict:
    per_query = {}
    for query in QUERIES:
        grades = {
            work_id: int(item["final_grade"])
            for work_id, item in qrels["queries"][query]["documents"].items()
        }
        per_query[query] = {}
        for system, papers in runs[query].items():
            per_query[query][system] = metrics_for_run([paper["id"] for paper in papers], grades)

    metric_names = list(next(iter(next(iter(per_query.values())).values())).keys())
    aggregate = {}
    for system in ("baseline", "pilot", "final"):
        aggregate[system] = {}
        for metric in metric_names:
            values = [per_query[query][system][metric] for query in QUERIES]
            aggregate[system][metric] = {
                "mean": statistics.mean(values),
                "bootstrap_95_ci": bootstrap_ci(values),
            }
    deltas = {}
    for comparator in ("baseline", "pilot"):
        deltas[f"final_minus_{comparator}"] = {}
        for metric in metric_names:
            values = [
                per_query[query]["final"][metric] - per_query[query][comparator][metric]
                for query in QUERIES
            ]
            deltas[f"final_minus_{comparator}"][metric] = {
                "mean": statistics.mean(values),
                "bootstrap_95_ci": bootstrap_ci(values),
            }
    agreement_total = sum(item["pool_size"] for item in qrels["queries"].values())
    disagreement_total = sum(item["disagreements"] for item in qrels["queries"].values())
    pass_pairs = [
        (int(document["pass1_grade"]), int(document["pass2_grade"]))
        for query in qrels["queries"].values()
        for document in query["documents"].values()
    ]
    return {
        "annotation": qrels["metadata"],
        "pool_documents": agreement_total,
        "raw_pass_agreement": 1.0 - disagreement_total / max(agreement_total, 1),
        "quadratic_weighted_kappa": quadratic_weighted_kappa(pass_pairs),
        "per_query": per_query,
        "aggregate": aggregate,
        "paired_deltas": deltas,
    }


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotate", action="store_true")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--qrels", type=pathlib.Path, default=DEFAULT_QRELS)
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    kg = load_kg(KG_PATH)
    runs, pools = collect_runs(AcemapClient(), kg)
    if args.annotate:
        qrels = annotate(pools, args.model, args.qrels)
    else:
        if not args.qrels.exists():
            raise SystemExit(f"qrels not found: {args.qrels}; run with --annotate")
        qrels = json.loads(args.qrels.read_text(encoding="utf-8"))
    export_qrels_csv(qrels, args.qrels.with_suffix(".csv"))
    result = evaluate(runs, qrels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "pool_documents": result["pool_documents"],
        "raw_pass_agreement": result["raw_pass_agreement"],
        "quadratic_weighted_kappa": result["quadratic_weighted_kappa"],
        "aggregate": result["aggregate"],
        "paired_deltas": result["paired_deltas"],
    }, ensure_ascii=False, indent=2))
    print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
