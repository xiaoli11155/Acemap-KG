"""Question answering over Acemap papers with KG retrieval and DeepSeek.

Retrieval works without an API key:
    python src/rag_search.py "What mechanisms initiate plate tectonics?" --retrieve-only

Generation requires DEEPSEEK_API_KEY:
    python src/rag_search.py "What mechanisms initiate plate tectonics?"
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys

import requests

from acemap_client import AcemapClient
from enhance_search import KG_PATH, load_kg
from final_search import enhance_final, final_stats

QUESTION_STOPWORDS = {
    "about", "are", "current", "does", "find", "for", "from", "have", "how", "into",
    "latest", "mechanisms", "most", "papers", "recent", "research", "results", "show",
    "studies", "that", "the", "their", "these", "this", "what", "when", "where", "which",
    "why", "with",
}


def plan_query(question: str, kg: dict) -> dict:
    normalized_question = " ".join(question.lower().split())
    matches = []
    for node in kg["nodes"]:
        normalized_node = re.sub(r"\s*\(.*?\)", "", node.lower()).strip()
        if len(normalized_node) >= 4 and re.search(rf"(?<!\w){re.escape(normalized_node)}(?!\w)", normalized_question):
            matches.append((node, normalized_node))
    matches.sort(key=lambda item: (-len(item[1]), item[0]))
    if matches:
        search_query = matches[0][1]
        concepts = [node for node, _ in matches[:5]]
        strategy = "knowledge-graph concept match"
    else:
        tokens = [
            token for token in re.findall(r"[a-z0-9-]+", normalized_question)
            if len(token) > 2 and token not in QUESTION_STOPWORDS
        ]
        search_query = " ".join(tokens[:6]) or question.strip()
        concepts = []
        strategy = "keyword fallback"
    return {
        "question": question,
        "search_query": search_query,
        "matched_concepts": concepts,
        "strategy": strategy,
        "recent_intent": bool(re.search(r"\b(recent|latest|newest|current)\b", normalized_question)),
    }


def select_evidence(papers: list[dict], limit: int = 8, recent: bool = False) -> list[dict]:
    candidates = [paper for paper in papers if paper.get("display_name")]
    if recent:
        candidates = sorted(
            enumerate(candidates[:20]),
            key=lambda item: (-(item[1].get("publication_year") or 0), item[0]),
        )
        candidates = [paper for _, paper in candidates]
    selected = []
    seen = set()
    for paper in candidates:
        paper_id = paper.get("id") or paper.get("doi") or paper["display_name"]
        if paper_id in seen:
            continue
        seen.add(paper_id)
        selected.append(paper)
        if len(selected) == limit:
            break
    return selected


def build_context(papers: list[dict], abstract_chars: int = 3500) -> str:
    blocks = []
    for index, paper in enumerate(papers, 1):
        abstract = (paper.get("abstract") or "No abstract available.").strip()
        concepts = ", ".join(
            concept.get("display_name", "") for concept in paper.get("concepts", [])[:12]
            if concept.get("display_name")
        )
        blocks.append(
            f"[{index}] {paper.get('display_name', 'Untitled')}\n"
            f"Year: {paper.get('publication_year') or 'unknown'}\n"
            f"DOI: {paper.get('doi') or 'unavailable'}\n"
            f"Concepts: {concepts}\n"
            f"Abstract: {abstract[:abstract_chars]}"
        )
    return "\n\n".join(blocks)


def call_deepseek(question: str, papers: list[dict], model: str = "deepseek-chat") -> str:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set")
    base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
    response = requests.post(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "temperature": 0.1,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an evidence-grounded academic assistant. Use only the supplied papers. "
                        "Every factual or synthesis sentence must end with one or more citations such as [1] or [1][2]. "
                        "Never leave a factual introductory or concluding sentence uncited. Never invent a citation. If evidence is "
                        "insufficient or conflicting, state that explicitly."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Question:\n{question}\n\nRetrieved papers:\n{build_context(papers)}",
                },
            ],
        },
        timeout=90,
    )
    response.raise_for_status()
    payload = response.json()
    return payload["choices"][0]["message"]["content"].strip()


def audit_citations(answer: str, source_count: int) -> dict:
    cited = [int(value) for value in re.findall(r"\[(\d+)\]", answer)]
    valid = sorted({value for value in cited if 1 <= value <= source_count})
    invalid = sorted({value for value in cited if value < 1 or value > source_count})
    return {
        "source_count": source_count,
        "valid_citations": valid,
        "invalid_citations": invalid,
        "citation_coverage": round(len(valid) / max(source_count, 1), 3),
        "has_citations": bool(cited),
        "passed": bool(valid) and not invalid,
    }


def source_list(papers: list[dict]) -> list[dict]:
    return [
        {
            "index": index,
            "id": paper.get("id"),
            "title": paper.get("display_name"),
            "year": paper.get("publication_year"),
            "doi": paper.get("doi"),
            "url": paper.get("primary_location", {}).get("landing_page_url"),
            "concepts": [
                concept.get("display_name") for concept in paper.get("concepts", [])[:12]
                if concept.get("display_name")
            ],
            "abstract": paper.get("abstract") or "",
        }
        for index, paper in enumerate(papers, 1)
    ]


def print_retrieval(plan: dict, result: dict, papers: list[dict]) -> None:
    print(f"planned query: {plan['search_query']} ({plan['strategy']})")
    print(f"expansion terms: {result['terms']}")
    print(json.dumps(final_stats(result), ensure_ascii=False, indent=2))
    print("\nEvidence:")
    for source in source_list(papers):
        print(f"[{source['index']}] {source['title']} ({source['year'] or '?'}) DOI={source['doi'] or '-'}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--retrieve-only", action="store_true")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--papers", type=int, default=8)
    parser.add_argument("--json", type=pathlib.Path)
    parser.add_argument("--kg", type=pathlib.Path, default=KG_PATH)
    args = parser.parse_args()

    kg = load_kg(args.kg)
    plan = plan_query(args.question, kg)
    result = enhance_final(AcemapClient(), kg, plan["search_query"])
    evidence = select_evidence(result["enhanced"], limit=args.papers, recent=plan["recent_intent"])
    print_retrieval(plan, result, evidence)

    payload = {"plan": plan, "retrieval": final_stats(result), "sources": source_list(evidence)}
    if not args.retrieve_only:
        try:
            answer = call_deepseek(args.question, evidence, model=args.model)
        except RuntimeError as exc:
            print(f"\nRAG generation skipped: {exc}. Set the key or use --retrieve-only.")
            return 2
        audit = audit_citations(answer, len(evidence))
        payload.update({"answer": answer, "citation_audit": audit})
        print(f"\nAnswer:\n{answer}\n\nCitation audit:\n{json.dumps(audit, indent=2)}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
