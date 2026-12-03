"""Multi-hop knowledge-graph enhancement for Acemap paper search.

This extends the pilot one-hop co-occurrence expansion with Personalized
PageRank (PPR), two-hop anchor support, lexical reranking, and conservative
fallbacks. It is usable without an LLM API key.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys
from collections import defaultdict, deque

from acemap_client import AcemapClient
from enhance_search import KG_PATH, concept_names, load_kg, query_seed_nodes, specific_concepts

RRF_K = 60
MIN_TERM_OVERLAP = 0.2
DRIFT_TOLERANCE = 0.15


def build_adjacency(kg: dict) -> dict[str, dict[str, float]]:
    adjacency: dict[str, dict[str, float]] = defaultdict(dict)
    for edge in kg["edges"]:
        left, right, weight = edge[:3]
        adjacency[left][right] = float(weight)
        adjacency[right][left] = float(weight)
    return dict(adjacency)


def personalized_pagerank(
    adjacency: dict[str, dict[str, float]],
    personalization: dict[str, float],
    damping: float = 0.85,
    max_iter: int = 80,
    tolerance: float = 1e-10,
) -> dict[str, float]:
    """Weighted PPR with teleportation to query-specific anchor nodes."""
    nodes = sorted(set(adjacency) | set(personalization))
    if not nodes:
        return {}
    positive = {node: max(float(weight), 0.0) for node, weight in personalization.items() if node in nodes}
    total = sum(positive.values())
    if total <= 0:
        teleport = {node: 1.0 / len(nodes) for node in nodes}
    else:
        teleport = {node: positive.get(node, 0.0) / total for node in nodes}
    rank = dict(teleport)

    for _ in range(max_iter):
        next_rank = {node: (1.0 - damping) * teleport[node] for node in nodes}
        dangling = 0.0
        for source in nodes:
            neighbours = adjacency.get(source, {})
            strength = sum(neighbours.values())
            if strength <= 0:
                dangling += rank.get(source, 0.0)
                continue
            for target, weight in neighbours.items():
                next_rank[target] += damping * rank.get(source, 0.0) * weight / strength
        if dangling:
            for node in nodes:
                next_rank[node] += damping * dangling * teleport[node]
        delta = sum(abs(next_rank[node] - rank.get(node, 0.0)) for node in nodes)
        rank = next_rank
        if delta < tolerance:
            break
    norm = sum(rank.values()) or 1.0
    return {node: score / norm for node, score in rank.items()}


def anchor_weights(kg: dict, baseline: list[dict], seed_nodes: list[str]) -> dict[str, float]:
    weights: dict[str, float] = defaultdict(float)
    for node in seed_nodes:
        weights[node] += 3.0
    for rank, work in enumerate(baseline[:10]):
        for concept in specific_concepts(work, kg["nodes"], 2):
            weights[concept] += 1.0 / (rank + 1)
    return dict(weights)


def resolve_seed_nodes(kg: dict, query: str, limit: int = 8) -> list[str]:
    """Resolve exact concepts, then seed-aware specific concepts.

    Acemap sometimes omits a broad concept such as ``Earthquake`` while
    retaining ``Earthquake prediction`` and ``Earthquake rupture``. For a query
    explicitly present in the graph's seed list, those specific nodes are safe
    anchors. Arbitrary ambiguous queries such as ``rock`` do not receive this
    fallback.
    """
    exact = query_seed_nodes(kg, query)
    if exact:
        return exact
    normalized = query.lower().strip()
    seed_set = {str(seed).lower().strip() for seed in kg.get("seeds", [])}
    if normalized not in seed_set or len(normalized) < 4:
        return []
    pattern = re.compile(rf"(?<!\w){re.escape(normalized)}(?!\w)")
    matches = [
        name for name, meta in kg["nodes"].items()
        if meta.get("level", 99) >= 2 and pattern.search(name.lower())
    ]
    matches.sort(key=lambda name: (-kg["nodes"][name].get("df", 0), name))
    return matches[:limit]


def anchor_support(
    adjacency: dict[str, dict[str, float]], anchors: set[str], max_hops: int = 2
) -> dict[str, set[str]]:
    support: dict[str, set[str]] = defaultdict(set)
    for anchor in anchors:
        queue = deque([(anchor, 0)])
        visited = {anchor}
        while queue:
            node, depth = queue.popleft()
            if depth == max_hops:
                continue
            for neighbour in adjacency.get(node, {}):
                if neighbour in visited:
                    continue
                visited.add(neighbour)
                support[neighbour].add(anchor)
                queue.append((neighbour, depth + 1))
    return dict(support)


def expand_terms_ppr(
    kg: dict,
    baseline: list[dict],
    query: str,
    seed_nodes: list[str],
    k: int = 6,
) -> list[tuple[str, float]]:
    adjacency = build_adjacency(kg)
    weights = anchor_weights(kg, baseline, seed_nodes)
    if not weights:
        return []
    scores = personalized_pagerank(adjacency, weights)
    support = anchor_support(adjacency, set(weights), max_hops=2)
    query_norm = query.lower().strip()
    max_df = 0.5 * max(kg.get("num_works", 1), 1)
    ranked: list[tuple[str, float]] = []
    for name, score in scores.items():
        meta = kg["nodes"].get(name)
        if not meta or name in weights:
            continue
        normalized = re.sub(r"\s*\(.*?\)", "", name.lower()).strip()
        redundant = bool(query_norm) and (
            normalized == query_norm or normalized in query_norm or query_norm in normalized
        )
        if redundant or meta["level"] < 2 or meta["df"] > max_df:
            continue
        if len(support.get(name, set())) < 2:
            continue
        rarity = math.log1p(max(kg["num_works"], 1) / max(meta["df"], 1))
        ranked.append((name, score * rarity))
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked[:k]


def reciprocal_rank_fusion(lists: list[tuple[float, list[dict]]]) -> dict[str, float]:
    scores: dict[str, float] = defaultdict(float)
    for weight, works in lists:
        for rank, work in enumerate(works):
            if work.get("id"):
                scores[work["id"]] += weight / (RRF_K + rank + 1)
    return dict(scores)


def query_tokens(query: str) -> set[str]:
    stop = {"a", "an", "and", "for", "in", "of", "on", "or", "the", "to", "with"}
    return {token for token in re.findall(r"[a-z0-9]+", query.lower()) if len(token) > 2 and token not in stop}


def enhance_final(
    client: AcemapClient,
    kg: dict,
    query: str,
    k: int = 6,
    size: int = 20,
) -> dict:
    payload = client.search_work(query, size=size)
    baseline = payload.get("results", [])
    nodes = kg["nodes"]
    top3 = [specific_concepts(work, nodes, 2) for work in baseline[:3]]
    consensus = set.intersection(*top3) if top3 else set()
    seeds = resolve_seed_nodes(kg, query)
    in_domain = bool(seeds) or bool(consensus)
    proposed = expand_terms_ppr(kg, baseline, query, seeds, k=k) if in_domain else []

    result = {
        "query": query,
        "gated": not in_domain,
        "seed_nodes": seeds,
        "drift_fallback": False,
        "terms": [],
        "term_scores": {name: score for name, score in proposed},
        "dropped_terms": [],
        "baseline": baseline,
        "enhanced": baseline,
        "provenance": {},
    }
    if not proposed:
        return result

    anchors = {name for work in baseline[:10] for name in specific_concepts(work, nodes, 2)}
    extra_lists: list[list[dict]] = []
    provenance: dict[str, list[str]] = defaultdict(list)
    kept_terms: list[str] = []
    for term, _score in proposed:
        works = client.search_work(term, size=10).get("results", [])
        overlap_fraction = sum(
            1 for work in works[:10] if anchors & set(concept_names(work))
        ) / max(len(works[:10]), 1)
        if overlap_fraction < MIN_TERM_OVERLAP:
            result["dropped_terms"].append([term, round(overlap_fraction, 3)])
            continue
        kept_terms.append(term)
        extra_lists.append(works)
        for work in works:
            if work.get("id"):
                provenance[work["id"]].append(term)

    result["terms"] = kept_terms
    if not extra_lists:
        result["gated"] = True
        return result

    fused = reciprocal_rank_fusion([(1.0, baseline)] + [(0.35, works) for works in extra_lists])
    all_works = baseline + [work for works in extra_lists for work in works]
    tokens = query_tokens(query)
    by_id: dict[str, dict] = {}
    for work in all_works:
        work_id = work.get("id")
        if not work_id:
            continue
        by_id.setdefault(work_id, work)
        overlap = len(anchors & set(concept_names(work)))
        fused[work_id] = fused.get(work_id, 0.0) + 0.01 * min(overlap, 3)
        text = f"{work.get('display_name', '')} {work.get('abstract', '')}".lower()
        fused[work_id] += 0.003 * min(sum(token in text for token in tokens), 3)

    enhanced = [by_id[work_id] for work_id in sorted(fused, key=lambda item: (-fused[item], item))]

    def on_topic(works: list[dict]) -> float:
        top = works[:10]
        return sum(1 for work in top if anchors & set(concept_names(work))) / max(len(top), 1)

    if on_topic(baseline) - on_topic(enhanced) > DRIFT_TOLERANCE:
        result["drift_fallback"] = True
        enhanced = baseline
    result["enhanced"] = enhanced
    result["provenance"] = dict(provenance)
    return result


def final_stats(result: dict) -> dict:
    baseline_ids = [work.get("id") for work in result["baseline"][:10]]
    enhanced_ids = [work.get("id") for work in result["enhanced"][:10]]

    def coverage(works: list[dict]) -> int:
        return len({name for work in works[:10] for name in concept_names(work)})

    return {
        "query": result["query"],
        "gated": result["gated"],
        "drift_fallback": result["drift_fallback"],
        "terms": result["terms"],
        "dropped_terms": result["dropped_terms"],
        "candidates": len({work.get("id") for work in result["enhanced"] if work.get("id")}),
        "new_in_top10": sum(work_id not in baseline_ids for work_id in enhanced_ids),
        "coverage_baseline": coverage(result["baseline"]),
        "coverage_enhanced": coverage(result["enhanced"]),
    }


def print_summary(result: dict) -> None:
    summary = final_stats(result)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nTop enhanced papers:")
    baseline_ids = {work.get("id") for work in result["baseline"][:10]}
    for index, work in enumerate(result["enhanced"][:10], 1):
        marker = "*" if work.get("id") not in baseline_ids else " "
        print(f"{index:>2}. {marker} {work.get('display_name', 'Untitled')} ({work.get('publication_year') or '?'})")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--size", type=int, default=20)
    parser.add_argument("--json", type=pathlib.Path)
    parser.add_argument("--kg", type=pathlib.Path, default=KG_PATH)
    args = parser.parse_args()
    result = enhance_final(AcemapClient(), load_kg(args.kg), args.query, k=args.k, size=args.size)
    print_summary(result)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps({**result, "stats": final_stats(result)}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
