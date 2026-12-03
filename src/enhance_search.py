"""Baseline Acemap search vs. knowledge-graph-expanded search.

Pipeline:
  1. baseline:  /work/search?keyword=Q                       (top-N)
  2. gate:      the query is enhanced only if its top-3 results agree on a
                specific KG concept (level >= 2); otherwise it is out of domain
  3. anchors:   specific concepts of the baseline results present in the KG
  4. expand:    1-hop KG neighbours, ranked by weighted co-occurrence
  5. recall:    one extra search per expansion term, merged with the baseline
  6. rerank:    reciprocal-rank fusion (baseline list weighted higher) plus a
                concept-overlap bonus, then a drift check that falls back to the
                baseline if the top-10 becomes less on-topic

Usage:
    python enhance_search.py "plate tectonics"
    python enhance_search.py "plate tectonics" --k 6 --json out/plate_tectonics.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections import defaultdict

from acemap_client import DATA_DIR, AcemapClient

RRF_K = 60
OVERLAP_BONUS = 0.5
DRIFT_TOLERANCE = 0.15
MIN_TERM_OVERLAP = 0.2
KG_PATH = DATA_DIR / "kg_geoscience_large.json"


def load_kg(path: pathlib.Path) -> dict:
    if not path.exists():
        raise SystemExit(f"KG not found: {path}\nRun `python build_kg.py` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def concept_names(work: dict) -> list[str]:
    return [c["display_name"] for c in work.get("concepts", []) if c.get("display_name")]


def query_seed_nodes(kg: dict, query: str) -> list[str]:
    """KG nodes that the query names directly, e.g. 'seismology' -> Seismology."""
    q = query.lower().strip()
    exact = [n for n in kg["nodes"] if n.lower() == q]
    if exact:
        return exact
    return [n for n in kg["nodes"]
            if re.sub(r"\s*\(.*?\)", "", n.lower()).strip() == q]


def specific_concepts(work: dict, nodes: dict, min_level: int) -> set[str]:
    return {n for n in concept_names(work) if n in nodes and nodes[n]["level"] >= min_level}


def expand_terms(kg: dict, baseline: list[dict], k: int, query: str = "",
                 seed_nodes: list[str] | None = None) -> list[tuple[str, float]]:
    """Rank 1-hop KG neighbours of the query's own concepts."""
    nodes = kg["nodes"]
    q = query.lower().strip()

    def redundant(name: str) -> bool:
        n = name.lower().strip()
        return bool(q) and (n == q or n in q or q in n)

    neighbours: dict[str, dict[str, float]] = defaultdict(dict)
    for a, b, w in kg["edges"]:
        neighbours[a][b] = w
        neighbours[b][a] = w

    anchor_weight: dict[str, float] = defaultdict(float)
    # the query's own KG nodes are the strongest anchors
    for name in seed_nodes or []:
        anchor_weight[name] = 1.0
    for rank, work in enumerate(baseline[:10]):
        for name in specific_concepts(work, nodes, 2):
            anchor_weight[name] += 1.0 / (1 + rank)

    scores: dict[str, float] = defaultdict(float)
    support: dict[str, set[str]] = defaultdict(set)
    n_works = max(kg["num_works"], 1)
    for anchor, aw in anchor_weight.items():
        df_a = nodes[anchor]["df"]
        for cand, w in neighbours.get(anchor, {}).items():
            # normalised co-occurrence (PMI-like) so that hubs such as
            # "Geology" and "Tectonics" do not dominate every expansion
            lift = (w * n_works) / max(df_a * nodes[cand]["df"], 1)
            scores[cand] += aw * lift
            support[cand].add(anchor)

    max_df = 0.5 * kg["num_works"]
    ranked = []
    for name, score in scores.items():
        meta = nodes[name]
        # >= 2 distinct anchors, specific enough, not a broad hub, not the query
        if len(support[name]) < 2 or meta["level"] < 2 or meta["df"] > max_df or redundant(name):
            continue
        ranked.append((name, score))
    ranked.sort(key=lambda x: -x[1])
    return ranked[:k]


def rrf(lists: list[tuple[float, list[dict]]]) -> dict[str, float]:
    scores: dict[str, float] = defaultdict(float)
    for weight, works in lists:
        for rank, work in enumerate(works):
            scores[work["id"]] += weight * 1.0 / (RRF_K + rank + 1)
    return scores


def enhance(
    client: AcemapClient,
    kg: dict,
    query: str,
    k: int = 6,
    size: int = 20,
    baseline_weight: float = 1.0,
    expand_weight: float = 0.3,
    consensus_level: int = 2,
) -> dict:
    baseline = client.search_work(query, size=size)["results"]
    nodes = kg["nodes"]

    top3 = [specific_concepts(w, nodes, consensus_level) for w in baseline[:3]]
    consensus = set.intersection(*top3) if top3 else set()
    seeds = query_seed_nodes(kg, query)
    gate = bool(seeds) or bool(consensus)
    terms = expand_terms(kg, baseline, k, query, seeds) if gate else []

    result = {
        "query": query,
        "gated": not gate,
        "seed_nodes": seeds,
        "drift_fallback": False,
        "terms": [t for t, _ in terms],
        "baseline": baseline,
        "enhanced": baseline,
    }
    if not terms:
        return result

    anchors = {n for w in baseline[:10] for n in specific_concepts(w, nodes, 2)}

    extra_lists = []
    provenance: dict[str, list[str]] = defaultdict(list)
    kept_terms = []
    dropped_terms = []
    for term, _score in terms:
        works = client.search_work(term, size=10)["results"]
        # a term is only accepted if its own results stay in the query's
        # concept neighbourhood; this drops lexical accidents such as
        # "mineralogy" -> "Martian"
        frac = sum(1 for w in works[:10] if anchors & set(concept_names(w))) / max(len(works), 1)
        if frac < MIN_TERM_OVERLAP:
            dropped_terms.append((term, round(frac, 2)))
            continue
        kept_terms.append(term)
        extra_lists.append(works)
        for work in works:
            provenance[work["id"]].append(term)

    result["terms"] = kept_terms
    result["dropped_terms"] = dropped_terms
    if not extra_lists:
        result["gated"] = True
        return result

    fused = rrf([(baseline_weight, baseline)] + [(expand_weight, lst) for lst in extra_lists])
    for work in baseline + [w for lst in extra_lists for w in lst]:
        overlap = len(anchors & set(concept_names(work)))
        if overlap:
            fused[work["id"]] += OVERLAP_BONUS * min(overlap, 3) / 3

    by_id = {w["id"]: w for w in baseline}
    for lst in extra_lists:
        for w in lst:
            by_id.setdefault(w["id"], w)
    ranked = sorted(fused, key=lambda wid: -fused[wid])
    enhanced = [by_id[wid] for wid in ranked]

    def on_topic(works: list[dict]) -> float:
        top = works[:10]
        return sum(1 for w in top if anchors & set(concept_names(w))) / max(len(top), 1)

    if on_topic(baseline) - on_topic(enhanced) > DRIFT_TOLERANCE:
        result["drift_fallback"] = True
        enhanced = baseline

    result.update({"enhanced": enhanced, "provenance": dict(provenance)})
    return result


def stats(result: dict) -> dict:
    base_ids = [w["id"] for w in result["baseline"][:10]]
    enh_ids = [w["id"] for w in result["enhanced"][:10]]

    def coverage(works: list[dict]) -> int:
        return len({n for w in works[:10] for n in concept_names(w)})

    return {
        "query": result["query"],
        "gated": result["gated"],
        "drift_fallback": result["drift_fallback"],
        "terms": result["terms"],
        "candidates": len({w["id"] for w in result["enhanced"]}),
        "new_in_top10": len([i for i in enh_ids if i not in base_ids]),
        "coverage_baseline": coverage(result["baseline"]),
        "coverage_enhanced": coverage(result["enhanced"]),
    }


def print_report(result: dict) -> None:
    s = stats(result)
    if s["gated"]:
        print(f"query {s['query']!r}: out of domain (top-3 share no specific KG concept) -> baseline only")
    else:
        print(f"query {s['query']!r}: expansion terms {s['terms']}")
        if s["drift_fallback"]:
            print("  drift check failed -> fell back to baseline order")
        print(f"  candidates={s['candidates']}  new in top-10={s['new_in_top10']}  "
              f"concept coverage {s['coverage_baseline']} -> {s['coverage_enhanced']}")

    base = result["baseline"]
    enh = result["enhanced"]
    base_ids = {w["id"] for w in base[:10]}
    print(f"\n{'#':>2}  {'baseline':<50} | {'enhanced (new = *)':<50}")
    print("-" * 110)
    for i in range(10):
        b = base[i] if i < len(base) else None
        e = enh[i] if i < len(enh) else None
        bt = f"{b['display_name'][:36]} ({b.get('publication_year') or '?'})" if b else ""
        et = f"{e['display_name'][:36]} ({e.get('publication_year') or '?'})" if e else ""
        mark = "*" if e and e["id"] not in base_ids else " "
        print(f"{i + 1:>2}  {bt:<50} | {mark}{et:<50}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query")
    parser.add_argument("--k", type=int, default=6, help="number of expansion terms")
    parser.add_argument("--size", type=int, default=20, help="results per single search")
    parser.add_argument("--baseline-weight", type=float, default=1.0)
    parser.add_argument("--expand-weight", type=float, default=0.3)
    parser.add_argument("--consensus-level", type=int, default=2)
    parser.add_argument("--json", type=pathlib.Path, help="write full result JSON here")
    args = parser.parse_args()

    kg = load_kg(KG_PATH)
    result = enhance(AcemapClient(), kg, args.query, k=args.k, size=args.size,
                     baseline_weight=args.baseline_weight, expand_weight=args.expand_weight,
                     consensus_level=args.consensus_level)
    print_report(result)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {**result, "stats": stats(result)}
        args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
