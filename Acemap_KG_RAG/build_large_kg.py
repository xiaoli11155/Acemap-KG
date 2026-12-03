"""Build a larger, cleaned geoscience concept graph from Acemap.

The original 635-node pilot graph is left untouched. This script writes
``data/kg_geoscience_large.json`` and a compact build report.

Default scale: 80 seed queries x 100 papers. API responses are cached by the
existing AcemapClient, so interrupted or repeated builds reuse completed work.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import pathlib
import sys
from collections import Counter, defaultdict

from acemap_client import DATA_DIR, AcemapClient

SEED_GROUPS = {
    "core_geology": [
        "geology", "earth science", "geophysics", "geochemistry", "physical geography",
        "historical geology", "structural geology", "environmental geology", "geochronology",
    ],
    "tectonics_geodynamics": [
        "plate tectonics", "tectonics", "geodynamics", "subduction", "orogeny",
        "continental collision", "continental drift", "rift", "fault", "lithosphere",
        "mantle convection", "mantle plume", "oceanic crust", "continental crust",
    ],
    "seismology_hazards": [
        "seismology", "earthquake", "seismic wave", "seismic tomography", "active fault",
        "tsunami", "landslide", "geohazard", "paleoseismology",
    ],
    "volcanology_petrology": [
        "volcanology", "volcano", "magma", "igneous rock", "petrology", "metamorphism",
        "metamorphic rock", "geothermobarometry", "ophiolite", "kimberlite",
    ],
    "mineral_resources": [
        "mineralogy", "mineral deposit", "ore deposit", "economic geology",
        "mineral exploration", "critical minerals", "rare earth element", "hydrothermal vent",
    ],
    "sedimentary_paleontology": [
        "sedimentology", "stratigraphy", "sedimentary basin", "sedimentary rock",
        "carbonate platform", "sequence stratigraphy", "paleontology", "fossil",
        "paleoenvironment", "paleoclimate",
    ],
    "surface_water_cryosphere": [
        "geomorphology", "erosion", "weathering", "soil science", "hydrology",
        "hydrogeology", "groundwater", "river", "glaciology", "glacier",
        "permafrost", "karst",
    ],
    "ocean_climate_planetary": [
        "oceanography", "marine geology", "paleoceanography", "climatology",
        "climate change", "carbon cycle", "biogeochemistry", "planetary geology",
    ],
}

DEFAULT_SEEDS = [seed for group in SEED_GROUPS.values() for seed in group]
OUT_GRAPH = DATA_DIR / "kg_geoscience_large.json"
OUT_REPORT = DATA_DIR / "kg_geoscience_large_report.json"


def harvest(client: AcemapClient, seeds: list[str], works_per_seed: int) -> tuple[list[dict], dict]:
    works: dict[str, dict] = {}
    per_seed = {}
    for index, seed in enumerate(seeds, 1):
        payload = client.search_work(seed, size=works_per_seed)
        results = payload.get("results", [])
        before = len(works)
        for work in results:
            work_id = work.get("id")
            if work_id:
                works.setdefault(work_id, work)
        per_seed[seed] = {"returned": len(results), "new_unique": len(works) - before}
        print(
            f"[{index:02d}/{len(seeds)}] {seed:<28} returned={len(results):>3} "
            f"new={len(works) - before:>3} total={len(works):>5}",
            flush=True,
        )
    return list(works.values()), per_seed


def clean_concepts(work: dict, min_score: float) -> dict[str, dict]:
    cleaned = {}
    for concept in work.get("concepts", []):
        name = str(concept.get("display_name") or "").strip()
        score = float(concept.get("score") or 0.0)
        level = int(concept.get("level") if concept.get("level") is not None else 99)
        if not name or score < min_score or level > 5:
            continue
        previous = cleaned.get(name)
        if previous is None or score > previous["score"]:
            cleaned[name] = {"level": level, "score": score, "wikidata": concept.get("wikidata")}
    return cleaned


def build_graph(
    works: list[dict],
    seeds: list[str],
    min_concept_score: float = 0.15,
    min_node_df: int = 2,
    min_edge_weight: int = 2,
    min_npmi: float = 0.0,
    max_neighbours: int = 100,
) -> tuple[dict, dict]:
    node_df: Counter[str] = Counter()
    node_level: dict[str, int] = {}
    node_wikidata: dict[str, str | None] = {}
    raw_edges: Counter[tuple[str, str]] = Counter()
    usable_works = 0

    for work in works:
        concepts = clean_concepts(work, min_concept_score)
        if not concepts:
            continue
        usable_works += 1
        names = sorted(concepts)
        for name, meta in concepts.items():
            node_df[name] += 1
            node_level[name] = min(node_level.get(name, 99), meta["level"])
            node_wikidata.setdefault(name, meta["wikidata"])
        for left, right in itertools.combinations(names, 2):
            raw_edges[(left, right)] += 1

    eligible_nodes = {name for name, df in node_df.items() if df >= min_node_df}
    n_documents = max(usable_works, 1)
    candidates = []
    for (left, right), weight in raw_edges.items():
        if left not in eligible_nodes or right not in eligible_nodes or weight < min_edge_weight:
            continue
        p_xy = weight / n_documents
        p_x = node_df[left] / n_documents
        p_y = node_df[right] / n_documents
        pmi = math.log(p_xy / max(p_x * p_y, 1e-15))
        npmi = pmi / max(-math.log(p_xy), 1e-15) if p_xy < 1.0 else 1.0
        if npmi < min_npmi:
            continue
        # A combined ranking retains frequent, specific associations while NPMI
        # prevents broad hubs from monopolising every neighbourhood.
        rank_score = npmi * math.log1p(weight)
        candidates.append((left, right, weight, npmi, rank_score))

    # Greedy symmetric pruning enforces a true degree cap at both endpoints.
    candidates.sort(key=lambda edge: (-edge[4], -edge[2], edge[0], edge[1]))
    degree: Counter[str] = Counter()
    kept_edges = []
    kept_nodes = set()
    for left, right, weight, npmi, rank_score in candidates:
        if degree[left] >= max_neighbours or degree[right] >= max_neighbours:
            continue
        kept_edges.append([left, right, weight, round(npmi, 6), round(rank_score, 6)])
        kept_nodes.update((left, right))
        degree[left] += 1
        degree[right] += 1

    graph = {
        "schema_version": 2,
        "domain": "geoscience",
        "source": "Acemap work/search API",
        "seeds": seeds,
        "num_works": len(works),
        "num_usable_works": usable_works,
        "edge_fields": ["source", "target", "cooccurrence", "npmi", "rank_score"],
        "parameters": {
            "min_concept_score": min_concept_score,
            "min_node_df": min_node_df,
            "min_edge_weight": min_edge_weight,
            "min_npmi": min_npmi,
            "max_neighbours": max_neighbours,
        },
        "nodes": {
            name: {
                "level": node_level[name],
                "df": node_df[name],
                "wikidata": node_wikidata.get(name),
            }
            for name in sorted(kept_nodes)
        },
        "edges": kept_edges,
    }
    report = {
        "input_works": len(works),
        "usable_works": usable_works,
        "raw_nodes": len(node_df),
        "eligible_nodes": len(eligible_nodes),
        "raw_edges": len(raw_edges),
        "candidate_edges": len(candidates),
        "final_nodes": len(graph["nodes"]),
        "final_edges": len(kept_edges),
        "maximum_degree": max(degree.values(), default=0),
        "isolated_eligible_nodes_removed": len(eligible_nodes - kept_nodes),
        "top_nodes_by_df": sorted(
            ([name, node_df[name], node_level[name]] for name in kept_nodes),
            key=lambda item: (-item[1], item[0]),
        )[:30],
    }
    return graph, report


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--works-per-seed", type=int, default=100)
    parser.add_argument("--seeds", nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--min-concept-score", type=float, default=0.15)
    parser.add_argument("--min-node-df", type=int, default=2)
    parser.add_argument("--min-edge-weight", type=int, default=2)
    parser.add_argument("--min-npmi", type=float, default=0.0)
    parser.add_argument("--max-neighbours", type=int, default=100)
    parser.add_argument("--output", type=pathlib.Path, default=OUT_GRAPH)
    parser.add_argument("--report", type=pathlib.Path, default=OUT_REPORT)
    args = parser.parse_args()
    seeds = list(dict.fromkeys(seed.strip() for seed in args.seeds if seed.strip()))
    print(f"harvesting {len(seeds)} seed queries x {args.works_per_seed} papers", flush=True)
    works, per_seed = harvest(AcemapClient(), seeds, args.works_per_seed)
    print(f"building graph from {len(works)} unique works", flush=True)
    graph, report = build_graph(
        works,
        seeds,
        min_concept_score=args.min_concept_score,
        min_node_df=args.min_node_df,
        min_edge_weight=args.min_edge_weight,
        min_npmi=args.min_npmi,
        max_neighbours=args.max_neighbours,
    )
    report["seed_groups"] = SEED_GROUPS
    report["per_seed"] = per_seed
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"done: works={len(works)} nodes={len(graph['nodes'])} edges={len(graph['edges'])}\n"
        f"graph: {args.output}\nreport: {args.report}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
