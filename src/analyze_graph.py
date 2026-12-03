"""Compute reproducible global statistics and PageRank for the geoscience KG."""

from __future__ import annotations

import json
import argparse
import pathlib
import sys

from enhance_search import KG_PATH, load_kg
from final_search import build_adjacency, personalized_pagerank

OUT = pathlib.Path(__file__).resolve().parent.parent / "out" / "graph_analysis.json"


def connected_components(adjacency: dict[str, dict[str, float]]) -> list[list[str]]:
    unseen = set(adjacency)
    components = []
    while unseen:
        start = min(unseen)
        stack = [start]
        unseen.remove(start)
        component = []
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbour in adjacency.get(node, {}):
                if neighbour in unseen:
                    unseen.remove(neighbour)
                    stack.append(neighbour)
        components.append(sorted(component))
    return sorted(components, key=lambda component: (-len(component), component[0]))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kg", type=pathlib.Path, default=KG_PATH)
    parser.add_argument("--output", type=pathlib.Path, default=OUT)
    args = parser.parse_args()
    kg = load_kg(args.kg)
    adjacency = build_adjacency(kg)
    uniform = {node: 1.0 for node in adjacency}
    pagerank = personalized_pagerank(adjacency, uniform)
    components = connected_components(adjacency)
    weighted_degree = {node: sum(neighbours.values()) for node, neighbours in adjacency.items()}
    payload = {
        "domain": kg.get("domain"),
        "num_works": kg.get("num_works"),
        "nodes": len(kg["nodes"]),
        "edges": len(kg["edges"]),
        "components": len(components),
        "largest_component": len(components[0]) if components else 0,
        "top_pagerank": sorted(pagerank.items(), key=lambda item: (-item[1], item[0]))[:20],
        "top_weighted_degree": sorted(weighted_degree.items(), key=lambda item: (-item[1], item[0]))[:20],
    }
    args.output.parent.mkdir(exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
