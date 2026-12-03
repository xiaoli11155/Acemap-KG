from __future__ import annotations

import pathlib
import sys
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from final_search import anchor_support, personalized_pagerank, resolve_seed_nodes  # noqa: E402
from build_large_kg import build_graph  # noqa: E402
from evaluate_rag import extract_claims  # noqa: E402
from evaluate_retrieval import metrics_for_run, quadratic_weighted_kappa  # noqa: E402
from rag_search import audit_citations, call_deepseek, plan_query  # noqa: E402


class FinalPipelineTests(unittest.TestCase):
    def test_personalized_pagerank_is_normalized_and_local(self):
        adjacency = {
            "A": {"B": 3.0},
            "B": {"A": 3.0, "C": 1.0},
            "C": {"B": 1.0, "D": 1.0},
            "D": {"C": 1.0},
        }
        scores = personalized_pagerank(adjacency, {"A": 1.0})
        self.assertAlmostEqual(sum(scores.values()), 1.0, places=8)
        self.assertGreater(scores["B"], scores["D"])

    def test_two_hop_anchor_support(self):
        adjacency = {
            "A": {"B": 1.0},
            "B": {"A": 1.0, "C": 1.0},
            "C": {"B": 1.0},
        }
        support = anchor_support(adjacency, {"A"}, max_hops=2)
        self.assertIn("A", support["C"])

    def test_query_planner_prefers_graph_concept(self):
        kg = {"nodes": {"Plate tectonics": {}, "Tectonics": {}, "Geology": {}}}
        plan = plan_query("What mechanisms initiate plate tectonics?", kg)
        self.assertEqual(plan["search_query"], "plate tectonics")
        self.assertEqual(plan["matched_concepts"][0], "Plate tectonics")

    def test_citation_audit_rejects_out_of_range_reference(self):
        audit = audit_citations("Supported by [1] and [4].", source_count=3)
        self.assertEqual(audit["valid_citations"], [1])
        self.assertEqual(audit["invalid_citations"], [4])
        self.assertFalse(audit["passed"])

    @mock.patch("rag_search.requests.post")
    def test_deepseek_request_uses_environment_key(self, post):
        response = mock.Mock()
        response.json.return_value = {"choices": [{"message": {"content": "Answer [1]."}}]}
        response.raise_for_status.return_value = None
        post.return_value = response
        papers = [{"display_name": "Paper", "publication_year": 2024, "doi": "10.1/x", "concepts": []}]
        with mock.patch.dict("os.environ", {"DEEPSEEK_API_KEY": "test-key"}, clear=True):
            answer = call_deepseek("Question?", papers)
        self.assertEqual(answer, "Answer [1].")
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer test-key")
        self.assertNotIn("test-key", str(post.call_args.kwargs["json"]))

    def test_rank_metrics_use_graded_and_binary_relevance(self):
        metrics = metrics_for_run(["a", "b", "c"], {"a": 3, "b": 0, "c": 2}, k=3)
        self.assertAlmostEqual(metrics["precision_at_10"], 2 / 3)
        self.assertAlmostEqual(metrics["pooled_recall_at_10"], 1.0)
        self.assertGreater(metrics["ndcg_at_10"], 0.9)

    def test_claim_extraction_preserves_citations(self):
        claims = extract_claims("A substantive scientific claim is supported here [1].")
        self.assertEqual(claims[0]["citations"], [1])
        self.assertNotIn("[1]", claims[0]["claim"])

    def test_claim_extraction_ignores_numbered_markdown_heading(self):
        claims = extract_claims("**1. Background evidence**\nA supported factual sentence appears here [1].")
        self.assertEqual(len(claims), 1)

    def test_claim_extraction_keeps_circa_year_with_citation(self):
        claims = extract_claims("The transition occurred at c. 2.2 Ga according to the source [1].")
        self.assertEqual(claims[0]["citations"], [1])

    def test_weighted_kappa_is_one_for_identical_grades(self):
        self.assertEqual(quadratic_weighted_kappa([(0, 0), (1, 1), (3, 3)]), 1.0)

    def test_large_graph_builder_filters_singletons(self):
        works = [
            {"concepts": [
                {"display_name": "A", "score": 0.9, "level": 2},
                {"display_name": "B", "score": 0.8, "level": 3},
            ]}
            for _ in range(3)
        ] + [{"concepts": [{"display_name": "Noise", "score": 0.9, "level": 2}]}]
        graph, report = build_graph(works, ["test"], min_node_df=2, min_edge_weight=2)
        self.assertEqual(set(graph["nodes"]), {"A", "B"})
        self.assertEqual(report["final_edges"], 1)

    def test_large_graph_builder_enforces_degree_cap(self):
        works = []
        for suffix in ("B", "C", "D"):
            works.extend([
                {"concepts": [
                    {"display_name": "A", "score": 0.9, "level": 2},
                    {"display_name": suffix, "score": 0.9, "level": 2},
                ]}
                for _ in range(2)
            ])
        graph, report = build_graph(
            works, ["test"], min_node_df=2, min_edge_weight=2, max_neighbours=1
        )
        self.assertEqual(report["maximum_degree"], 1)
        self.assertEqual(len(graph["edges"]), 1)

    def test_seed_aware_resolution_handles_missing_broad_node(self):
        kg = {
            "seeds": ["earthquake"],
            "nodes": {
                "Earthquake prediction": {"level": 2, "df": 20},
                "Earthquake rupture": {"level": 3, "df": 10},
                "Sedimentary rock": {"level": 2, "df": 50},
            },
        }
        self.assertEqual(resolve_seed_nodes(kg, "earthquake"), ["Earthquake prediction", "Earthquake rupture"])
        self.assertEqual(resolve_seed_nodes(kg, "rock"), [])


if __name__ == "__main__":
    unittest.main()
