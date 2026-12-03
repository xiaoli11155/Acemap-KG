# Final-project retrieval results

The comparison was reproduced with `python run_final_eval.py` on the nine pilot
queries. Both systems used the same Acemap cache and the same 635-node graph.

| Query | Pilot new@10 | Final new@10 | Final concept coverage |
| --- | ---: | ---: | ---: |
| plate tectonics | 2 | 2 | 51 → 54 |
| subduction | 1 | 2 | 57 → 60 |
| orogeny | 0 | 0 | 76 → 76 |
| seismology | 5 | 1 | 75 → 79 |
| geochemistry | 6 | 5 | 55 → 70 |
| mineralogy | 3 | 3 | 90 → 100 |
| volcano | 8 | 3 | 86 → 95 |
| earthquake | 0 | 0 | 68 → 68 |
| rock | 0 | 0 | 95 → 95 |

Aggregate results:

- 7/9 queries were enhanced by both versions.
- Mean new papers in the top ten: pilot 3.571; final 2.286.
- Mean final concept-coverage change across all queries: +4.889.
- The final version deliberately retrieves fewer new papers for `seismology`
  and `volcano`; this is consistent with its more conservative filtering.

These metrics measure retrieval diversity and change, not human relevance.
A final report should add blinded relevance judgements and report Precision@10,
Recall@10, and NDCG before claiming a search-quality improvement.

The natural-language example
`What mechanisms may initiate plate tectonics?` was mapped to
`plate tectonics`, retained five PPR expansion terms, rejected
`Hotspot (geology)` for zero baseline-neighbourhood overlap, and returned eight
papers with DOI metadata for RAG. The retrieval trace is saved in
`out/retrieval_plate_tectonics.json`.

## Strict pooled relevance evaluation

The top-ten results from baseline, pilot, and final systems formed a blinded,
deduplicated pool of 124 query-document pairs. Each pair received two
independent DeepSeek grades under the fixed 0--3 rubric, followed by a third
adjudication for disagreements. This is LLM-assisted annotation, not human
expert annotation.

- Exact pass agreement: 0.871
- Quadratic weighted Cohen's kappa: 0.902
- Binary relevance threshold: grade >= 2

| System | Precision@10 | Pooled Recall@10 | MAP@10 | MRR@10 | NDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.922 | 0.779 | 0.890 | 0.944 | 0.899 |
| Pilot KG | 0.922 | 0.778 | 0.891 | 0.944 | 0.873 |
| Final PPR | 0.911 | 0.771 | 0.866 | 0.944 | 0.887 |

All 95% bootstrap confidence intervals for the paired final-minus-baseline and
final-minus-pilot deltas include zero. The strict evaluation therefore does not
support a claim that the final retriever significantly improves ranking quality
on the current nine-query set. Its defensible contribution is broader graph
reasoning, natural-language planning, and grounded answer generation, not a
demonstrated retrieval-accuracy gain.

## Claim-level RAG evaluation

The live plate-tectonics answer was split into 13 factual claims and judged
twice against the cited abstracts, with disagreement adjudication.

| Metric | Value |
| --- | ---: |
| Claim faithfulness | 1.000 |
| Citation correctness | 1.000 |
| Citation completeness | 0.923 |
| Source utilization | 0.375 |
| Invalid citations | 0 |

The answer was well grounded, but it used only three of eight retrieved papers.
Future retrieval should reduce redundant evidence, and a human expert should
review the qrels and claim audit before publication-level conclusions are made.

## Larger geoscience graph

The expanded graph was built from 80 stratified geoscience seed queries and up
to 100 Acemap papers per query. It uses the same data source as the pilot.

| Property | Pilot graph | Larger graph |
| --- | ---: | ---: |
| Unique papers | 709 | 7,557 |
| Concept nodes | 635 | 3,155 |
| Edges | 6,965 | 26,607 |
| Largest connected component | 635 | 3,147 |

The larger graph began with 6,191 raw concepts and 153,805 raw co-occurrence
edges. Cleaning retained concepts appearing in at least two papers, edges
appearing at least twice with non-negative NPMI, and at most 100 neighbours per
node. The final maximum degree is exactly 100.

Across 12 cross-subfield queries, the number of queries receiving an
enhancement increased from 7 to 9. Mean top-ten concept-coverage gain increased
from +4.83 to +8.25. In particular, `earthquake` changed from gated fallback to
active enhancement, with coverage 68 -> 83 and three new top-ten papers;
`hydrology` also changed from fallback to enhancement. These are coverage and
functionality results, not evidence of higher human relevance; the strict qrels
evaluation must be rerun on the larger-graph rankings before making an accuracy
claim.
