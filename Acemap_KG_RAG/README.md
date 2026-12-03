# Acemap KG-RAG Final Project

This folder is an independent extension of the pilot project. The pilot code in
`../acemap_kg/` is unchanged.

## Added capabilities

1. **Multi-hop graph retrieval**: query-specific anchors seed weighted
   Personalized PageRank over the 635-node geoscience graph. Candidate concepts
   require support from at least two anchors within two hops.
2. **Safer reranking**: expansion-result filtering, weighted reciprocal-rank
   fusion, lexical relevance, concept overlap, and drift fallback.
3. **Natural-language query planning**: a question is mapped to the longest
   matching graph concept, with a deterministic keyword fallback.
4. **DeepSeek RAG**: retrieved titles, abstracts, concepts, years, and DOIs are
   supplied as evidence. The answer must cite sources as `[1]`, `[2]`, etc.
5. **Citation audit**: generated citation numbers are checked against the
   retrieved source list.
6. **Graph analysis and evaluation**: global PageRank/component statistics and
   a pilot-versus-final retrieval comparison.

## Setup

```powershell
cd acemap_kg_final
python -m pip install -r requirements.txt
```

Only `requests` is required. No GPU or local model is needed.

## Retrieval without an LLM

```powershell
python final_search.py "plate tectonics"
python rag_search.py "What mechanisms initiate plate tectonics?" --retrieve-only
```

The second command demonstrates natural-language planning, KG retrieval, and
the exact evidence that would be sent to the model.

## DeepSeek RAG

Set the key in the current PowerShell session:

```powershell
$env:DEEPSEEK_API_KEY="your-key"
python rag_search.py "What mechanisms initiate plate tectonics?"
```

The key is read only from the environment and is never saved. To use a
compatible endpoint, optionally set `DEEPSEEK_BASE_URL`.

Save a machine-readable run:

```powershell
python rag_search.py "What mechanisms initiate plate tectonics?" `
  --json out/rag_plate_tectonics.json
```

## Evaluation and tests

```powershell
python analyze_graph.py
python run_final_eval.py
python -m unittest discover -s tests -v
```

Outputs are written to `out/graph_analysis.json` and `out/final_eval.json`.
The current reproduced comparison and its interpretation are summarized in
`RESULTS.md`.

## Larger geoscience graph

Build a separate cleaned graph from 80 geoscience seed queries and up to 100
papers per query:

```powershell
python build_large_kg.py
```

This leaves the pilot graph untouched and writes
`data/kg_geoscience_large.json` plus `data/kg_geoscience_large_report.json`.
Cleaning uses concept confidence, document frequency, co-occurrence frequency,
NPMI, and a per-node neighbour cap. Completed API calls are cached, so an
interrupted build can be resumed safely.

The current cached build contains 7,557 unique papers, 3,155 nodes, and 26,607
cleaned edges. The original 635-node graph remains available for controlled
comparison.

Use the larger graph explicitly in retrieval:

```powershell
python final_search.py "earthquake" --kg data/kg_geoscience_large.json
python rag_search.py "What causes major earthquakes?" --retrieve-only `
  --kg data/kg_geoscience_large.json
python analyze_graph.py --kg data/kg_geoscience_large.json `
  --output out/graph_analysis_large.json
python compare_graph_scale.py
```

## Strict evaluation with saved qrels

Generate blind two-pass LLM-assisted relevance judgments and calculate
Precision@10, pooled Recall@10, MAP@10, MRR@10, and NDCG@10:

```powershell
$env:DEEPSEEK_API_KEY="your-key"
python evaluate_retrieval.py --annotate
```

Recompute the metrics later without API calls:

```powershell
python evaluate_retrieval.py
```

Audit a saved RAG answer claim by claim:

```powershell
python evaluate_rag.py out/rag_live_test.json
```

The qrels explicitly record `human_annotation: false`. See
`evaluation/ANNOTATION_GUIDE.md` for the rubric and recommended human review.
Strict outputs are saved as `evaluation/qrels_llm.json`,
`evaluation/qrels_llm.csv`, `out/retrieval_metrics_strict.json`, and
`out/rag_metrics_strict.json`.

## Reproducibility

- `data/kg_geoscience.json` is the same 709-paper, 635-node, 6,965-edge graph
  used by the pilot.
- `cache/` contains Acemap responses; unseen expansion terms require network
  access and are cached automatically.
- Retrieval, query planning, graph ranking, and citation auditing are fully
  deterministic. LLM wording may vary, so the generated answer and citation
  audit should be saved together.
