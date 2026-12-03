# Acemap KG-RAG

An Acemap academic search system enhanced with a geoscience knowledge graph,
Personalized PageRank retrieval, and evidence-grounded DeepSeek RAG.

## Repository layout

```text
.
├── src/             # Python implementation
├── data/            # Reproducible geoscience knowledge graph
├── evaluation/      # Saved qrels and annotation guide
├── tests/           # Unit tests
├── poster.pdf       # Project poster (repository root)
├── RESULTS.md       # Reproduced results and interpretation
└── START_HERE_中文.md
```

## Setup

```powershell
python -m pip install -r requirements.txt
```

Only `requests` is required. No GPU or local model is needed.

## Retrieval without an LLM

```powershell
python src/final_search.py "plate tectonics"
python src/rag_search.py "What mechanisms initiate plate tectonics?" --retrieve-only
```

The second command shows the planned query, graph expansion, ranked papers,
and the evidence that would be sent to the language model.

## DeepSeek RAG

Set the key only in the current PowerShell session:

```powershell
$env:DEEPSEEK_API_KEY="your-key"
python src/rag_search.py "What mechanisms initiate plate tectonics?"
```

The key is read from the environment and is never saved. A compatible endpoint
can be selected with `DEEPSEEK_BASE_URL`.

Save a machine-readable run:

```powershell
python src/rag_search.py "What mechanisms initiate plate tectonics?" `
  --json out/rag_plate_tectonics.json
```

## Larger knowledge graph

The checked-in graph contains 7,557 papers, 3,155 concept nodes, and 26,607
cleaned edges. To rebuild it from 80 stratified seed queries:

```powershell
python src/build_large_kg.py
```

Use the larger graph explicitly when desired:

```powershell
python src/final_search.py "earthquake" --kg data/kg_geoscience_large.json
python src/rag_search.py "What causes major earthquakes?" --retrieve-only `
  --kg data/kg_geoscience_large.json
python src/analyze_graph.py --kg data/kg_geoscience_large.json `
  --output out/graph_analysis_large.json
```

Acemap responses are cached under `.cache/acemap/` when a query has not been
seen before. The cache is ignored by Git.

## Evaluation and tests

```powershell
python -m unittest discover -s tests -v
python src/evaluate_retrieval.py
python src/evaluate_rag.py out/rag_live_test.json
```

Use `python src/evaluate_retrieval.py --annotate` to generate new two-pass
LLM-assisted relevance judgments. The saved qrels explicitly record that they
are not human expert annotations. See `evaluation/ANNOTATION_GUIDE.md`.

The reproduced comparison and its interpretation are summarized in
`RESULTS.md`. The strict evaluation does not support claiming a significant
ranking-accuracy improvement; the defensible contributions are graph reasoning,
broader cross-subfield discovery, and grounded answer generation.
