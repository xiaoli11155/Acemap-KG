# Relevance annotation guide

The saved qrels are AI-assisted annotations, not human expert labels.

## Retrieval relevance grades

- **3, highly relevant:** the paper directly studies the query topic as a
  central subject.
- **2, relevant:** the paper substantively addresses the topic, but it is not
  the sole central subject.
- **1, marginal/background:** only broad context or a weak indirect connection.
- **0, irrelevant:** no substantive connection, including accidental lexical
  overlap.

Grades 2 and 3 count as relevant for binary metrics. Judging is based on title,
abstract, and Acemap concepts. Paper quality, citation count, and publication
year must not affect topical relevance.

The candidate pool is the deduplicated union of the top ten results from the
baseline, pilot one-hop KG, and final PPR systems. System provenance is hidden
during annotation.

## Recommended human review

Review all pass disagreements first, then a random sample of agreements. Change
`final_grade` only when justified by the title and abstract, and record the
reviewer's identity and rationale in a separate audit log. If two humans label
the pool independently, report weighted Cohen's kappa before adjudication.
