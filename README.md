# LLM Evaluation Harness — Score LLM/RAG Answers Before You Ship Them

A small, dependency-free evaluation harness for LLM and RAG answers. It
scores any responder against a reference dataset with four complementary
metrics, and produces a comparison report — the same loop used to decide
whether a prompt change, a new model, or a retrieval tweak actually helped.

## What it demonstrates

- Four metrics that catch different failure modes:
  - **Exact match** — normalised equality with the reference answer
  - **Token F1** — SQuAD-style token precision/recall against the reference
  - **Semantic similarity** — cosine similarity over embeddings (a local
    deterministic hashing embedding stands in for a hosted embedding model;
    the maths is identical)
  - **Faithfulness** — heuristic hallucination check: the fraction of the
    answer's content tokens actually supported by the retrieved context
- A built-in eval set of 8 question / context / reference triples about a
  fictional lakehouse platform
- Two local responders to compare, so the harness runs end-to-end with no
  API key: a **grounded** extractive responder (answers only from context)
  and a **weak baseline** (keyword echo + generic filler). Swap either for
  real model outputs and the metrics don't change
- A written report (`reports/eval_report.md`) with aggregate scores and
  per-question detail — the artefact a team reviews in a PR

## Tech stack

Python (standard library only for the demo) · optional OpenAI / Azure OpenAI
for wiring in live responders

## Architecture

```mermaid
flowchart LR
    DS[eval set<br/>question + context + reference] --> R{responders<br/>grounded vs baseline}
    R --> A[answers]
    A --> M[metrics<br/>EM · token F1 · semantic sim · faithfulness]
    DS --> M
    M --> REP[console table +<br/>reports/eval_report.md]
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # demo also runs with no installs (stdlib only)
```

## Run the demo

```bash
python demo.py
```

Sample output:

```
responder     exact_match      token_f1  semantic_sim  faithfulness
------------------------------------------------------------------
grounded            0.000         0.656         0.700         1.000
baseline            0.000         0.196         0.255         0.125
```

(Exact numbers come from the run; the grounded responder's faithfulness of
1.000 is the point — every content token it emits appears in the context,
while the baseline's unsupported filler scores near zero.)

## Project structure

```
evaluate.py   metrics, hashing embeddings, eval set, responders, harness
demo.py       CLI runner: aggregate table + report writer
.env.example  template for optional live-responder keys
```

## Skills demonstrated

LLM evaluation design · RAG quality measurement · hallucination /
faithfulness heuristics · embedding-based similarity · regression testing
for prompts and models · experiment reporting

*Author: Naresh Guda*
