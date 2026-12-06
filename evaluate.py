"""LLM / RAG evaluation harness: metrics + two local responders.

Metrics (all local, no API keys):
- exact_match     normalised string equality with the reference answer
- token_f1        token-level F1 against the reference (SQuAD-style)
- semantic_sim    cosine similarity over deterministic hashing embeddings
                  (stands in for a hosted embedding model; same maths)
- faithfulness    heuristic: fraction of the answer's content tokens that
                  are supported by the retrieved context — unsupported
                  content is what hallucination looks like at token level

Responders under evaluation:
- "grounded"  extractive responder that answers only from the context
- "baseline"  weak responder: answers from the question's keywords with
              generic filler and frequent unsupported claims
Both are local stand-ins so the harness can be demonstrated end-to-end;
point `evaluate responders` at real model outputs and the metrics are
unchanged.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on",
    "for", "and", "or", "it", "its", "by", "with", "as", "at", "from",
    "what", "which", "how", "does", "do", "did", "can", "should",
}


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def content_tokens(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in STOPWORDS]


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def exact_match(answer: str, reference: str) -> float:
    norm = lambda s: " ".join(tokens(s))  # noqa: E731
    return 1.0 if norm(answer) == norm(reference) else 0.0


def token_f1(answer: str, reference: str) -> float:
    a, r = Counter(tokens(answer)), Counter(tokens(reference))
    if not a or not r:
        return 0.0
    overlap = sum((a & r).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(a.values())
    recall = overlap / sum(r.values())
    return 2 * precision * recall / (precision + recall)


def hashing_embedding(text: str, dim: int = 256) -> list[float]:
    """Deterministic bag-of-words hashing embedding (unit-normalised)."""
    vec = [0.0] * dim
    for tok in tokens(text):
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        vec[h % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def semantic_similarity(a: str, b: str) -> float:
    va, vb = hashing_embedding(a), hashing_embedding(b)
    return sum(x * y for x, y in zip(va, vb))


def faithfulness(answer: str, context: str) -> float:
    """Fraction of answer content tokens supported by the context."""
    ans = content_tokens(answer)
    if not ans:
        return 0.0
    ctx = set(tokens(context))
    supported = sum(1 for t in ans if t in ctx)
    return supported / len(ans)


METRICS = {
    "exact_match": lambda item, ans: exact_match(ans, item["reference"]),
    "token_f1": lambda item, ans: token_f1(ans, item["reference"]),
    "semantic_sim": lambda item, ans: semantic_similarity(ans, item["reference"]),
    "faithfulness": lambda item, ans: faithfulness(ans, item["context"]),
}


# --------------------------------------------------------------------------
# Eval dataset: question + retrieved context + reference answer
# --------------------------------------------------------------------------

EVAL_SET = [
    {
        "question": "How often are silver tables refreshed?",
        "context": "Silver tables in the lakehouse are refreshed every 4 hours "
                   "by the ingestion pipeline. Gold tables are rebuilt nightly.",
        "reference": "Silver tables are refreshed every 4 hours.",
    },
    {
        "question": "What is the retention period for raw bronze data?",
        "context": "Bronze zone data is retained for 90 days before archival "
                   "to cold storage. Silver and gold data are retained for 7 years.",
        "reference": "Raw bronze data is retained for 90 days.",
    },
    {
        "question": "Which tool is used for data quality checks?",
        "context": "Data quality checks are implemented with Great Expectations "
                   "and run at the silver layer gate before promotion to gold.",
        "reference": "Great Expectations is used for data quality checks.",
    },
    {
        "question": "How are late-arriving records handled?",
        "context": "Late-arriving records are merged into Delta tables using "
                   "MERGE on the business key, with a 7 day lookback window.",
        "reference": "Late-arriving records are merged with MERGE on the business key using a 7 day lookback window.",
    },
    {
        "question": "What format are gold tables stored in?",
        "context": "Gold tables are stored in Delta Lake format with Z-Ordering "
                   "on the most common filter columns.",
        "reference": "Gold tables are stored in Delta Lake format.",
    },
    {
        "question": "Who approves schema changes to gold tables?",
        "context": "Schema changes to gold tables require approval from the "
                   "data governance board and must be backwards compatible.",
        "reference": "The data governance board approves schema changes to gold tables.",
    },
    {
        "question": "What is the SLA for the nightly pipeline?",
        "context": "The nightly pipeline SLA is completion by 6 AM local time, "
                   "with paging alerts if the run exceeds 4 hours.",
        "reference": "The nightly pipeline SLA is completion by 6 AM local time.",
    },
    {
        "question": "How is access to the lakehouse controlled?",
        "context": "Access to the lakehouse is controlled through Unity Catalog "
                   "grants at catalog, schema and table level.",
        "reference": "Access is controlled through Unity Catalog grants.",
    },
]


# --------------------------------------------------------------------------
# Responders under evaluation (local stand-ins for real models)
# --------------------------------------------------------------------------

def grounded_responder(item: dict) -> str:
    """Extractive responder: returns the context sentence that best matches
    the question — a simple, faithful RAG-style baseline."""
    q_tokens = set(content_tokens(item["question"]))
    sentences = re.split(r"(?<=[.!?])\s+", item["context"])
    best, best_score = "", -1
    for s in sentences:
        score = len(q_tokens & set(content_tokens(s)))
        if score > best_score:
            best, best_score = s, score
    return best.strip()


WEAK_FILLER = ("Based on general best practice, this is typically handled "
               "in a standard way across most organisations and platforms.")


def baseline_responder(item: dict) -> str:
    """Weak responder: keyword echo + generic filler; often unsupported."""
    kws = content_tokens(item["question"])[:3]
    if not kws:
        return WEAK_FILLER
    return f"Regarding {' '.join(kws)}: {WEAK_FILLER}"


RESPONDERS = {"grounded": grounded_responder, "baseline": baseline_responder}


# --------------------------------------------------------------------------
# Harness
# --------------------------------------------------------------------------

def run_evaluation(eval_set=EVAL_SET, responders=RESPONDERS) -> dict:
    """Score every responder on every item; return per-item + aggregate."""
    results = {}
    for name, fn in responders.items():
        per_item = []
        for item in eval_set:
            ans = fn(item)
            scores = {m: round(f(item, ans), 4) for m, f in METRICS.items()}
            per_item.append({"question": item["question"], "answer": ans, **scores})
        agg = {m: round(sum(i[m] for i in per_item) / len(per_item), 4)
               for m in METRICS}
        results[name] = {"per_item": per_item, "aggregate": agg}
    return results


def render_report(results: dict) -> str:
    lines = ["# LLM Evaluation Report", ""]
    lines.append("| Responder | " + " | ".join(METRICS) + " |")
    lines.append("|" + "---|" * (len(METRICS) + 1))
    for name, res in results.items():
        row = " | ".join(f"{res['aggregate'][m]:.3f}" for m in METRICS)
        lines.append(f"| {name} | {row} |")
    lines.append("")
    for name, res in results.items():
        lines.append(f"## {name} — per-question detail")
        for i in res["per_item"]:
            lines.append(
                f"- Q: {i['question']}  \n"
                f"  A: {i['answer']}  \n"
                f"  EM={i['exact_match']:.2f} F1={i['token_f1']:.2f} "
                f"Sim={i['semantic_sim']:.2f} Faith={i['faithfulness']:.2f}")
        lines.append("")
    return "\n".join(lines)
