"""Evaluation step 1a: is the RIGHT file found by the search? (no chat model, only embeddings + Milvus)

For each test question we know which file holds the answer. We search the top 10 chunks and look
at the RANK of the first chunk from that file:
  rank 1   = perfect          rank 2–3 = Qwen still sees it (TOP_K = 3)
  rank 4–10 = found, but Qwen never sees it (a reranker could rescue it)
  not found = search problem (hybrid search / better chunk text could fix it)

Metrics:
  Hit@3  = share of questions where the right file is in the top 3  (what Qwen gets today)
  Hit@10 = share where it's in the top 10                            (what a reranker could reach)
  MRR    = mean of 1/rank (1.0 = always first; 0.5 = on average second)

Run: python eval_retrieval.py            (after: python ingest.py)
     python eval_retrieval.py -v         (also show the top 3 results per question)
"""
import sys

import rag

K = 10                         # how deep we look
SHOWN = rag.TOP_K              # what Qwen actually gets (3)

# (question, part of the file name that holds the answer)
# Add your own: one line per question. Use real questions you'd ask the bot.
CASES = [
    ("What is my PAN number?",                         "PAN"),
    ("What is the name on my PAN card?",               "PAN"),
    ("What is the father's name on the PAN card?",     "PAN"),
    ("How much did I pay the advocate for the flat?",  "flat calculation"),
    ("What is the bank loan amount for the flat?",     "flat calculation"),
    ("How much did I pay for the interior design?",    "flat calculation"),
    ("How far did I run on 2026-10-30?",               "Running Log"),
    ("What was my weight in September?",               "Running Log"),
    ("What was my weight",               "Running Log"),
    # Fill in with your own files (part of the file name is enough):
    # ("What is my date of birth on the birth certificate?", "birth"),
    # ("What marks did I get in maths?",                     "marksheet"),
]


def rank_of(chunks, expected):
    """1-based position of the first chunk whose file name contains `expected` (None if absent)."""
    e = expected.lower()
    for i, c in enumerate(chunks, 1):
        if e in (c["source"] or "").lower():
            return i
    return None


def label(rank):
    if rank is None:
        return "❌ not in top 10"
    if rank == 1:
        return "✅ rank 1"
    if rank <= SHOWN:
        return f"🟡 rank {rank}"
    return f"🟠 rank {rank} (Qwen doesn't see it)"


def main():
    verbose = "-v" in sys.argv
    ranks = []
    for q, expected in CASES:
        chunks = rag.search(q, k=K)
        r = rank_of(chunks, expected)
        ranks.append(r)
        print(f"{label(r):<34} {q}   → expects '{expected}'")
        if verbose or (r is None or r > SHOWN):
            for i, c in enumerate(chunks[:SHOWN], 1):
                print(f"      {i}. {c['score']:.3f}  {c['source']} ({c['location']})")

    n = len(ranks)
    hit_shown = sum(r is not None and r <= SHOWN for r in ranks) / n
    hit_k = sum(r is not None for r in ranks) / n
    mrr = sum(1 / r for r in ranks if r) / n
    print(f"\nHit@{SHOWN}: {hit_shown:.0%}   Hit@{K}: {hit_k:.0%}   MRR: {mrr:.2f}   ({n} questions)")
    if hit_k > hit_shown:
        print(f"→ {hit_k - hit_shown:.0%} of answers are found but ranked too low: reranking would help.")
    if hit_k < 1:
        print(f"→ {1 - hit_k:.0%} are not found at all: hybrid search / clearer chunk headers would help.")


if __name__ == "__main__":
    main()