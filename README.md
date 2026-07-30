# 🔎 RAG Evaluation Lab

![Python](https://img.shields.io/badge/python-3.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Runs on](https://img.shields.io/badge/hardware-CPU--only-lightgrey)

A local, CPU-only **retrieval-augmented generation** system built *alongside* a
rigorous **evaluation harness** that benchmarks four retrieval strategies —
BM25, dense embeddings, hybrid, and cross-encoder reranking — on ground-truth
question–answer data.

Most RAG projects stop at "it answers questions." This one asks the harder,
more interesting question: **which design choices actually make retrieval
better, and by how much?** — and answers it with numbers, charts, and an
ablation study.

> **Headline result:** on 200 factoid Wikipedia questions, **hybrid retrieval
> (dense + BM25) lifts hit@5 from 0.615 (dense alone) to 0.660** — a **+7.3%
> relative** gain — while **cross-encoder reranking gives the best ranking
> (MRR 0.607)** at ~20× the latency. Notably, **dense embeddings alone lose to
> classic BM25**, a reminder that "add a vector DB" is not automatically better.

---

## Why this project

Retrieval quality is the single biggest lever on RAG answer quality, yet it's
usually left unmeasured. This repo treats retrieval as an experiment:

- **Ground-truth evaluation** on the [`rag-mini-wikipedia`](https://huggingface.co/datasets/rag-datasets/rag-mini-wikipedia)
  Q&A set — no vibes, just metrics.
- **Four retrieval strategies** behind one clean interface, so they compete on
  equal footing.
- **Standard metrics**: `hit@k` and MRR for retrieval; Exact-Match and token-F1
  (SQuAD-style) for answers; plus latency.
- **Runs anywhere**: pure CPU, no GPU, no API keys, no external services.
  Vector search is a transparent NumPy matmul, not a black-box library.

## Architecture

```
question ─► [ retriever ] ─► top-k chunks ─► [ generator ] ─► grounded answer
                 ▲                                  ▲
      bm25 / dense / hybrid / rerank         flan-t5 (local, CPU)
```

Every stage is a small, single-responsibility module:

| Module | Responsibility |
|---|---|
| `src/ingest.py` | Load + cache the corpus and ground-truth Q&A |
| `src/chunking.py` | Split documents into overlapping word-windows |
| `src/embeddings.py` | Encode text with `all-MiniLM-L6-v2` (cached) |
| `src/vectorstore.py` | Dense similarity search (NumPy cosine) |
| `src/retrievers.py` | BM25 · Dense · Hybrid · Rerank — one interface |
| `src/generate.py` | Grounded answer generation with `flan-t5` |
| `src/pipeline.py` | Retrieve → generate, end to end |
| `eval/metrics.py` | hit@k, MRR, EM, F1 |
| `eval/run_eval.py` | Run the full benchmark → tables + charts |
| `app/demo.py` | Streamlit demo with live strategy switching |

## The four retrieval strategies

1. **BM25** — classic lexical scoring. Strong when the question and answer
   share exact terms (names, numbers, rare words).
2. **Dense** — semantic search via sentence embeddings. Handles paraphrase and
   synonymy that BM25 misses.
3. **Hybrid** — min-max-normalized blend of the two (`alpha` weights dense vs
   BM25). Aims to capture both signals.
4. **Rerank** — retrieve many candidates, then re-score each with a
   cross-encoder that reads *(question, chunk)* jointly. The standard
   production pattern; most accurate, slowest.

## Results

Reproduce with `python -m eval.run_eval --limit 200 --answers-limit 50`.
Charts and CSVs are saved to `results/`. Environment: CPU-only Intel i5-8350U.

**Retrieval quality** — 200 factoid questions, k=5 (`hit@5`, MRR; higher is better):

| strategy | hit@5 | MRR | ms/query |
|---|---:|---:|---:|
| bm25   | 0.620 | 0.560 | **17** |
| dense  | 0.615 | 0.472 | 86 |
| **hybrid** | **0.660** | 0.575 | 74 |
| rerank | 0.645 | **0.607** | 1572 |

**Answer quality** — 50 questions, `flan-t5-small` generator (EM, token-F1; higher is better):

| strategy | EM | F1 | ms/query |
|---|---:|---:|---:|
| bm25   | 0.460 | 0.505 | 1105 |
| dense  | 0.480 | **0.527** | 631 |
| hybrid | 0.460 | 0.502 | 1439 |
| rerank | 0.460 | 0.517 | 2701 |

![retrieval hit@5](results/retrieval_hit.png)
![retrieval MRR](results/retrieval_mrr.png)

### Ablation & takeaways

**1. Combining signals beats either alone.** Hybrid retrieval (min-max-normalized
blend of dense + BM25) gives the best hit@5 (0.660), beating dense-only (0.615,
**+7.3%**) and BM25-only (0.620). Semantic and lexical matching catch *different*
questions, so blending them recovers answers neither finds alone.

**2. "Just use embeddings" is a trap on factoid text.** Dense retrieval with
`all-MiniLM-L6-v2` is the **weakest** strategy on MRR (0.472) and loses to a
20-line BM25 baseline. Wikipedia factoid questions hinge on exact entities
("Uruguay", "John Adams"), where lexical overlap is a strong signal that a small
embedding model blurs. A vector database is not a free win.

**3. Recall vs. ranking are different goals.** Hybrid wins **hit@5** (is the
answer *anywhere* in the top-5?) while reranking wins **MRR** (is it *at the
top*?). The cross-encoder reads (question, chunk) jointly, so it's excellent at
ordering — but at **~1.6 s/query (≈20× hybrid)**, you'd only pay that when the
top-1 result matters (e.g. feeding a single chunk to a small LLM).

**4. Retrieval gains don't automatically become answer gains.** Answer F1 is
nearly flat (**0.50–0.53 across all four retrievers**) even though their retrieval
quality differs by 15+ MRR points. Two reasons: `flan-t5-small` is the bottleneck
(it can't exploit better context), and ~half the questions are yes/no (where
retrieval precision matters less). This is *why the project scores retrieval and
answering separately* — a single end-to-end number would have hidden that the
retrieval improvements are real but the generator is where quality is lost. Swap
in a stronger generator and the retrieval gains should surface in answers too.

## Quickstart

```bash
python -m venv .venv
.\.venv\Scripts\activate          # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt

# Ask a single question end-to-end (first run downloads models + corpus)
python -m src.pipeline "Who wrote Hamlet?"

# Run the full benchmark (tables + charts land in ./results/)
python -m eval.run_eval --limit 100 --answers-limit 25

# Launch the interactive demo
streamlit run app/demo.py
```

## Tech stack

Python · sentence-transformers · transformers (flan-t5) · rank-bm25 ·
NumPy · scikit-learn · pandas · matplotlib · Streamlit. CPU-only.

## Limitations & honesty

- Retrieval labels use **answer-containment** as a proxy for relevance (no human
  judgements in the dataset). This is standard but imperfect and stated openly.
- `flan-t5-base` is a small generator; answer metrics reflect its ceiling, not
  the retrievers' — which is exactly why retrieval and answer quality are
  measured **separately**.
- Corpus is a few thousand passages, so a NumPy vector store is ideal; at
  millions of chunks you'd swap in FAISS/HNSW (the interface already isolates
  this).
