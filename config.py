"""
Central configuration for the RAG Evaluation Lab.

Keeping every knob in one place makes the ablation studies later trivial:
an experiment is just "change one value here (or override it) and re-run".
"""
from pathlib import Path

# --- Paths ---------------------------------------------------------------
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"            # cached corpus, embeddings, indexes (gitignored)
RESULTS_DIR = ROOT / "results"      # benchmark tables + charts (committed)
DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# --- Corpus --------------------------------------------------------------
# rag-mini-wikipedia ships a passage corpus AND a ground-truth Q&A set,
# which is exactly what we need to *measure* retrieval + answer quality.
CORPUS_DATASET = "rag-datasets/rag-mini-wikipedia"
CORPUS_CONFIG_PASSAGES = "text-corpus"
CORPUS_CONFIG_QA = "question-answer"

# --- Chunking ------------------------------------------------------------
# The passages are already fairly short; we still chunk so the same code path
# works on arbitrary documents later. Sizes are in *words* for simplicity.
CHUNK_SIZE = 120        # target words per chunk
CHUNK_OVERLAP = 20      # words shared between neighbouring chunks

# --- Embeddings ----------------------------------------------------------
# all-MiniLM-L6-v2: 22M params, 384-dim, ~80MB, strong quality-for-size,
# fast on CPU. The workhorse of local RAG.
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_BATCH_SIZE = 64

# --- Generation ----------------------------------------------------------
# flan-t5 is instruction-tuned and good at *grounded* answering (using only
# the provided context). We use -small because this project targets modest
# CPUs (a 2017 ultrabook during development); -base/-large improve answer
# quality if you have the compute. Retrieval metrics are generator-independent,
# so the headline retrieval results don't depend on this choice.
GEN_MODEL = "google/flan-t5-small"
GEN_MAX_NEW_TOKENS = 48

# --- Retrieval defaults --------------------------------------------------
TOP_K = 5               # chunks passed to the generator
HYBRID_ALPHA = 0.5      # weight of dense vs BM25 in hybrid retrieval (0=BM25, 1=dense)
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_CANDIDATES = 20  # how many to fetch before reranking down to TOP_K
