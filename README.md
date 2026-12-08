# Study Assistant — Evaluated Local RAG Pipeline

A citation-grounded Retrieval-Augmented Generation (RAG) study assistant built in Python over local course material (`OS-Notes-final.pdf`, 102 pages).

Rather than tuning prompts by guesswork, every pipeline change—boilerplate cleaning, chunking, hybrid BM25 + dense retrieval, cross-encoder reranking, context expansion, dense-guarding, and abstention thresholds—was measured against a **48-question evaluation suite** tracking page-level retrieval, evidence-level key-fact coverage, latency, context size, and end-to-end LLM answer quality.

---

## Key Highlights

- **Multimodal PDF Ingestion:** Extracts native text via PyMuPDF (`fitz`) and caches Vision-Language Model (VLM) descriptions of diagrams in `.cache/vlm/` so diagram questions are searchable alongside prose.
- **Two-Layer Abstention (`100%` Correct Abstention, `2.78%` False Abstention):**
  - **Gate 1 (Cosine Threshold `MIN_SCORE = 0.62`):** Blocks off-topic queries locally with zero LLM calls and `0%` false abstentions on answerable OS questions.
  - **Gate 2 (Three-Outcome Grounded Prompt):** Handles OS-adjacent traps absent from the notes (e.g., *Belady's anomaly*, *TCP congestion control*, *RAID 5*, *Docker cgroups*), distinguishes full vs. partial support, and outputs strict single-page citations (`[file, p.X]`).
- **Evidence-Level & End-to-End Evaluation:** Goes beyond coarse page-level `Hit@k` by measuring `FactRecall@k`, `FullCoverage@k`, `PoolRecall`, `CitationHit`, `FalseAbstention`, `CorrectAbstention`, context character budgets, and warm-up-excluded CPU latency.
- **Documented Negative Results:** Explicitly benchmarks approaches that *underperformed* or traded off precision (sentence-aware packing, un-reranked hybrid search, and neighbor expansion vs. an equal-budget top-8 control).

---

## Pipeline Architecture

```text
PDF (OS-Notes-final.pdf)
  │
  ▼
pdf_loader.py ──► Native text (PyMuPDF) + cached VLM diagram descriptions (.cache/vlm/)
  │
  ▼
cleaning.py + boilerplate.txt ──► Strips 30-page professor footer, watermarks, 4 unit syllabi
  │
  ▼
chunker.py (strategy="clean") ──► Fixed-window chunks, deterministic IDs (<file>::p<page>::<type>::<idx>)
  │
  ▼
store.py (ChromaDB) ──► Persistent HNSW cosine index with BAAI/bge-small-en-v1.5 (normalized)
  │
  ├──► [Gate 1] top_dense < 0.62 ──► Abstain locally ("Not found in your material.")
  │
  ▼
rerank.py (Cross-Encoder) ──► Re-scores top-20 candidates (bge-reranker-base or MiniLM-L-6-v2)
  │
  ▼
Dense Guard (top-5 reranked ∪ top-2 dense) + context.py (optional ±1 neighbor expansion, 6,000 char cap)
  │
  ▼
rag.py + llm.py (Gemini API) ──► Three-outcome prompt, single-page citation parsing, Cited vs. Retrieved split
```

---

## Project Structure

```text
study-assistant/
├── data/
│   └── OS-Notes-final.pdf       # Source Operating Systems notes (102 pages)
├── .cache/
│   ├── vlm/                     # Cached VLM diagram descriptions
│   └── answers/                 # Cached Gemini responses keyed by (PROMPT_VERSION, question, context)
├── .chroma/                     # Persistent ChromaDB vector store
├── results/                     # Timestamped JSON evaluation reports for --compare diffs
├── pdf_loader.py                # Native text + VLM diagram routing
├── cleaning.py                  # Repeated n-gram boilerplate detector & regex cleaner
├── boilerplate.txt              # Human-verified boilerplate strings (footer, watermark, 4 unit syllabi)
├── chunker.py                   # Chunking strategies: fixed, clean, clean_sentence
├── store.py                     # ChromaDB indexing & dense search (BAAI/bge-small-en-v1.5)
├── hybrid.py                    # In-memory dense + rank-bm25 (BM25Okapi) with Reciprocal Rank Fusion
├── rerank.py                    # Lazily loaded CrossEncoder singleton (BGE / MiniLM)
├── context.py                   # Neighbor-chunk expansion (window=1, cross-page stitching, max_chars=6000)
├── llm.py                       # Gemini API client with retry/backoff
├── rag.py                       # End-to-end study assistant CLI
├── eval_set.json                # 48-question benchmark (36 answerable, 12 unanswerable)
├── eval.py                      # Retrieval, key-fact coverage, latency, threshold sweep & --compare CLI
└── answer_eval.py               # End-to-end LLM answer evaluator with caching & --compare CLI
```

---

## Setup & Installation

### 1. Environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install pymupdf chromadb sentence-transformers rank-bm25 google-genai numpy torch
```

### 2. Environment Variables
Set your Gemini API key (and optionally disable Hugging Face Xet on Windows if large model downloads stall):
```powershell
$env:GEMINI_API_KEY = "your_api_key_here"
$env:HF_HUB_DISABLE_XET = "1"
```

### 3. Build the Index
```powershell
# (Optional) Inspect repeated boilerplate phrases across pages
python cleaning.py data\OS-Notes-final.pdf

# Build the cleaned ChromaDB collection
python store.py build data\OS-Notes-final.pdf clean --strategy clean
```

---

## Usage

### Ask Questions (`rag.py`)
```powershell
# Default pipeline (clean collection, dense + rerank pool=20 + dense-guard=2 + expand)
python rag.py "What are the necessary conditions for deadlock?"

# Customize retrieval flags
python rag.py "What is the difference between a process and a thread?" --mode dense --pool 20 --dense-guard 2
python rag.py "What is a PCB?" --no-rerank --no-expand
```

### Run Retrieval Evaluation (`eval.py` — 0 API calls)
```powershell
# Evaluate dense, hybrid, reranked, or expanded configurations
python eval.py eval_set.json --collection clean --mode dense
python eval.py eval_set.json --collection clean --mode hybrid
python eval.py eval_set.json --collection clean --mode dense --rerank --pool 20 --expand
python eval.py eval_set.json --collection clean --mode dense --rerank --pool 20 --reranker cross-encoder/ms-marco-MiniLM-L-6-v2

# Side-by-side metric & per-question diff
python eval.py --compare results\clean_dense_<ts>.json results\clean_dense_rerank20_<ts>.json
```

### Run End-to-End Answer Evaluation (`answer_eval.py`)
```powershell
python answer_eval.py eval_set.json --config rerank_expand --dense-guard 0
python answer_eval.py eval_set.json --config guard2_expand --dense-guard 2
python answer_eval.py --compare results\answers_rerank_expand_<ts>.json results\answers_guard2_expand_<ts>.json
```

---

## Evaluation Benchmark (`eval_set.json`)

The benchmark contains **48 questions** verified against `OS-Notes-final.pdf`, each labeled with `gold_pages`, a `reference_answer`, and multi-alternative normalized `key_facts` (e.g. `[["no preemption", "no-preemptive", "non-preemptive"]]`):

| Category | Count | Type | Purpose |
|---|---:|---|---|
| `definition` | 8 | Answerable | Direct concept definitions (deadlock, system call, thrashing, spooling, etc.) |
| `multi_part` | 6 | Answerable | Multi-item lists split across chunks (Coffman conditions, multithreading benefits, etc.) |
| `algorithm` | 6 | Answerable | Step-by-step OS procedures (Banker's Safety, page fault handling, Second-Chance, DMA) |
| `comparison` | 4 | Answerable | Tables & contrasts (Process vs. Thread, fragmentation, SCAN/C-SCAN/LOOK, interrupt vs. polling) |
| `diagram` | 4 | Answerable | Visual questions answered via VLM diagram captions (TLB, process states, storage hierarchy) |
| `exact_term` | 4 | Answerable | Acronyms & technical names (`SYSGEN`, `PCB`, `PTBR/PRLR`, `CLV/CAV`) |
| `paraphrased` | 4 | Answerable | Student-style phrasing with low word overlap (*deadlock*, *context switch*, *Trojan Horse*, *dynamic loading*) |
| `out_of_scope` | 8 | Unanswerable | Completely unrelated topics (baking, sports, travel, astronomy) — tests Gate 1 |
| `os_adjacent_absent` | 4 | Unanswerable | Real OS topics missing from the notes (*TCP congestion*, *Belady's anomaly*, *RAID 5*, *Docker cgroups*) — tests Gate 2 |

> **Why key-fact coverage matters:** On the baseline `naive` run, page-level `Hit@5` was `96.4%`, while evidence-level `FullCov@5` was only `82.1%`—masking 4 questions where rank #1 landed on the right page but missed trailing list items or the formal definition.

---

## Experimental Results (48-Question Benchmark)

*Hardware note: All latency numbers were measured on CPU-only PyTorch (`torch.cuda.is_available() == False`). Reranked timings exclude query #1 warm-up.*

### 1. Chunking, Retrieval & Reranking Ablation

| Configuration | Hit@1 | Hit@5 | Hit@10 | MRR | FullCov@3 | FullCov@5 | FullCov@10 | Avg Sec/Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive` (dense) | 80.56% | 94.44% | 94.44% | 0.8634 | 66.67% | 77.78% | 91.67% | ~0.07s |
| `clean` (dense) | 83.33% | 94.44% | 97.22% | 0.8804 | 69.44% | 80.56% | 88.89% | ~0.07s |
| `clean_sentence` (dense) | 77.78% | 91.67% | 94.44% | 0.8384 | 69.44% | 77.78% | 86.11% | ~0.07s |
| `clean` (hybrid BM25 + RRF) | 77.78% | **97.22%** | 97.22% | 0.8537 | 66.67% | 83.33% | 86.11% | 0.069s |
| `clean` + dense + `bge-reranker-base` (pool=15) | 86.11% | 94.44% | 97.22% | 0.8993 | 75.00% | 83.33% | 94.44% | 4.72s |
| `clean` + dense + `bge-reranker-base` (pool=20) | 86.11% | 94.44% | 97.22% | 0.8979 | 75.00% | 83.33% | **97.22%** | 3.30s |
| `clean` + dense + `bge-reranker-base` (pool=30) | 86.11% | 94.44% | 97.22% | 0.9074 | **77.78%** | **86.11%** | 94.44% | 6.59s |
| `clean` + hybrid + `bge-reranker-base` (pool=30) | 83.33% | 94.44% | **100.00%** | 0.8885 | 75.00% | 83.33% | **97.22%** | *6.6s†* |
| **`clean` + dense + `ms-marco-MiniLM-L-6-v2` (pool=20)** | **88.89%** | 94.44% | 97.22% | **0.9155** | **77.78%** | 83.33% | **97.22%** | **0.47s** |

*†Hybrid+rerank30 shares the same 30-pair BGE forward pass as dense+rerank30; its raw logged average (`15.0s`) included cold model load before warm-up exclusion was added in Step 11.*

### 2. Equal-Budget Control: Neighbor Expansion vs. Plain Top-8

Adding neighbor chunks raises coverage trivially by increasing prompt length, so expansion was tested against plain unexpanded `top-8` at the **same ~5,700-character budget** (`clean`, `dense`, `bge-reranker-base`, `pool=20`):

| Context Strategy | Avg Chars | FactRecall | FullCov |
|---|---:|---:|---:|
| Plain unexpanded top-5 | 3,568 | 92.13% | 83.33% |
| Expanded top-5 (`window=1`, `max_chars=6000`) | 5,701 | 94.21% | 88.89% |
| **Plain unexpanded top-8 (equal-budget control)** | **5,696** | **96.53%** | **94.44%** |

### 3. End-to-End LLM Answer Evaluation (`answer_eval.py`)

Evaluated across all 48 questions (`prompt=v2`, `clean`, `dense`, `bge-reranker-base` `pool=20`, `expand=True`, `MIN_SCORE = 0.62`):

| Metric | `rerank_expand` (`dense_guard=0`) | `guard2_expand` (`dense_guard=2`) | Diff |
|---|---:|---:|---:|
| **AnsFactRecall** | 83.10% | **88.19%** | **+5.09%** |
| **AnsFullCoverage** *(strict substring lower bound)* | 69.44% | **75.00%** | **+5.56%** |
| **CitationHit** *(cited page ∈ gold_pages)* | 91.67% | **97.22%** (35/36) | **+5.55%** |
| **FalseAbstention** *(lower is better)* | 8.33% (3 Qs) | **2.78%** (1 Q) | **-5.55%** |
| **CorrectAbstention** *(unanswerable)* | **100.00%** (12/12) | **100.00%** (12/12) | +0.00% |
| **API Calls Used** *(via `.cache/answers/`)* | 40 (0 cached) | **14** (26 cached) | -26 calls |

> **Manual inspection of `AnsFullCoverage`:** Substring matching on LLM answers undercounts valid paraphrases (e.g., Gemini writing *"one big CPU-bound process"* misses the literal substring `"one big process"`). Inspecting all 9 flagged answers in `guard2_expand` confirmed **8 were accurate paraphrased answers citing the exact gold page**, leaving **1 true failure** (`id=46`, Context Switch).

---

## Key Engineering Lessons & Honest Negative Results

1. **Boilerplate Removal (`clean`) Fixed Specific Real Failures:** Stripping the UNIT-III syllabus from Page 45 fixed Q1 (*"What is a deadlock?"*), bringing the entire `definition` category to `100%` across all metrics, and removing the 30-page professor footer made Q21 (*Process vs. Thread*, p. 32) retrievable. A single `FullCov@10` regression vs. `naive` (`91.67% → 88.89%`) was traced to a 36-char fixed-window shift on Page 28 (Q11), not deleted content.
2. **Sentence-Aware Packing (`clean_sentence`) Was a Negative Result:** Greedy sentence packing under `chunk_size=800` / `overlap=150` created shorter chunks, silently dropped overlap to `0` whenever a trailing sentence exceeded 150 chars, and re-sliced lists (breaking Q14 and Q15), lowering `MRR` (`0.8804 → 0.8384`) and `FullCov@5` (`80.56% → 77.78%`).
3. **Un-Reranked Hybrid Search Hurt Top-1 Precision:** Because `bge-small-en-v1.5` already achieved `100%` `Hit@1` on `exact_term` acronyms, BM25 had little to fix there while injecting lexical noise on natural paraphrases (`Hit@1` `-5.55%`, `MRR` `-0.0267`). Hybrid's real value is **Stage-1 pool recall**: `hybrid + rerank30` achieved `100%` `PoolHit` and was the only configuration to retrieve Q46 (*Context Switch*).
4. **Equal-Budget Controls Catch Illusionary Gains:** Neighbor expansion appeared to lift `FullCov` from `83.3% → 91.7%`, but at the exact same ~5,700-character budget, plain unexpanded `top-8` beat expansion (`94.44%` vs. `88.89%`) with simpler code.
5. **Rerankers Can Demote Lists — Solved by `--dense-guard 2`:** `bge-reranker-base` demoted Q11 (*Multithreading benefits*) from rank 1 to 6, causing a live false abstention (`Not found in your material` despite `top_score = 0.8255`). Unioning `reranked top-5 ∪ dense top-2` (and ensuring core hits take priority over neighbors in `max_chars`) eliminated both reranker-induced false abstentions (Q11, Q45) with zero regressions.
6. **Smaller Cross-Encoder Won on Both Speed and Quality:** On CPU, `cross-encoder/ms-marco-MiniLM-L-6-v2` (22M params) ran **7× faster** than `bge-reranker-base` (278M params) — `0.47s/query` vs. `3.30s/query` — while reaching higher `Hit@1` (`88.89%`) and `MRR` (`0.9155`).
7. **Abstention Thresholds Overfit Easy Benchmarks:** On the initial 40-question set, `MIN_SCORE = 0.72` achieved a deceptive `100%` balanced accuracy with a razor-thin `0.0185` margin above *Belady's anomaly* (`0.7080`). Adding 8 harder queries revealed `0.72` wrongly blocked **`22.2%`** of valid questions. Keeping **`MIN_SCORE = 0.62`** blocks `100%` of pure out-of-scope queries locally (`0%` false abstentions) and delegates the `0.62–0.71` OS-adjacent zone to Gemini.

---

## Known Limitations & Roadmap

- **Dev/Test Split Hygiene:** All ablations above were evaluated on the same 48-question set. Before final reporting, the benchmark will be split into held-out dev/test sets (or expanded with fresh unseen questions) to prevent selection bias.
- **Single-Question Variance:** With 36 answerable questions, each question equals `2.78` percentage points—small single-question deltas are treated as directional signals rather than statistical proof.
- **Planned Next Steps:**
  - [ ] Switch default deployment reranker to `ms-marco-MiniLM-L-6-v2` + plain `top-8` (or `top-5 + dense-guard 2`) after final verification.
  - [ ] Add grounded quiz / flashcard generation from retrieved chunks.
  - [ ] Build interactive web UI (Streamlit / Gradio) and deploy to Hugging Face Spaces (CPU).
  - [ ] Run classmate testing and log real student queries.