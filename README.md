# Interactive Transformer Attention Visualizer

An interactive web application and Python analysis toolkit for inspecting how `bert-base-uncased` (12 layers × 12 heads, 768 hidden dimensions) distributes self-attention across WordPiece tokens and shifts contextual word representations across layers.

**Research question:** Across controlled linguistic probes (coreference, negation, polysemy, syntax, long-distance dependencies, and contextual meaning), how consistently do `bert-base-uncased`'s attention weights and hidden-state embeddings reflect linguistic structure—and where do raw attention weights fail to match naive linguistic expectations?

---

## Features by Tab

- **Single Sentence** ([frontend/src/App.tsx](frontend/src/App.tsx)):
  - Enter any sentence (up to 64 WordPiece tokens) and cache its full `(12 × 12 × seq_len × seq_len)` tensor client-side via `POST /api/attention/all`.
  - Switch between Layer `0–11` (0-indexed), Head `0–11` or `Mean of all heads`, and `From-Scratch` vs. `Hugging Face` sources.
  - Colorblind-safe Viridis attention heatmap (`Rows attend to Columns`), hover tooltip with exact weights, clickable row highlighting, and `"Hide [CLS]/[SEP]"` renormalization.
  - Explicit handling of `[CLS]`, `[SEP]`, and WordPiece `##` subword tokens.
- **Head Sweep** (inside **Single Sentence**, [frontend/src/components/HeadSweepPanel.tsx](frontend/src/components/HeadSweepPanel.tsx)):
  - Select a query token and 1 or 2 target tokens (excluding `[CLS]`/`[SEP]`).
  - Displays three 12×12 layer-by-head grids (Target 1, Target 2, and `Target 1 − Target 2` diverging difference), the 144-head baseline `mean ± std`, and clickable top-head chips that jump the main heatmap directly to that `(layer, head)`.
- **Compare** ([frontend/src/components/CompareView.tsx](frontend/src/components/CompareView.tsx)):
  - Side-by-side heatmaps (stacked on narrow screens) sharing one set of layer, head, source, and `[CLS]`/`[SEP]` controls.
  - Shows a diverging blue–white–orange `Difference (B − A)` heatmap when token counts match, or an explicit mismatch notice when they differ.
  - Synchronized **Row Focus** bar chart comparing a selected query token's attention profile between Sentence A and Sentence B.
- **Embeddings** ([frontend/src/components/EmbeddingsView.tsx](frontend/src/components/EmbeddingsView.tsx)):
  - Compare a target word across `2–8` sentences and layers `0–12` (`0` = input embeddings, `1–12` = encoder layers).
  - Displays a pairwise cosine similarity matrix, a layer-by-layer (`0–12`) similarity line chart, and a from-scratch 2D PCA scatter plot (via `torch.linalg.svd`, shown when `≥ 3` sentences are supplied).
  - Averages multi-subword targets automatically and reports an explicit note/error for missing or repeated words.
- **Phenomena** ([frontend/src/components/PhenomenaView.tsx](frontend/src/components/PhenomenaView.tsx)):
  - 19 curated presets across 6 categories (`Coreference`, `Negation`, `Polysemy`, `Syntax`, `Long-Distance Dependencies`, `Contextual Meaning`). Clicking any preset loads its sentence(s) into the suggested view and displays a `"What to look for"` guide.
- **Interpretation Caveat Banner** ([frontend/src/components/CaveatBanner.tsx](frontend/src/components/CaveatBanner.tsx)):
  - Shown across every view to remind users that attention weights reflect possible routes of information flow, not proof of understanding or causal explanation.

---

## Architecture Overview

### Backend (`backend/`)
- [backend/attention.py](backend/attention.py) — Loads `bert-base-uncased` with `output_attentions=True` and `attn_implementation="eager"` (checking local cache first) and classifies `[CLS]`, `[SEP]`, and `##` subword tokens.
- [backend/scratch_attention.py](backend/scratch_attention.py) — From-scratch PyTorch implementation of scaled dot-product attention, head splitting (`768 → 12 × 64`), and forward-hook verification against Hugging Face.
- [backend/embeddings.py](backend/embeddings.py) — WordPiece offset alignment, subword vector averaging, pairwise cosine similarity across layers `0–12`, and `torch.linalg.svd`-based 2D PCA.
- [backend/sweep.py](backend/sweep.py) — All-144-head sweep after `[CLS]`/`[SEP]` exclusion and row renormalization, plus baseline `mean`/`std` and top-10 heads.
- [backend/presets.py](backend/presets.py) — Curated linguistic presets and study probe definitions.
- [backend/main.py](backend/main.py) — FastAPI application loading BERT once in `lifespan`, CORS for `localhost:5173` and `localhost:3000`, Pydantic v2 input validation, and JSON endpoints.

### Frontend (`frontend/src/`)
- [frontend/src/api.ts](frontend/src/api.ts) — Typed API client (`API_BASE_URL` from `VITE_API_BASE_URL`, default `http://localhost:8000`).
- [frontend/src/utils/attention.ts](frontend/src/utils/attention.ts) — Viridis & diverging color scales, client-side head extraction/averaging, `[CLS]`/`[SEP]` row renormalization, and matrix difference helpers.
- [frontend/src/components/](frontend/src/components/) — `SentenceInput`, `Controls`, `Legend`, `Heatmap`, `RowFocusChart`, `CompareView`, `EmbeddingsView`, `SimilarityMatrix`, `LayerSimilarityChart`, `PcaScatterPlot`, `HeadSweepPanel`, `PhenomenaView`, and `CaveatBanner`.

### Data Flow

```mermaid
flowchart LR
  UI["React UI (Vite :5173)"] -->|"POST /api/attention/all"| API["FastAPI (:8000)"]
  UI -->|"POST /api/sweep"| API
  UI -->|"POST /api/embeddings"| API
  UI -->|"GET /api/presets"| API
  API -->|"Loaded once at startup"| BERT["bert-base-uncased (CPU)"]
  API -->|"source = scratch"| Scratch["scaled_dot_product_attention"]
  API -->|"source = huggingface"| HF["BertSelfAttention (eager)"]
  UI -->|"Layer / Head / Hide CLS-SEP (cached)"| Cache["Client Tensor State"]
```

---

## From-Scratch Attention & Verification

In [backend/scratch_attention.py](backend/scratch_attention.py), `scaled_dot_product_attention(Q, K, V, mask=None)` implements scaled dot-product attention manually with `torch.matmul`, scalar division by $\sqrt{d_k}$, and `torch.softmax` (without `F.scaled_dot_product_attention` or `nn.MultiheadAttention`):

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

For each encoder layer $l \in \{0, \dots, 11\}$:
1. Extract the real hidden states entering layer $l$ (`outputs.hidden_states[l]`, shape `(1, seq_len, 768)`).
2. Project through BERT's learned `query`, `key`, and `value` linear layers in `model.encoder.layer[l].attention.self`.
3. Split the 768-dimensional vectors into 12 heads of dimension $d_k = 64$ (`768 = 12 × 64`) and run `scaled_dot_product_attention` independently on each head.
4. Verify with `torch.allclose(..., atol=1e-5)` across all 12 layers × 12 heads against both Hugging Face's `outputs.attentions` and the raw per-head context outputs (weighted sums of $V$) captured via forward hooks on `BertSelfAttention`.

Step-by-step walkthrough for Layer 5, Head 3:
```bash
.venv/bin/python scripts/demo_scratch_attention.py
```

---

## Setup & Running on macOS

**Prerequisites:** Python `3.13` (or `>=3.10` with PyTorch wheel support) and Node.js (`v26.13.0` used during development; `>=20` recommended for Vite + native TS tests).

### 1. Python Backend Setup
```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
```
*(First run downloads `bert-base-uncased` (~440 MB) into `~/.cache/huggingface/hub`; subsequent runs load from local cache.)*

### 2. Frontend Setup
```bash
cd frontend
npm install
cd ..
```

### 3. Run Backend and Frontend (Two Terminals)
**Terminal 1 — FastAPI backend (`http://localhost:8000`):**
```bash
.venv/bin/uvicorn backend.main:app --reload
```

**Terminal 2 — Vite React dev server (`http://localhost:5173`):**
```bash
cd frontend
npm run dev
```

Optional: override the backend URL in `frontend/.env.local`:
```bash
VITE_API_BASE_URL=http://localhost:8000
```

### 4. Run All Tests, Linter, and Build
```bash
# Backend pytest suite (Stages 1, 2, 3, 6, 7)
.venv/bin/pytest -v

# Frontend utility unit tests (node:test)
npm --prefix frontend test

# Frontend lint and production TypeScript + Vite build
npm --prefix frontend run lint
npm --prefix frontend run build
```

### 5. Re-run the Phenomena Study Script
```bash
.venv/bin/python scripts/run_phenomena_study.py
```
Outputs raw measurements to [docs/findings_raw.json](docs/findings_raw.json) and [docs/findings_raw.md](docs/findings_raw.md). See [docs/FINDINGS.md](docs/FINDINGS.md) for the write-up.

---

## API Endpoint Reference

All attention and similarity values are rounded to 4 decimal places. Sentences are capped at `64` WordPiece tokens (including `[CLS]` and `[SEP]`).

- **`GET /api/health`**
  ```bash
  curl http://127.0.0.1:8000/api/health
  ```
- **`POST /api/attention`** — Single `(seq_len × seq_len)` matrix (`layer` `0–11`, `head` `0–11` or `"mean"`, `source` `"scratch"` or `"huggingface"`):
  ```bash
  curl -X POST http://127.0.0.1:8000/api/attention \
    -H "Content-Type: application/json" \
    -d '{"sentence": "The dog chased the cat because it was excited.", "layer": 5, "head": 3, "source": "scratch"}'
  ```
- **`POST /api/attention/all`** — Full `(12 × 12 × seq_len × seq_len)` tensor + token metadata:
  ```bash
  curl -X POST http://127.0.0.1:8000/api/attention/all \
    -H "Content-Type: application/json" \
    -d '{"sentence": "Unbelievable tokenization!", "source": "scratch"}'
  ```
- **`POST /api/compare`** — Side-by-side attention for two sentences (`difference` is `null` if token counts differ):
  ```bash
  curl -X POST http://127.0.0.1:8000/api/compare \
    -H "Content-Type: application/json" \
    -d '{"sentence_a": "The dog chased the cat.", "sentence_b": "The cat chased the dog.", "layer": 5, "head": 3}'
  ```
- **`POST /api/embeddings`** — Contextual embeddings for `target_word` across `2–8` sentences and layers `0–12` (supports optional `occurrence` or `occurrences`):
  ```bash
  curl -X POST http://127.0.0.1:8000/api/embeddings \
    -H "Content-Type: application/json" \
    -d '{"sentences": ["I sat on the river bank.", "She deposited cash at the bank.", "He donated at the blood bank."], "target_word": "bank", "layer": 12}'
  ```
- **`GET /api/presets`** — Curated linguistic presets grouped by category:
  ```bash
  curl http://127.0.0.1:8000/api/presets
  ```
- **`POST /api/sweep`** — All 144 `(layer, head)` scores for `query_index` attending to 1 or 2 `target_indices` after `[CLS]`/`[SEP]` exclusion and row renormalization:
  ```bash
  curl -X POST http://127.0.0.1:8000/api/sweep \
    -H "Content-Type: application/json" \
    -d '{"sentence": "The dog chased the cat because it was excited.", "query_index": 7, "target_indices": [2, 5], "source": "scratch"}'
  ```

---

## Known Limitations

- **Single model & CPU inference:** Only `bert-base-uncased` (English, uncased, 110M-parameter encoder) is supported; non-English or cased phenomena are out of scope.
- **64-token limit:** Input sentences are capped at 64 WordPiece tokens to keep JSON payloads (`12 × 12 × seq_len × seq_len`) and browser grid rendering fast.
- **Positional diff restriction:** In Compare mode, `Difference (B − A)` is only defined when Sentence A and Sentence B have the exact same WordPiece token count, and cells only align position-by-position.
- **Anisotropy & observational nature:** BERT's raw cosine similarities are high overall across layers, and attention weights are observational signals—not causal explanations of model predictions.

---

## What I Did vs. What the AI Did

[TO BE COMPLETED BY AUTHOR]
