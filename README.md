# Verifiable Visual RAG

Region-level, verifiable evidence for question answering over research documents. Ask a question about a PDF: the system retrieves the right page, snaps each answer claim onto a real region of that page, has an independent verifier model confirm the region supports the claim, and abstains when confidence is low.

- **Region-level evidence.** Every claim cites a box on the page image, selected from the document's own text layer. The patch heatmap only ranks candidates; it never draws a box.
- **Independent verification.** The reader and the verifier are deliberately different models, so no model grades its own output.
- **Abstention.** A confidence gate withholds weak claims instead of displaying them.

<img width="1238" height="664" alt="image" src="https://github.com/user-attachments/assets/4e040cfc-b79d-45a6-8ab0-720cb1fb7111" />
<img width="1227" height="703" alt="image" src="https://github.com/user-attachments/assets/ff40cb86-b85e-4d3c-ae6c-7815899902ba" />
<img width="1227" height="703" alt="image" src="https://github.com/user-attachments/assets/118b0c36-52aa-4225-a3d6-4b87a78f65c5" />

---

## Architecture

![System architecture: offline ingest and index, online retrieve-read-ground-filter-verify-gate-stream, SlideVQA evaluation](docs/final_architecture.png)

Offline ingest renders each page and builds the patch-embedding index once per document. The online path retrieves the top pages, drafts atomic claims, grounds each claim to a region on the page, checks it with an independent verifier model, and abstains when confidence is low. The evaluation lane replays the same pipeline over SlideVQA.

## Tech Stack

| Layer | Technologies |
|---|---|
| Language / toolchain | Python >= 3.12, TypeScript, uv, hatchling |
| Ingest (lightweight core) | PyMuPDF, Pillow, numpy, pydantic |
| Metadata store | SQLAlchemy 2.0, Alembic (SQLite for dev, Postgres to deploy) |
| Retrieval | ColQwen2 (`colpali-engine` 0.3.10, torch 2.6.0), Qdrant multivector MaxSim |
| Reader / verifier | LangChain with OpenAI and Google-Gemini provider clients (API-hosted VLMs) |
| Service | FastAPI, uvicorn, server-sent events |
| Eval harness | HuggingFace `datasets` (SlideVQA), Tesseract OCR |
| Frontend | Next.js 16, React 19, Tailwind CSS 4, Vitest |
| Quality gates | pytest, ruff, eslint |

## Quickstart

Prerequisites: [uv](https://docs.astral.sh/uv/), a Qdrant instance, a CUDA GPU for embedding, and API keys for the reader/verifier models (asking) and HuggingFace (evaluation).

```bash
uv sync --all-extras --group dev
uv run alembic upgrade head          # create the metadata schema

uv run vvrag ingest <pdf>            # render pages, extract word boxes
uv run vvrag embed --all             # ColQwen2 page embeddings into Qdrant (~21 s/page, resumable)
uv run vvrag search "<question>" -k 5
```

## Usage

| Command | Purpose |
|---|---|
| `vvrag ingest <pdf>` / `--dir <dir>` | Ingest a PDF or a directory of PDFs |
| `vvrag status` | Ingest status per document |
| `vvrag inspect <doc> --page <n> --overlay out.png` | Draw a page's boxes; `--kind line\|block`, `--find "<phrase>"` |
| `vvrag embed --all` | Embed ingested pages; safe to interrupt and resume |
| `vvrag search "<question>" -k 5` | Rank pages by MaxSim |
| `vvrag ground "<claim>" --doc <sha> --page <n>` | Ground a claim; `--force-visual`, `--overlay out.png` |
| `vvrag ask "<question>" --doc <sha> --page <n>` | Answer with verification; `--threshold 4.0` admits partial support |
| `vvrag eval prepare --decks 15` | Build the SlideVQA pool; writes `data/slidevqa_manifest.jsonl` |
| `vvrag eval run --arm all --terse` | Run the ablation; writes per-arm results plus `data/eval_report.json` |

`<doc>` accepts a path substring, a sha256, or a sha256 prefix. Only word boxes are stored; lines, blocks, and phrase spans are derived at query time, so granularity can be retuned without re-ingesting. Pages with no text layer fall back to Tesseract OCR instead of being rejected.

Ingest and embed are separate commands on purpose: ingest runs on the four lightweight core dependencies with no GPU, while embedding needs the torch stack and a GPU. Only the machine that embeds pays for it.

The reader and the verifier must be **different models**, both vision-capable and both supporting tool calling or a native JSON-schema mode. Keys live in a gitignored `.env`:

```bash
VVRAG_READER_PROVIDER=openai      VVRAG_READER_MODEL=gpt-5-mini
VVRAG_VERIFIER_PROVIDER=openai    VVRAG_VERIFIER_MODEL=gpt-5-nano
```

Any OpenAI-shaped gateway works via the `openai_compatible` provider plus a base URL, so switching vendors is an environment change, not a code change. Responses are cached under `data/agent_cache`, which makes reported numbers reproducible.

The eval harness scores the three-arm ablation (Baseline / Grounded / Verified) on EM/F1, IoU/hit-rate, and confident-wrong vs coverage. `prepare` needs `HUGGINGFACEHUB_ACCESS_TOKEN`, Tesseract, a GPU, and Qdrant, and embeds into a separate `slidevqa_eval` collection, never the production one. `--arm baseline` needs neither GPU nor Qdrant; `--terse` scores short benchmark-style phrases instead of narrative answers; `--target N` scores the first N questions and backfills infrastructure failures from the rest.

## Web UI

The service is read-only over a corpus built beforehand, so ingest and embed first. Then, in two terminals:

```bash
uv run uvicorn visual_verify.api.app:create_app --factory --workers 1 --port 8000
cd frontend && npm install && npm run dev
```

`--workers 1` is load-bearing: each worker holds its own ~2.6 GB ColQwen2 model, and the service answers one question at a time behind a GPU semaphore. The model loads once at startup rather than per request. Verified claims stream in one at a time over SSE; the reader's raw output is never streamed. A rejected claim is shown with its label and reason and **no region**: the geometry is stripped before it leaves the process.

## Project Structure

| Folder / File | Contents |
|---|---|
| `src/visual_verify/contracts.py, config.py, derive.py, evidence.py, prepare.py` | Frozen types, env settings, line/block/span derivation, text-coverage checks, page prep |
| `src/visual_verify/ingest/` | PDF to page images plus word boxes, with OCR fallback |
| `src/visual_verify/retrieval/` | ColQwen2 embedder, Qdrant MaxSim index, resumable embedding pipeline |
| `src/visual_verify/grounding/` | `ground()`: exact text span first, else visual snap-to-box |
| `src/visual_verify/agent/` | Reader, verifier, four-label rubric, abstention gate, response cache |
| `src/visual_verify/api/` | FastAPI `/ask`, per-claim SSE stream, region stripping |
| `src/visual_verify/eval/` | SlideVQA pool builder, ablation harness, metrics |
| `src/visual_verify/store/` + `migrations/` | SQLAlchemy metadata store with Alembic migrations |
| `src/visual_verify/cli.py` | The `vvrag` command surface |
| `frontend/app/, components/, lib/` | Question input, answer panel, page viewer with region overlay, API client |
| `tests/` | Test suite mirroring the package, plus frontend Vitest suites |
| `pyproject.toml, alembic.ini, uv.lock` | Packaging, migrations config, pinned stack |

## Configuration

Configuration is environment-driven; nothing is hardcoded:

| Variable | Default | Purpose |
|---|---|---|
| `VVRAG_DB_URL` | `sqlite:///data/index.db` | Metadata store; swap for a Postgres URL to deploy |
| `VVRAG_DATA_DIR` | `data` | Page images, SQLite file, eval artifacts, response cache |
| `VVRAG_RENDER_DPI` | `150` | Page render DPI, fixed per document |
| `VVRAG_QDRANT_URL` / `VVRAG_QDRANT_API_KEY` | unset | Qdrant instance for the retrieval index |
| `VVRAG_READER_PROVIDER` / `VVRAG_READER_MODEL` | `openai` / `gpt-5-mini` | Claim-drafting model |
| `VVRAG_VERIFIER_PROVIDER` / `VVRAG_VERIFIER_MODEL` | `openai` / `gpt-5-nano` | Independent judging model |
| `VVRAG_ABSTAIN_THRESHOLD` | supported floor (6.0) | Withhold claims scoring below this |

## Testing

```bash
uv run pytest                        # full suite; tests needing unavailable optional deps or API keys skip
uv run pytest -m "not slow"          # skip the wheel-build install check (~25 s)
uv run ruff check . && uv run ruff format --check .
cd frontend && npm test              # Vitest suites for the overlay, claims, and API client
```

## License

MIT. See [LICENSE](LICENSE).
