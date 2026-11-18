# CLAUDE.md — fearindex project conventions

Read `PLAN.md` first. It holds every decision; don't relitigate them without the owner's OK.

## Environment
- Windows, conda env `fearindex` (Python 3.11). Run things with `conda run -n fearindex ...`.
- GPU: GTX 1050 Ti 4 GB (Pascal). Always provide a CPU fallback; never assume CUDA.

## Secrets
- Keys live only in `.env` (gitignored); `.env.example` lists names without values.
- Never print, log, or hardcode a key. Never ask the user to paste a key into chat.

## Data licensing (non-negotiable — see PLAN.md 1.3)
- **NYT content is never used to train or fine-tune any model** (incl. distillation, SetFit,
  LoRA). Inference with pretrained models and evaluation against human labels only.
- **NYT content never leaves `data/`**: no article text, abstracts or raw responses in the repo,
  tests, exports, notebook outputs, logs, or any third-party API. Gold labels are stored as
  `article_id` + labels. Test fixtures are synthetic.
- **Single exception:** the 70B reference annotator (PLAN 1.5) may send gold-set headlines +
  abstracts (≤ 400) to the HF inference API, one request at a time, via a provider that doesn't
  retain inputs. Nothing else is ever sent to a hosted model.
- The website shows derived numbers plus at most ~20–30 event headlines with links and NYT
  attribution.
- The Guardian is not used (its terms forbid ML / text mining and storage beyond 24 h).
- Before adding any new data source, read its terms and record the decision in `docs/PROBES.md`.

## Data and reproducibility
- `data/raw/` is immutable: API responses are written once, never edited or re-fetched.
- Every derived artifact is rebuildable from `data/raw/` + `configs/` + code via the CLI.
- Score rows carry `model_rev` (HF commit / GGUF hash) and `prompt_ver`. Changing a prompt means a
  new version file in `prompts/`, never editing an old one.
- Fixed seeds; pinned model revisions; temperature 0 for LLMs.

## Methodological guardrails (non-negotiable)
- No look-ahead: signals at session t use news ≤ the session-t close; Kalman uses *filtered*
  estimates only; z-scores use expanding windows; trades execute after the signal bar.
- The gold-set **test split** and the **out-of-sample period (2023-01 → 2026-10)** are touched only
  in their final, logged runs. Prompt tuning and parameter choices use dev / in-sample data only.
- Macro and market data are for validation and controls only — never inputs to scoring models.
- Report results whatever the outcome; log every strategy variant tried.

## Code
- Package in `src/fearindex/`; CLI via Typer (`python -m fearindex <command>`).
- Small modules (< 400 lines), functions < 50 lines, type hints, no mutation of inputs (return new
  DataFrames).
- Settings via pydantic-settings + YAML in `configs/`; no magic numbers in code.
- Errors are explicit; external responses are validated before use.
- `notebooks/report.ipynb` reads artifacts only — no API calls, no model inference.

## Testing
- pytest, no network (HTTP and models mocked); coverage ≥ 80%.
- Mandatory tests: trading-day alignment (holidays, early closes, DST), no-look-ahead truncation
  test, Kalman known-case, backtest accounting, news-client pagination, pacing and resume.
- `ruff check` and `pytest` must pass before any commit.

## Git
- Conventional commits (`feat:`, `fix:`, `test:`, `docs:` …). Commit only when asked.
- The repo stays local until the owner creates the public GitHub repo (after key rotation).
