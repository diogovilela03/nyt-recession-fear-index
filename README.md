# fearindex — US Recession-Fear Index from Financial News

Scores US financial news for *recession fear* with open-source models, builds a continuous
daily index, benchmarks FinBERT against theme-specific models on a hand-labelled gold set,
and tests predictive power for returns and volatility. See [PLAN.md](PLAN.md) for the full design.

> Status: **Phase 2** (text pipeline and calendar); Phases 0–1 complete.

## Setup (Windows, Miniconda)

```bash
conda env create -f environment.yml
```

```bash
conda run -n fearindex python -m pip install -e ".[dev]"
```

PyTorch, CUDA 11.8 build (the GTX 1050 Ti driver 457.x supports CUDA 11.x only):

```bash
conda run -n fearindex python -m pip install "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu118
```

## Secrets

Copy `.env.example` to `.env` and fill in your keys. `.env` is gitignored, and the code never
prints key values. To check which keys are configured:

```bash
conda run -n fearindex python -m fearindex check-env
```

## Phase 0 probes

Each probe makes a few calls, caches every raw response under `data/raw/` (so re-running
costs nothing), and writes a summary to `data/probes/`.

```bash
conda run -n fearindex python -m fearindex probe nyt
```

```bash
conda run -n fearindex python -m fearindex probe fred
```

```bash
conda run -n fearindex python -m fearindex probe gdelt
```

Historical probes (kept to reproduce the Phase 0 findings in `docs/PROBES.md`):
`probe alphavantage` (premium-only), `probe newsapi` (30 days only), `probe streetstats` (401).

## Data licensing

The index is built from the NYT Archive API under NYT's terms of use: non-commercial use only,
**no model training on NYT content, and no NYT content redistributed**. Raw data, article text and
abstracts stay in the gitignored `data/` folder and are never committed or exported; only derived
numbers are published. Data provided by The New York Times.

## Phase 1: data ingestion

Settings live in `configs/data.yaml`. Every command is resumable: raw responses are cached once
under `data/raw/`, so re-running only fetches what's missing. Tidy tables go to `data/interim/`.

```bash
conda run -n fearindex python -m fearindex fetch nyt
```

```bash
conda run -n fearindex python -m fearindex fetch nyt-search
```

`fetch nyt-search` fills 2026-01-07 → 31 from the Article Search API: the Archive serves that
month truncated (see `docs/PROBES.md`). About 440 paged calls, roughly 90 minutes.

```bash
conda run -n fearindex python -m fearindex fetch gdelt
```

```bash
conda run -n fearindex python -m fearindex fetch fred
```

```bash
conda run -n fearindex python -m fearindex fetch prices
```

```bash
conda run -n fearindex python -m fearindex fetch status
```

`fetch nyt` takes about 30 minutes (142 months at 5 requests/minute). `fetch gdelt` is paced at
20 s per call but GDELT rate-limits heavily: the full backfill took several hours over six
resumed runs. Both exit with code 1 if anything is incomplete; just run them again (cached
months are never re-fetched).

## Phase 2: articles table

Turns the cached NYT months into `data/interim/articles.parquet` (cleaned headline + abstract,
section group, opinion flag, NYSE session) and `data/interim/funnel.json` (counts per filtering
stage, no article text). Settings live in `configs/text.yaml`. No network needed.

```bash
conda run -n fearindex python -m fearindex build-articles
```

## Tests

```bash
conda run -n fearindex python -m pytest
```

```bash
conda run -n fearindex ruff check .
```

## Layout

- `src/fearindex/` — package (config, data clients and cache, probes, CLI)
- `tests/` — pytest, no network
- `legacy/original_notebook.ipynb` — the original submission (key removed), kept as the baseline
- `data/` — gitignored: raw API responses, derived artifacts, exports
