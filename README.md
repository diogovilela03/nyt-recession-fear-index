# fearindex — US Recession-Fear Index from Financial News

Does recession fear in the news say anything about the stock market the next day?
This project scores 206,100 New York Times articles (2015-01 → 2026-10) for *recession fear*
with five open-source models, turns them into a daily index, checks the models against a
hand-labelled gold set, and tests the index on returns, volatility, sectors and trading rules.
Everything was pre-registered in [PLAN.md](PLAN.md); 2015–2022 is in-sample, and
2023-01 → 2026-10 was held out and read once.

**Status:** complete. The final gold test-split run and the one-time out-of-sample run are
done and logged.

## Main findings

At a daily horizon there is no evidence that NYT recession fear helps predict US markets.

- **The index measures something real.** Out-of-sample it correlates 0.52–0.86 with the
  Economic Policy Uncertainty index and 0.33–0.57 with VIX (index levels).
- **No model is detectably better than FinBERT** at judging fear. All paired tests on the
  gold test split have p ≥ 0.56. The test split holds only 23 relevant articles, so it can't
  separate the models.
- **Volatility forecasts don't improve** (H1). For the primary model, the Diebold–Mariano
  statistic out-of-sample is +0.03 (p = 0.49).
- **Sector rotation isn't supported** (H2): fear didn't predict cyclicals lagging defensives.
- **No trading rule shows skill.** The best of 130 variants out-of-sample has a Sharpe ratio
  of 1.16 against 1.06 for holding SPY, and a deflated Sharpe ratio of 0.13.

## Read the results

- [notebooks/report.ipynb](notebooks/report.ipynb): the validation report, in-sample and
  out-of-sample side by side.
- [docs/report_guide.html](docs/report_guide.html): a reading guide to the report, with the
  theory behind each section and interactive charts. Download it and open it in a browser.
- [docs/METHODS.md](docs/METHODS.md): every technique, explained.
- [docs/PROBES.md](docs/PROBES.md): which data sources were tried, and why some were dropped.

The rest of this README is the run book for reproducing everything.

## Setup (Windows, Miniconda)

```bash
conda env create -f environment.yml
```

```bash
conda run -n fearindex python -m pip install -e ".[dev,report]"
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

## Phase 3: gold set

Labelling follows [docs/LABELLING_GUIDE.md](docs/LABELLING_GUIDE.md); the labeller refuses to start
until the guide is approved (`labelling.guide_approved` in `configs/gold.yaml`). Everything stays
local: the draw and the label log hold article ids, labels and your notes, never article text.

```bash
conda run -n fearindex python -m fearindex gold draw
```

Draws the 400 articles once (200 uniform, 200 keyword-enriched and stratified by quarter x
section group) into `data/gold/draw_v1.parquet`, with design weights. A draw is never redone.

```bash
conda run -n fearindex python -m fearindex gold label
```

Opens the labeller at http://localhost:8501. Keys: `0` not relevant, `1` fear, `2` neutral/mixed,
`3` no fear, `u` unsure, `b` back. Every click is saved to `data/gold/labels_v1.jsonl`.

To label from a phone on the same Wi-Fi, start it with `--lan`. It prints a link with a fresh
access code (the page shows nothing without it). Windows asks once to allow Python on private
networks. Labels from both devices go to the same log; avoid labelling on both at once.

```bash
conda run -n fearindex python -m fearindex gold label --lan
```

```bash
conda run -n fearindex python -m fearindex gold status
```

Fix the re-label set (any time; the pass opens 7 days after your first labels), re-label it
blind, then compute Cohen's kappa:

```bash
conda run -n fearindex python -m fearindex gold relabel-set
```

```bash
conda run -n fearindex python -m fearindex gold label --relabel
```

```bash
conda run -n fearindex python -m fearindex gold agreement
```

Reference annotator (after `HF_TOKEN` is in `.env` and the provider is approved in
`configs/gold.yaml`; see `docs/PROBES.md`). Try 3 articles first, then the rest; runs resume:

```bash
conda run -n fearindex python -m fearindex gold reference --limit 3
```

```bash
conda run -n fearindex python -m fearindex gold agreement --against reference
```

Settle the disagreements blind (the two labels are shown as Option A / B, not as yours and the
model's). Articles in the re-label set wait until you have re-labelled them:

```bash
conda run -n fearindex python -m fearindex gold label --adjudicate
```

## Phase 4: models on the gold set

Models A-D are Hugging Face classifiers (pinned in `configs/models.yaml`, loaded from the local
cache). Model E is Qwen3.5-4B run by a local llama.cpp server: put the official Vulkan build in
`tools/llama.cpp/b12600/` and the GGUF in `tools/models/qwen3.5-4b/` (see `docs/PROBES.md`).
E8 (Qwen3-8B, `tools/models/qwen3-8b/`) is the size comparison, run on the gold set only.
Scores hold probabilities only and resume where they stopped.

```bash
conda run -n fearindex python -m fearindex score gold -m A -m B -m C -m D -m E -m E8 --split dev
```

```bash
conda run -n fearindex python -m fearindex evaluate gold --split dev
```

The test split is locked: `--split test --final` is refused until Phase 3 is closed, and every
final run is logged in `data/processed/final_runs.jsonl`.

## Phase 5: full-corpus scoring

Stage 1 scores every filtered article with A-D (an overnight run; rerun to resume):

```bash
conda run -n fearindex python -m fearindex score corpus -m D -m A -m B -m C
```

Stage 2 runs E on the articles D rates most relevant: per trading session, every article with
D `p_relevant` ≥ 0.05 plus at least the session's top 3, at most 15. The rule
(`stage2.threshold`, `cap`, `floor` in `configs/models.yaml`) was frozen from the in-sample
report:

```bash
conda run -n fearindex python -m fearindex score stage2-plan
```

```bash
conda run -n fearindex python -m fearindex score stage2 -m E
```

## Phase 6: daily index

One index per model. Each article scores P(fear) − P(no_fear); a session's raw value is the
mean weighted by P(relevant) (D's for A-D, E's own for E). A local-level Kalman filter smooths
it, with observation variance r / n_eff (n_eff = (Σw)²/Σw², the effective number of articles)
and one parameter λ fitted on 2015-2022 only, then fixed; only filtered values are produced.
An EWMA benchmark, the attention share (mean D relevance per session) and expanding z-scores
come alongside (`configs/aggregation.yaml`):

```bash
conda run -n fearindex python -m fearindex aggregate
```

It writes `data/processed/daily_<model>.parquet` and `data/processed/aggregation_params.json`.

## Phase 7: market evaluation

Predictive regressions (returns and ΔVIX, Newey–West errors), HAR + VIX realised-volatility
forecasts with and without fear (QLIKE, Diebold–Mariano), Granger tests in both directions,
Holm correction and external validation against VIX, EPU and GDELT
(`configs/evaluation.yaml`). The default run uses in-sample data only (2015–2022):

```bash
conda run -n fearindex python -m fearindex evaluate market
```

The out-of-sample period (2023-01 → 2026-10) is read once, by a logged final run that is refused
until the final gold test-split evaluation has picked the primary model:

```bash
conda run -n fearindex python -m fearindex evaluate market --final --primary <model>
```

Outputs go to `data/processed/eval/market_<insample|oos>*.{json,parquet}`.

## Phase 8: sectors

E tags each of its relevant articles with the GICS sector it is mainly about (one letter, A–K,
or L for economy-wide; probabilities from the letter's log-probs). Weekly sector fear series are
built only for sectors with enough volume. H2 tests whether the fear index predicts cyclicals
(XLY) underperforming defensives (XLP) the next week (`configs/sectors.yaml`):

```bash
conda run -n fearindex python -m fearindex score sectors
```

```bash
conda run -n fearindex python -m fearindex evaluate sectors
```

`evaluate sectors` is in-sample only. The out-of-sample H2 and sector tests run inside the single
logged `evaluate market --final` run.

## Phase 9: backtests

Pre-registered strategies on each model's fear z-score (`configs/backtest.yaml`): S1 switches
SPY to T-bills when fear is high; S2 holds short-vol SVXY while fear is low and not rising
(variant: VXX instead of cash); the Phase 9b contrarian rules hold SPY (C1) or SVXY (C2) for
22 sessions after fear peaks and starts to ease. Daily and weekly rebalancing; next-close and same-day-close
execution; benchmarks are the same rules driven by VIX, buy-and-hold and turnover-matched random
signals; costs with sensitivity; deflated Sharpe ratios over every variant ever logged. The
same-day variant needs its own index first:

```bash
conda run -n fearindex python -m fearindex aggregate --same-day
```

```bash
conda run -n fearindex python -m fearindex backtest
```

`backtest` is in-sample only; the out-of-sample backtests run inside `evaluate market --final`.

## Phase 10: report and exports

`notebooks/report.ipynb` is the validation report. It reads cached artifacts only (no network,
no models, no article text); [docs/METHODS.md](docs/METHODS.md) explains every technique. The
website exports go to `data/exports/v1/` with a manifest (data cut-off, git commit, model and
prompt versions, results status).

```bash
conda run -n fearindex python -m fearindex report events
```

`report events` proposes about 30 event candidates by a fixed rule (fear peaks and troughs, at
most one per month) into `data/processed/events_candidates.json`. Review that file locally: set
`"approved": true` and write a short `"note"` for the events to publish (at most 30). Only
approved events, each with one headline and link, reach the exports.

```bash
conda run -n fearindex python -m fearindex report exports
```

```bash
conda run -n fearindex python -m fearindex report notebook
```

```bash
conda run -n fearindex python -m fearindex report licence-check
```

The licence check fails if any NYT headline or abstract text appears in a git-tracked file,
the exports or the notebook (approved event headlines aside). Run it before every push.

## Reproducing everything

From a fresh clone with `.env` filled in, run in order (each step resumes if interrupted):

1. `fetch nyt`, `fetch nyt-search`, `fetch gdelt`, `fetch fred`, `fetch prices`
2. `build-articles`
3. Gold set: `gold draw`, `gold label`, `gold relabel-set`, `gold label --relabel`,
   `gold reference`, `gold agreement --against reference`, `gold label --adjudicate`
4. `score gold -m A -m B -m C -m D -m E -m E8 --split dev`, then `evaluate gold --split dev`
5. `score corpus -m D -m A -m B -m C`, `score stage2-plan`, `score stage2 -m E`
6. `aggregate`, `aggregate --same-day`
7. `evaluate market`, `score sectors`, `evaluate sectors`, `backtest`
8. Once, after the gold set closes: `score gold ... --split test --final`,
   `evaluate gold --split test --final`, then `evaluate market --final --primary <best model>`
9. `report events` (then review), `report exports`, `report notebook`, `report licence-check`

Each is `conda run -n fearindex python -m fearindex <command>`. Every derived file rebuilds from
`data/raw/` + `configs/` + this sequence.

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
- `legacy/original_notebook.ipynb` — the original submission, kept as the baseline (key removed;
  outputs cleared because they held third-party article text)
- `data/` — gitignored: raw API responses, derived artifacts, exports

## Licence

Code and documentation: [MIT](LICENSE). The licence does not cover any third-party data.
No NYT content is in this repository; the NYT data must be fetched with your own key under
[NYT's terms](https://developer.nytimes.com/terms). Data provided by The New York Times.
