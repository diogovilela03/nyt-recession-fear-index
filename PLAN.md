# PLAN — US Recession-Fear Index from Financial News

Status: **Approved 2026-11-18 · Revision 2 (2026-11-18): licensing constraints** · Owner: Diogo Vilela

> **Revision 1.** Phase 0 probes showed Alpha Vantage `NEWS_SENTIMENT` is premium-only and the
> free NewsAPI plan reaches back only 30 days (see `docs/PROBES.md`). The index now comes from
> the **NYT Archive API**. History extends to **2015-01 → 2026-10**.
>
> **Revision 2.** Reading the API terms (see `docs/PROBES.md`, terms gate):
> - **Guardian dropped.** Its terms forbid ML use and text/data mining (including sentiment
>   analysis) on the developer key, and require deleting all content within 24 hours.
> - **Distillation dropped.** NYT terms forbid using their content to train an ML system, so
>   no student model is trained on NYT text. Model E scores articles directly in a two-stage
>   pipeline (D screens, E scores). No fine-tuning bonus.
> - **No NYT content leaves this machine.** NYT terms forbid giving cached datasets containing
>   their content to anyone, so raw data, article text and gold-set text are never published.
> - **Second source = GDELT + EPU** (headline counts and tone, no article text used for ML).

A reproducible, open-source pipeline that scores US financial news for *recession fear*, builds a
"continuous" daily index, compares FinBERT against theme-specific open models on a hand-labelled
gold set, tests predictive power for returns and volatility, and backtests pre-registered
strategies. Frozen historical study; results later published on a Flask/PythonAnywhere portfolio
site (separate repo, out of scope here).

---

## 1. Decisions (from the interview)

### 1.1 Purpose and audience
| Topic | Decision |
|---|---|
| Audience | Quant researchers, traders, and their hiring managers |
| Framing | Model-validation-report style (purpose → data → conceptual soundness → benchmarking → outcome analysis → limitations), ending in a quant-research strategy study |
| Mode | **Frozen historical study**; optional manual local refresh. No inference on PythonAnywhere |
| Success claims (in order) | (a) best model beats FinBERT on the gold set, with CIs; (b) index co-moves with independent fear measures (VIX, EPU); (c) predictive tests and backtests reported honestly, null results included |
| Scope | Portfolio piece, no deadline |

### 1.2 Definition of "recession fear"
- How strongly an article expresses or reports a perceived risk that **the US economy is in, or will
  enter, a recession within roughly 12 months**, as framed *by the article* (not reader inference).
- Fear evidence: GDP contraction, rising unemployment or layoffs, consumer or business retrenchment,
  yield-curve inversion presented as a warning, "hard landing", an earnings recession attributed to
  the economy.
- Inflation, Fed hawkishness and tariffs count **only if the article links them to growth damage**.
- Company or sector news counts **only if the article ties it to the US economy**. Non-US macro
  counts only if linked to US growth.
- **Two-stage label**: `relevant ∈ {yes, no}` (is it about the US macro or growth outlook?) →
  if yes, `stance ∈ {fear, neutral/mixed, no_fear}`. Three classes are kept.
- Article score `s = P(fear) − P(no_fear) ∈ [−1, 1]`; **positive = fear** (the brief's convention).
- Frozen in `docs/LABELLING_GUIDE.md` with about 15 worked edge cases, approved before labelling.

### 1.3 Data
| Source | Role | Notes |
|---|---|---|
| **NYT Archive API** | **Sole source of the index** | One call = one whole month of articles (headline, abstract, section/desk, subject keywords, URL; `lead_paragraph` no longer served by 2026). History **2015-01-01 → 2026-10-31** = 142 calls. Pre-filter to news desks/sections that cover the economy, business and markets (exact list from the Phase 0 density probe) |
| **EPU daily index** (FRED `USEPUINDXD`) | **Primary independent news benchmark** | Built from 10 US newspapers by Baker, Bloom and Davis; covers the single-outlet concern; full history |
| **GDELT DOC API** | **Exploratory cross-check (attention share, not text)** | Daily share of US English articles matching recession queries (`value / norm`). **From 2017-01 only**; large coverage break (~8× fewer monitored articles by 2026) and missing recent days, so breaks are flagged and it never carries a headline claim. Terms: free use, must cite GDELT + link |
| ~~Guardian~~ | Dropped (revision 2) | Terms forbid ML use and text/data mining on the developer key; content must be deleted within 24 h |
| FRED | **Validation and controls only, never model inputs** | Daily: `VIXCLS`, `T10Y3M`, `T10Y2Y`, **`BAA10Y` (credit control)**, `USEPUINDXD`, `DTB3`; HY OAS exploratory only (served from 2023-11 only). Weekly/monthly (charts only, release lags): `ICSA`, `SAHMREALTIME`, `NFCI`, `UMCSENT`, `UNRATE` |
| yfinance | Prices (OHLC) | SPY, ^GSPC, ^VIX, GLD, TLT, VXX, SVXY, 11 SPDR sector ETFs |
| ~~Alpha Vantage~~ | Dropped | `NEWS_SENTIMENT` is premium-only |
| ~~NewsAPI~~ | Dropped | Free plan reaches back 30 days only |
| ~~StreetStats~~ | Dropped | API returns 401 without a browser session |

- **NYT licence rules (terms of use, section 1.e) — binding on the whole project:**
  - Non-commercial use only (research + portfolio site).
  - **No training of any ML/AI system on NYT content.** Scoring with existing pretrained models
    and evaluating them on human labels is allowed. Temperature scaling (one parameter fitted on
    model outputs and human labels, not on text) is kept and disclosed as an interpretation.
  - **No NYT content leaves this machine**: no raw responses, article text or abstracts in the
    repo, the exports or the website. Gold-set labels are stored as `article_id` + labels only.
    **Single exception:** the 70B reference annotator (1.5) receives gold-set headlines +
    abstracts through the HF inference API, within the limits stated there. This is a grey area
    under 1.e(iii), chosen deliberately and disclosed in the report.
  - Attribution follows NYT's branding guidelines on every page that uses the results.
  - NYT API key registered (2026-11-18). No separate written confirmation of acceptable use
    (clause 1.d) was requested, so the three grey areas ("software product" wording, temperature
    scaling, hosted reference annotator) rest on our reading of the terms and are disclosed in the report.

- Text = **headline + abstract only**. Light cleanup: strip HTML and URLs, remove boilerplate, normalise
  whitespace and unicode. **No lowercasing or punctuation stripping.** Every model gets identical text.
- **Filtering before models**: a **desk/section allowlist** (economy, business, markets, US news,
  opinion pieces kept but flagged; arts, sports, style and so on dropped), removal of
  non-articles (corrections, live-blog shells, slideshows, obituaries), and near-duplicate removal
  (wire stories republished in several forms). US-macro relevance is decided by the models, not
  keywords. A retention funnel is reported.
- **Backfill**: NYT is one call per month, so 142 calls (about 30 minutes, paced for the
  5/minute limit). GDELT is paced and resumable. Every successful raw response is cached as
  immutable, gzip-compressed JSON keyed by request parameters; errors are logged separately and
  never cached. Nothing is fetched twice.

### 1.4 Models compared
| # | Model | Measures | Notes |
|---|---|---|---|
| A | `ProsusAI/finbert` | General tone | Baseline. negative→fear, positive→no_fear |
| B | `yiyanghkust/finbert-tone` | General tone | Peer |
| C | `mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis` | General tone | Fast peer |
| D | `MoritzLaurer/deberta-v3-large-zeroshot-v2.0` | **Theme** via NLI hypotheses (relevance + three stance hypotheses) | No training |
| E | Small open instruct LLM (3–4B, GGUF Q4, fully on a 4 GB GPU) via llama.cpp | **Theme** via economist prompt → JSON {relevant, stance, confidence, sectors, rationale} | Probabilities from label-token logprobs where available. Permissive licence preferred (Apache/MIT); exact model picked in Phase 4 from current leaderboards |
| ~~F~~ | ~~Alpha Vantage `overall_sentiment_score`~~ | — | Dropped with Alpha Vantage |
| ~~S~~ | ~~Student distilled from E's labels~~ | — | Dropped (revision 2): would mean training on NYT text |

- **Two-stage scoring of the full corpus:** D (zero-shot) scores every article that passes the
  desk/section filter; E scores the articles D rates most relevant, **capped per trading day**
  (about 15–20, set in-sample). The cap uses only that day's articles, so there is no
  look-ahead. Articles E doesn't score get D's scores, and the index records which model scored each one.
- A–C are evaluated **twice**: on all articles (reproduces the original approach) and on
  relevant-only articles (isolates stance ability).
- perplexity-ai models are dropped (70B–671B reasoning models, infeasible on this hardware).
- Size comparison: one 7–8B model (partially offloaded to the GPU) on the gold set only.
- Prompt work: versioned prompt files, temperature 0, JSON-schema-constrained output, few-shot
  examples drawn from the **dev** split only. Every score row stores model revision and prompt version.

### 1.5 Ground truth
- **Pre-draw 400 articles** in random order: 50% uniform random (gives the true relevance rate) and
  50% enriched with likely-relevant articles via NYT subject keywords (e.g. "Recession and
  Depression", "Economic Conditions and Trends", "United States Economy"), stratified by quarter
  and by section/desk, with sampling weights stored.
- Labels are stored as `article_id` + labels + notes only; the text is joined locally at labelling
  time, so the labels file itself contains no NYT content.
- Labelled in draw order: **first 60 = dev**, then **test from #61 onwards**. Start with 200 in
  total and extend **based only on time spent, never on model results**.
- Labelling tool: local Streamlit app with keyboard shortcuts, saves on every click, **blind to
  model predictions**.
- Reliability: **re-label 50 articles at least a week later, Cohen's κ ≥ 0.7** (lowered to
  0.65 on 2026-12-11, see Phase 3; otherwise revise the guide). **Second reference annotator = large open model (~70B via the HF inference API)**,
  kept at Diogo's choice despite the licence grey area (see 1.3). Limits: only gold-set headlines +
  abstracts (≤ 400 articles), sent one request at a time (never uploaded as a file or dataset),
  through an inference provider that does not retain inputs; the provider is recorded in
  `docs/PROBES.md`. Disagreements adjudicated and logged.
- **Primary metrics (fixed in advance)**: relevance F1; stance macro-F1 on human-relevant articles.
  **Secondary**: multiclass Brier, calibration error with reliability diagrams (temperature scaling
  fitted on dev only, before/after reported), Spearman correlation between score and the −1/0/+1 label.
- Model ranking uses **paired** tests (paired bootstrap, McNemar), not overlapping CIs.

### 1.6 Aggregation and continuity
- Timestamps → US Eastern. **Trading-day bucket**: news after the previous session's close up to
  today's close (16:00 ET, or **13:00 ET on early-close days**). Weekend and holiday news rolls to
  the **next NYSE session** (`exchange_calendars`). Non-trading days are not rows.
- Daily raw value = **P(relevant)-weighted mean** of article scores. Relevant-article counts stored.
- **Continuity (primary)**: local-level **Kalman filter** (random-walk state; observation variance
  ∝ 1/n_t), one signal-to-noise parameter fitted **in-sample**. **Filtered estimates only, never
  smoothed** (smoothing uses the future). EWMA reported as a simple benchmark.
- **Continuity (side experiment)**: model E with a short summary of previous days in the prompt,
  over one 3-month window, testing whether it adds information beyond the Kalman filter.
- Outputs per model: raw, filtered index with uncertainty band, **attention share** (fraction of
  articles that are relevant), counts, and an **expanding-window z-score** (no future mean or variance).

### 1.7 Evaluation and predictive tests
- **Targets**: SPX returns t+1 and t+1..t+5; realised vol and ΔVIX at **1, 5 and 22 days** (same
  horizons for both). Also GLD and TLT.
- **Realised vol (primary)**: Garman–Klass + squared overnight gap, on SPY OHLC. Robustness: plain
  GK and squared close-to-close.
- **Returns**: predictive regressions with controls (r_t, VIX_t, curve), Newey–West HAC SEs
  (lags ≥ horizon), rank IC.
- **Vol**: HAR-RV + VIX baseline vs + fear; out-of-sample QLIKE, Diebold–Mariano test.
- **Reverse causality**: Granger tests in both directions.
- **Pre-registered hypotheses**:
  - **H1 (primary)**: the best gold-set model's filtered index improves **5-day** realised-vol
    forecasts out of sample beyond HAR + VIX.
  - **H2 (sector)**: fear predicts XLY − XLP (cyclicals minus defensives) underperformance.
  - 22-day results are the headline *economic* result (variance risk premium link). Everything else
    is exploratory with Holm-corrected p-values.
- **Split**: in-sample **2015-01 → 2022-12** (all choices made here; includes the 2018–19
  curve-inversion scare, the 2020 recession and the 2022 hiking cycle); **out-of-sample 2023-01 →
  2026-10** (SVB, the 2024 Sahm-rule scare, the 2025 tariff shock), untouched until the final run.
  Strategies are additionally walk-forward.
- **External validation**: correlation of each model's index with VIX and **EPU** over the full
  history (primary); exploratory: NYT attention share vs the GDELT recession-attention share
  (2017+, coverage breaks flagged); agreement matrix across models.

### 1.8 Strategies (pre-registered)
- **S1 equity timing**: SPY when fear z < threshold, otherwise T-bills (`DTB3`).
- **S2 vol timing**: SVXY (short vol) when fear is low and not rising; otherwise flat (variant: VXX).
- Daily and weekly rebalancing variants.
- **Same-day-close execution variant** (added 2026-11-27, owner-approved): the index is rebuilt
  with the session bucket ending 30 minutes before the close (15:30 ET; 12:30 ET on early-close
  days), so news after 15:30 rolls to the next session; λ is refitted in-sample with the same
  procedure; the signal trades at **that session's close** (a market-on-close order) instead of
  t+1. It tests whether cutting the ~1-day delay on pre-market and intraday news improves the
  risk-adjusted metrics. The VIX-driven benchmark gets the same timing (VIX known by 15:30 is not
  in daily data, so it uses the previous close) so the comparison stays fair. It counts as extra
  variants in the deflated Sharpe ratio. Minute-level execution after each article was
  considered and set aside: NYT is rarely first with market news, single articles rarely move
  the S&P, the APIs are not a live feed, and `published_et` is the first web publication while
  the scored headline/abstract may be a later revision (look-ahead at minute scale).
- **Benchmarks**: buy-and-hold; **the same rules driven by VIX instead of fear** (the key
  comparison); a few hundred random signals with matched turnover.
- **Costs**: 1 bp per side SPY, 10 bp SVXY/VXX. Sensitivity: SPY 0/1/5 bp, SVXY/VXX 5/10/20 bp.
- **Metrics**: Sharpe, Sortino, max drawdown, turnover, **deflated Sharpe ratio** (accounts for the
  number of variants tried).
- Caveat stated up front: about 11.8 years (about 2,970 trading days) gives a Sharpe standard
  error of roughly ±0.3; the out-of-sample segment alone (about 3.8 years) is roughly ±0.5.

### 1.9 Sectors (bonus)
- Model E returns GICS sectors in the same call for the articles it scores; the rest get sectors
  from zero-shot classification (D) against the 11 GICS sector names. Cross-check: NYT
  organization/subject keywords mapped to sectors via a small curated table.
- Sector series are **weekly**, only for sectors with enough volume; exploratory comparison against
  sector ETFs relative to SPY; H2 as above.

### 1.10 Compute and budget
- €0. Hardware: i7-8750H (6 cores / 12 threads), 16 GB RAM, **GTX 1050 Ti 4 GB** (Pascal, sm_61).
  Overnight runs OK; Colab only as a fallback.
- Plan: A–D on the full filtered corpus (GPU); E on the gold set, then on the capped
  most-relevant articles (about 45–60k articles, roughly 3–4 overnight runs), plus the 3-month
  context experiment. Every stage checkpoints and resumes.

### 1.11 Website hand-off (later, separate repo)
`exports/v1/` (target < 20 MB): `daily_index.{csv,json}`, `model_comparison.json`,
`predictive_tests.json`, `backtests.json`, `sectors.json`, `funnel.json`, `events.json`
(**about 20–30 hand-picked annotated events**, each with one headline + link; not a per-day
headline dataset, never abstracts), and `manifest.json` (data cut-off, git commit, model and
prompt versions). Everything else is derived numbers only. The site shows NYT attribution per
their branding guidelines. No dependency on how Flask renders charts.

---

## 2. Architecture

```
market_sentiment/
├── PLAN.md  CLAUDE.md  README.md  environment.yml  conda-lock.yml  pyproject.toml
├── .env.example            # NYT_KEY, FRED_KEY (+ legacy keys); .env is gitignored
├── configs/                # YAML: desk/section allowlist, models, prompts, windows, strategies
├── prompts/                # versioned prompt files (e.g. llm_stance_v1.txt)
├── docs/                   # LABELLING_GUIDE.md, METHODS.md, PROBES.md, DECISIONS.md
├── legacy/                 # original notebook, kept locally (gitignored, not published)
├── src/fearindex/
│   ├── config.py           # pydantic-settings: .env + YAML
│   ├── cli.py              # Typer: fetch | build-articles | gold | score | aggregate | evaluate | backtest | export
│   ├── data/               # nyt.py, gdelt.py, fred.py, prices.py, cache.py, http.py
│   ├── text/               # clean.py, filters.py, dedupe.py, articles.py, validate.py, build.py
│   ├── trading_calendar.py # NYSE sessions, cutoffs, trading-day assignment (not `calendar`: stdlib name)
│   ├── models/             # base.py (Scorer protocol), hf_classifier.py, zeroshot.py, llm.py, two_stage.py
│   ├── gold/               # sampling.py, labeller_app.py (Streamlit), agreement.py
│   ├── aggregation/        # daily.py, kalman.py, ewma.py
│   ├── evaluation/         # classification.py, predictive.py, har.py, backtest.py, stats.py
│   └── export/             # website.py
├── notebooks/report.ipynb  # reads data/processed + exports ONLY; no API or model calls
├── tests/                  # pytest; no network; small synthetic fixtures (never real NYT text)
└── data/                   # gitignored: raw/ interim/ processed/ gold/ exports/
```

**Data flow**: `raw/*.json` (immutable) → `interim/articles.parquet` (id = hash of URL, cleaned
text, ET timestamp, session date, source) → `processed/scores_<model>.parquet` (id, model_rev,
prompt_ver, p_relevant, p_fear, p_neutral, p_no_fear, sectors) → `processed/daily_<model>.parquet`
→ `processed/eval/*` → `exports/v1/*`.

**Model interface**: `Scorer.score(batch: list[Article]) -> list[Score]`; every implementation is
batched, cached by (article_id, model_rev, prompt_ver), and resumable.

---

## 3. Phased tasks with acceptance checks

### Phase 0 — Setup and feasibility probes
- `git init`; `.gitignore` (data/, .env, caches, model weights); `.env.example`; conda env
  `fearindex` (Python 3.11); `pyproject.toml`; ruff + pre-commit; pytest skeleton.
- Check PyTorch CUDA support for the GTX 1050 Ti (pin a compatible build if needed); llama.cpp GPU build.
- Move the original notebook to `legacy/` (kept locally, not published), replace the hardcoded key with an `os.environ` lookup.
  **Diogo rotates the NewsAPI key.**
- Probes: ~~AV~~ (premium-only) and NewsAPI (30 days only) done; FRED series availability (incl.
  HY OAS history); StreetStats (401, dropped). **Revision 1:** NYT Archive (2 months: density per
  desk/section, keyword coverage, field availability, timestamp format) ✅; Guardian probed, then
  dropped on its terms (revision 2) and its cached responses deleted within 24 h. **Revision 2:**
  GDELT probe ✅ (terms OK; history from 2017-01; coverage break → exploratory only); NYT API
  key registered ✅. **Phase 0 complete 2026-11-18.**
- **Accept**: `docs/PROBES.md` with measured numbers and a backfill call estimate; `pytest` and
  `ruff` pass; a repository scan finds no secret strings; `python -c "import torch;
  print(torch.cuda.is_available())"` result recorded.

### Phase 1 — Ingestion and cache
- NYT Archive client (month by month, paced, gzip raw cache); GDELT client (paced, resumable);
  `fetch nyt|gdelt|fred|prices` (resumable backfills) and `fetch status`.
- FRED and price loaders (cached parquet).
- **Accept**: unit tests for pacing, cache hit/miss, gzip round-trip, resume after interruption
  (mocked HTTP); all NYT months 2015-01 → 2026-10 on disk; GDELT series complete.
- Done: NYT 142/142 months (337.5 MB gzip); GDELT 118/118 months (45 missing days, see
  `docs/PROBES.md`); FRED 12 series; prices 18 tickers; 97 tests, 98% coverage.
  **Phase 1 complete 2026-11-19.**

### Phase 2 — Text pipeline and calendar
- Cleaning, desk/section allowlist, non-article removal, near-duplicate removal; trading-day assignment.
- **Accept**: tests for holidays (e.g. 4 July midweek → next session), early closes (13:00 ET),
  DST transitions, weekend rollover; `funnel.json` produced; `articles.parquet` schema validated.
- Done: 666,461 raw docs → 206,100 articles; all 2,975 sessions have articles (median 61). The
  2026-01 Archive truncation is filled from the NYT Article Search API (`docs/PROBES.md`); 151
  tests, 98% coverage. **Phase 2 complete 2026-11-19.**

### Phase 3 — Gold set
- Write `docs/LABELLING_GUIDE.md` → **Diogo approves**. Draw 400; Streamlit labeller; label 60 dev
  then test (start at 200 total); re-label 50 at least a week later; reference annotator run.
- **Accept**: κ (self) ≥ 0.7, or the guide revised and re-labelled; disagreement log; labels and
  sampling weights versioned.
- **Phase 3 closed 2026-12-11, with the κ target lowered after the result was known.** All 200
  first labels, 50 re-labels and 30 adjudications are done. Self-agreement (n = 50): relevance
  κ 0.67 (95% bootstrap interval about 0.31-0.93; 46/50 identical), stance κ 0.06 on the only 5
  articles marked relevant both times (2/5 identical). Both miss the original 0.7, whose rule was
  to revise the guide and re-label. Diogo instead accepted the labels and set the target to 0.65,
  before any test-split or out-of-sample result was seen. Relevance meets the new target; stance
  doesn't, and is too small a sample to measure. All four relevance changes went from not relevant
  to relevant. Against the 70B reference (n = 200): relevance κ 0.63, stance κ 0.43 (n = 25).
- **Primary-model rule, fixed 2026-12-11 before the test split is scored** (the plan said only "the
  best gold-set model"): among A-E, the highest stance macro-F1 on the human-relevant test
  articles; ties go to the lower uncalibrated Brier score on the same articles. E8 isn't eligible
  (it has no daily index).

### Phase 4 — Model scoring and benchmarking on the gold set
- Implement A–D; prompt-develop E on **dev only**; calibration on dev; 7–8B size comparison.
- Score the **test split once** with frozen configs.
- **Accept**: metrics table (relevance F1, stance macro-F1, Brier, calibration error, Spearman) with
  bootstrap CIs; paired tests vs FinBERT; reliability diagrams; A–C both ways (all vs relevant-only).
- Implementation notes (2026-11-26): E = **Qwen3.5-4B** (Apache 2.0, Diogo's choice; fallback
  Qwen3-4B-Instruct-2507), Q4_K_M via the llama.cpp **Vulkan** build with 16 GPU layers (driver
  457.49 kept; docs/PROBES.md). Two deviations from 1.4, both for speed and calibration on this
  hardware: E answers with **one letter** (A not relevant, B fear, C neutral/mixed, D no fear) and
  its probabilities come from that token's log-probs, instead of a JSON object with confidence,
  sectors and rationale (sectors move to Phase 8 as a separate pass on relevant articles only);
  few-shot examples are the guide's **invented** cases, not dev articles, so no NYT text sits in a
  prompt file. The dev split has only 9 human-relevant articles, so dev is a sanity check, not a
  basis for fine prompt tuning; labelling draw orders 201-400 (all test) would sharpen the test
  estimates.
- Size comparison (2026-11-26): **E8 = Qwen3-8B** Q4_K_M, same prompt, 10 GPU layers, ~1.5 s per
  article. On dev (9 relevant): relevance F1 0.71 vs E's 0.67, stance macro-F1 0.27 vs 0.78; too
  few articles to rank them, so the test-split run decides.
- **Disclosure for the methods note:** in adjudication (23 human-vs-reference disagreements,
  blind A/B) Diogo sided with the Llama 3.3 70B reference 18 times and with Diogo's first label
  5 times, so on these hard cases the gold set leans towards the reference model. Agreement of
  any LLM with Llama-like judgements may be slightly flattered on those articles.
- **Budget exception (1.10):** the reference annotator cost about $0.05 of Hugging Face credit
  (Diogo's $5 top-up), the only spend so far; everything else is local and free.

### Phase 5 — Full-corpus scoring (two-stage)
- A–D on every filtered article; E on the D-ranked most-relevant articles, capped per trading
  day (cap fixed in-sample). Resumable overnight runs.
- **Accept**: 100% of filtered articles scored by D; E coverage per day reported; a check that
  the D→E handoff threshold and cap were set using in-sample data only; no model trained on NYT text.
- Implementation notes (2026-11-26): stage 1 is `score corpus` (A-D on all 206,100 filtered
  articles, shortest first, 4,096-row resumable chunks; ~12 h for D on the 1050 Ti). Stage 2 picks,
  per trading session, the articles with D `p_relevant` ≥ threshold, best first, up to the cap;
  `score stage2-plan` reports coverage for candidate thresholds and caps on **in-sample sessions
  (≤ 2022-12-31) only**, and `score stage2` refuses to run until both are frozen in
  `configs/models.yaml`. Per-session coverage is written to `stage2_coverage_<model>.parquet`.
  Gold-set articles are scored as part of the corpus with the same frozen configs; that is not
  an evaluation, and the test split's metrics stay locked until the logged final run.
- Stage-2 rule frozen (2026-11-26, owner-approved): **threshold 0.05, cap 15, floor 3**.
  - D turned out much stricter than assumed (mean p_relevant 0.02, 73 articles per session):
    in-sample, only ~2.5 articles per session pass 0.05, so E scores ~10.5k articles
    (not the 45–60k first estimated; ~2.5 h).
  - Dev relevance recall is flat at 5/9 for thresholds 0.02–0.2 and drops above, so a low
    threshold costs nothing in precision that matters (E judges relevance itself).
  - The cap only binds on news-flood days (p90 = 5 articles above 0.05).
  - **Floor (a change from the original rule):** each session's top-3 D articles go to E even
    below the threshold. Without it, 16% of in-sample sessions would have no E reading; with it,
    every session is observed, and quiet days enter Phase 6 as low-fear, low-relevance readings.
    (The expectation written here at the time, that these readings would get low Kalman weight,
    turned out wrong; see the Phase 6 notes.)
- Run notes: D hit CUDA out-of-memory on its last 216 (longest) articles with other apps
  holding ~1.2 GB of the 4 GB GPU; the HF scorers now halve a batch on OOM, and those 216 were
  scored on CPU with the same pinned model.

### Phase 6 — Aggregation and continuity
- Daily weighted means, Kalman (parameter fitted in-sample), EWMA, attention share, expanding z-scores.
- 3-month LLM-context side experiment.
- **Accept**: a **truncation test** — the index value at date t computed from data ≤ t equals the
  full-run value at t (proves no look-ahead); a Kalman unit test against a known closed-form case.
- Notes (2026-11-27, owner-approved):
  - Article score s = p_fear − p_no_fear; daily raw = P(relevant)-weighted mean. A–D are
    weighted by D's p_relevant, E by its own; attention share = mean D p_relevant per session.
    E uses exactly the frozen stage-2 selection (gold articles it scored outside it are dropped).
  - **Observation noise (a change from 1.6's "number of relevant articles"):** the variance is
    r / n_eff with Kish n_eff = (Σw)² / Σw², the variance of a weighted mean, not r / Σw. In
    sample, squared daily changes do not rise as Σw falls (the lowest-Σw quartile is the least
    noisy: it averages many near-equal small weights), and with Σw D's λ hit the upper bound.
    With n_eff noise rises monotonically as n_eff falls for every model, and every fit is
    interior.
  - In-sample fits (log10 λ bounds [−6, 2]); half-life of the steady-state gain at median
    n_eff ≈ 2.4: A λ 2.6e−4 (~28 sessions), B 1.4e−4 (~37), C 1.7e−4 (~34), D 9.9e−4 (~14),
    E 2.8e−3 (~9).
  - **Consequence, disclosed:** quiet days are normal-weight readings, not low-weight ones.
    E's in-sample raw averages −0.18 on the lowest-Σw quartile of sessions and +0.19 on the
    highest, so the index mixes tone with how much recession news there is. Attention share is
    kept as a separate series so Phase 7 can control for it. A quiet-day gate (treating
    low-Σw sessions as missing) was considered and rejected: 27% of in-sample sessions would be
    gaps at Σw < 0.5, plus one more parameter.
  - **The 3-month LLM-context side experiment is deferred** (owner decision, 2026-11-27): it
    doesn't feed the main index; it stays a candidate improvement if Phase 7 results are weak.
    When run, it uses an in-sample window and a new prompt version.

### Phase 7 — Market evaluation
- Targets (returns, RV estimators, ΔVIX at 1/5/22), HAC regressions, HAR + DM, Granger both ways,
  Holm correction, external validation (VIX, EPU, GDELT recession attention).
- **Accept**: H1 result recorded **whatever the outcome**; out-of-sample period touched once, with
  a logged timestamp; all tests reproducible from cached inputs.
- Method notes (2026-11-27; `configs/evaluation.yaml`, `evaluate market`):
  - **Two modes.** Default = in-sample: market and index rows after 2022-12-31 are dropped
    before any target is built, so a target whose window crosses the cut is left out; HAR
    forecasts are fitted on an expanding window from 2015 and scored on 2019–2022 (a
    pseudo-out-of-sample check, the in-sample stand-in for H1). `--final --primary <model>` =
    the out-of-sample run: refused until the final gold test-split evaluation is logged (that
    picks the primary model), refused if a market final run is already logged, logged in
    `final_runs.jsonl` on success (a run that crashes is not logged).
  - Signal = the filtered index divided by its in-sample SD (coefficients per 1 SD of fear).
  - Targets from the close of t: log returns t→t+h (^GSPC, GLD, TLT); realised variance = mean
    daily variance over t+1..t+h on dividend-adjusted SPY OHLC; ΔVIX = VIX_{t+h} − VIX_t (FRED).
    Daily variances are floored at (1 bp)² (only bites on close-to-close, 5 zero days).
  - Return and ΔVIX regressions: controls r_t, VIX_t, T10Y3M, BAA10Y; Newey–West lags
    max(h, 5); rank IC reported alongside.
  - HAR in logs (1/5/22-session components + log VIX²), level forecast via **Duan smearing**.
    The normal-theory exp(s²/2) correction was tried first and rejected: log squared returns
    are strongly left-skewed, so it over-forecasts and any extra regressor that trims s² looked
    like a gain (DM ≈ 10 on 1-day close-to-close for every model; ≈ 3 after the fix).
  - Diebold–Mariano on QLIKE, Newey–West (h−1 lags), Harvey–Leybourne–Newbold correction,
    one-sided (fear forecasts better). Granger: daily changes of the index vs SPX returns, log
    daily variance and daily ΔVIX, 5 lags, F-test, both directions.
  - Holm within each model over its 32 exploratory tests; H1 is never adjusted.
  - External validation: index vs VIX and vs a trailing 22-session mean of EPU; attention share
    vs GDELT (2017+, missing days excluded); agreement matrix across models.
- In-sample results (2015–2022; forecasts scored 2019–2022), recorded as they came:
  - **Pseudo-H1 (5-day, GK + gap): no model improves on HAR + VIX.** DM: B +1.20 (p 0.11),
    D +0.15, A 0.00, C −0.84, E −1.88 (E's forecasts are worse).
  - 1-day realised variance: B's fear improves forecasts after Holm (GK, GK + gap, close-to-
    close), and in the fitted HAR the fear coefficient is *negative* for B and D (more news fear
    → lower next-day variance than HAR + VIX imply; consistent with VIX already pricing the
    fear and overshooting). Exploratory.
  - Returns (SPX, GLD, TLT, 1 and 5 days): nothing (all |t| < 1.4).
  - ΔVIX: E's fear predicts VIX rising over 1 and 5 days (t 2.7, 2.9; Holm p 0.2, 0.1).
  - Granger: market → fear is stronger than fear → market for every model (only D's
    SPX-returns → fear survives Holm): the news reacts to the market more than it leads it.
  - Validation: correlation with VIX highest for E (0.59) and D (0.58); with EPU highest for D
    (0.77); NYT attention vs GDELT 0.40. Models agree at 0.58–0.85 in levels.

### Phase 8 — Sectors
- Sector extraction (E, plus D zero-shot for the rest), keyword cross-check, weekly sector series, H2 test.
- **Accept**: per-sector volume table; sectors below the volume threshold are excluded and listed.
- Method notes (2026-11-27; `configs/sectors.yaml`, fixed before any sector result was seen):
  - **Tagging set:** E's relevant articles (E p_relevant ≥ 0.5) inside the frozen stage-2
    selection: 3,066 articles. **D's zero-shot leg is dropped, because it has nothing to tag:**
    E already scores every article D rates relevant (none with D p_relevant ≥ 0.5 lies outside
    the stage-2 selection; 12 at ≥ 0.05).
  - **E tags by one letter** (`prompts/llm_sectors_v1.txt`, invented examples): A–K the 11 GICS
    sectors, L economy-wide. As in Phase 4, the probabilities come from the letter's log-probs
    (renormalised over the 12 letters), not from a generated list, so each article splits softly
    across sectors (p_A..p_K sum to 1 − p_L). Housing activity and home prices map to Real Estate,
    homebuilders to Consumer Discretionary, mortgages and lenders to Financials. There are no
    gold sector labels, so the prompt was written once and frozen (v1).
  - **Weekly series:** weeks end on Friday and are labelled by their last session. Per sector,
    the EWM (4-week half-life, fixed) of Σ relevance × p_sector × fear score divided by the EWM
    of Σ relevance × p_sector. It's causal, and empty weeks keep the last level.
    Volume = Σ p_sector (expected articles). A sector is kept if its in-sample mean volume is
    ≥ 0.5 articles a week.
  - **Keyword cross-check:** 70 NYT subject index terms mapped to sectors (`configs/
    sector_keywords.yaml`, curated from the most frequent terms among the tagged articles;
    economy-wide terms left out). Per sector, it reports how many of E's confident tags
    (top letter ≥ 0.5) carry a matching term, and the reverse. Descriptive only.
  - **H2 (pre-registered):** each model's filtered index at a week's last session vs the next
    week's XLY − XLP log return, one-sided for a negative coefficient. The **primary horizon is
    1 week** (fixed here, closest to H1's 5 days); 4 weeks is exploratory. Controls: the
    spread's past-week return, VIX, T10Y3M and BAA10Y; HAC lags max(h, 4).
  - **Exploratory:** each kept sector's fear vs its ETF − SPY return at 1 and 4 weeks. The
    sector series are E's, so these rows sit in E's Holm family.
  - **Out-of-sample:** H2 and the sector tests join Phase 7's single logged `evaluate market
    --final` run, so 2023–2026 is still read once. `evaluate sectors` is in-sample only and
    drops sessions after 2022 before building anything.
- Results (2026-11-27; tagging took 49 min on the GPU; in-sample 2015–2022, recorded as they
  came):
  - **Every sector is below the volume threshold and is excluded**, so there are no sector-vs-ETF
    tests. In-sample expected articles per week: Real Estate 0.155, Consumer Discretionary 0.083,
    Financials 0.082, Industrials 0.065, Energy 0.036, IT 0.024, Communication 0.020, Materials
    0.013, Health Care 0.013, Staples 0.009, Utilities 0.004 (threshold 0.5). E calls 88% of
    its relevant articles economy-wide: the corpus tracks the economy, not sectors.
  - Keyword cross-check: 76–91% of E's confident sector tags carry a matching subject term
    (Energy 91%, Consumer Discretionary 87%, Financials 85%, Real Estate 76%). Recall is low
    (9–64%) because subject terms flag side topics (e.g. 640 articles carry a banking term, but
    E tags only 68 as mainly about Financials). 72% of E's economy-wide articles carry no sector
    term.
  - **H2 is not supported in-sample: every model's coefficient has the wrong sign** (fear is
    followed by XLY *out*performing XLP). 1-week one-sided p: A 0.67, B 0.86, C 0.74, D 0.99
    (t +2.4), E 0.58. 4 weeks: the same signs.

### Phase 9 — Backtests
- S1, S2 (daily and weekly), benchmarks (buy-and-hold, VIX-driven, random), costs + sensitivity,
  deflated Sharpe ratio.
- Same-day-close variant (1.8): a configurable bucket cutoff (default 30 min before the close)
  for the Phase 6 aggregation, a rebuilt index, and S1/S2 trading at close t; results reported
  side by side with the t+1 versions.
- **Accept**: backtest accounting unit tests (known-answer series, costs on turnover, no same-bar
  execution — signal at close t trades at close t+1 or open t+1; for the same-day-close variant,
  only news before the cutoff enters the session-t signal, checked by a truncation test on
  article timestamps); the number of variants tried is logged.
- Method notes (2026-11-27; `configs/backtest.yaml`). Owner decisions taken before any backtest
  was run:
  - **S1:** T-bills when the fear z-score (Phase 6 `z_kalman`) is above **1.0**, SPY otherwise.
    Sensitivity runs at 0.5 and 1.5, plus a walk-forward variant that picks each January from
    {0.5, 1.0, 1.5} by the trailing net Sharpe (1.0 in the first year).
  - **S2:** SVXY while z < 0 and z_t − z_{t−5} ≤ 0, otherwise T-bills. The VXX variant holds
    VXX instead of T-bills, and cash before VXX exists (2018-01-25).
  - **SVXY before 2018-02-27:** daily returns are halved, so the whole sample is the −0.5×
    product (the Feb 2018 crash, −83%, becomes about −42%).
  - **Execution:** the signal at close t trades at close t+1, so it is held from the t+2
    return. Same-day variant: buckets end 30 min before the close (`aggregate --same-day`, λ
    refitted in-sample; E keeps its standard-bucket stage-2 selection) and it trades at close t.
    VIX's same-day signal is the previous close's.
  - **Costs** per side on traded weight; cash earns yesterday's DTB3 / 252.
  - **Metrics** use returns in excess of T-bills.
  - **Random benchmark:** 300 two-state Markov paths whose switching probabilities match each
    primary strategy's.
  - **Variant log** (`data/processed/backtests/variant_log.jsonl`): the deflated Sharpe counts
    every distinct fear variant ever logged: 5 models × 6 strategies × daily/weekly ×
    t+1/same-day = 120.
  - **Out-of-sample:** the backtests join the single logged `evaluate market --final` run.
  - **Incident (2026-11-27):** a test fixture didn't redirect the `backtest` command's
    Settings, so 8 in-sample test runs on real data were appended to the variant log (D/E only,
    ids already in the 120, so the distinct count is unchanged) and overwrote the in-sample
    tables, which were then rebuilt. Nothing out-of-sample was read. An autouse test guard now
    points every test's default data directory at a scratch folder.
- In-sample results (2016-01 → 2022-12, 1,763 sessions; recorded as they came):
  - Buy-and-hold: SPY Sharpe 0.60 (CAGR 11.2%, max drawdown −34%); SVXY (−0.5×) Sharpe 0.27,
    max drawdown −78%.
  - **S1 primary (z > 1, daily, t+1):** Sharpe A 0.14, B 0.15, C 0.38, D 0.34, E 0.40; VIX
    0.50. Every fear model trails VIX and SPY buy-and-hold. Turnover-matched random in/out
    switching averages 0.55, and the fear rules beat only 2–28% of the random paths: fear
    exits come at bad times (after sell-offs, before rebounds), matching Phases 7–8.
  - **S2 primary (cash, daily, t+1):** A −0.22, B −0.22, C −0.66, D −0.44, **E +0.28**; VIX
    −0.12. E beats VIX by 0.40 and 77% of the random paths, with max drawdown −38% vs SVXY's −78%.
    It is not significant after deflation.
  - Best fear variant: D, S1 z > 1.5, weekly, Sharpe 0.70; **highest deflated Sharpe 0.34**
    (nothing near 0.95). 40% of fear variants beat their VIX counterpart; 4% beat SPY.
  - **Same-day close:** better than t+1 in 26 of 60 pairs (mean Sharpe −0.02): no gain.
  - Costs: S1 moves ≤ 0.04 Sharpe over 0–5 bp. S2 moves by up to ~0.3 over 5–20 bp (E 0.37 →
    0.09).

### Phase 9b — Contrarian variants (pre-registered 2026-11-27, owner-approved, before any run)
- **Why:** the in-sample results (Phases 7–9) all point one way: high news fear is followed by
  rebounds. The literature agrees: Tetlock (2007), pessimism then reversal; Garcia (2013), NYT
  columns, partial reversal. These rules were therefore **suggested by in-sample data**. Their
  in-sample results are a consistency check only; the verdict is the single out-of-sample run.
- **Trigger** at session t: fear z > 1.0 and z_t < z_{t−5} (fear high and starting to ease).
- **C1 (contrarian equity):** SPY for 22 sessions after each trigger (a new trigger restarts the
  22), T-bills otherwise.
- **C2 (contrarian volatility):** the same trigger and holding period, holding SVXY.
- Daily decisions, next-close execution only, all five models: **10 new fear variants** (the
  deflated Sharpe then counts 130). The same rules driven by VIX's z-score are the benchmark.
  Turnover-matched random signals give the fair comparison, since these strategies are mostly
  in T-bills.
- Not added: the fear-vs-VIX gap, fear as a filter on VIX signals, and stress-period
  conditioning (macro data close to the CLAUDE.md line). Candidates only if 9b shows something.
- In-sample results (2016–2022; recorded as they came; **a consistency check only, since these
  rules were chosen after seeing this period**). The Phase 9 rows and their random paths are
  unchanged; only the deflated Sharpe moved, because the trial count is now 130.
  - **C1 (SPY after fear peaks):** Sharpe A 0.84, B 0.92, C 0.60, D 1.12, E 0.90; VIX 0.45;
    SPY buy-and-hold 0.60. Max drawdown −10% to −22% (SPY −34%). CAGR 8–13%, while in SPY only
    22–37% of days. Beats 78–99% of turnover-matched random paths (VIX 63%).
  - **C2 (SVXY after fear peaks):** A 0.52, B 0.65, C 0.38, D 0.90, E 0.78; VIX 0.28. Max
    drawdown −20% to −35% (SVXY −78%).
  - **Deflated Sharpe at most 0.65** (D's C1), short of 0.95: not significant once 130
    variants are counted.
  - **The result rests on very few episodes.** 4–11 entries per model in seven years. SPY
    return earned in 2020 alone (the COVID rebound) is 34–47 points, and in 2019 (after the
    late-2018 sell-off) 12–25 points; 2018 itself loses 4–8 points. Effectively two rebounds
    carry it. The out-of-sample period (SVB 2023, the 2024 Sahm-rule scare, the 2025 tariff
    shock) is the real test.

### Phase 10 — Report and exports
- `notebooks/report.ipynb` (validation-report structure), `docs/METHODS.md` (intuition + formula +
  interpretation for each technique), `exports/v1/` and manifest.
- **Accept**: the notebook runs end-to-end from cached artifacts with no network; exports < 20 MB;
  coverage ≥ 80%; README reproduces everything from `.env` + a CLI sequence; **a licence check
  confirms no NYT text or abstracts in the repo, exports or notebook outputs** (only IDs, derived
  numbers and the 20–30 event headlines with links).
- Implementation notes (2026-11-27; `configs/report.yaml`):
  - **Notebook:** `fearindex.report.notebook_build` is its source. `report notebook` rebuilds it
    and executes it in place (about 9 s): status of the final runs, data funnel, gold-set
    metrics, the index chart, validation, H1 and the other Phase 7 tests, sectors and H2,
    backtests, limitations. Out-of-sample sections show *pending* until `market_oos` is
    logged. Owner-approved dependencies: matplotlib, nbformat, nbclient and ipykernel (the
    `report` extra).
  - **Exports** in `data/exports/v1/`: currently 4.4 MB, marked "in-sample only (final run
    pending)". Each results file holds in-sample and out-of-sample blocks; the second is empty
    until the final run. The manifest records the news window, market snapshot, in/out-of-sample
    dates, final runs logged, model ids and prompt versions, git commit and dirty flag, and file
    hashes. Rebuild after the final run.
  - **Events (owner decision):** a fixed rule proposes candidates. These are the 20 highest and
    10 lowest sessions of E's fear z-score, at least 30 days apart, each with its most fearful
    (or least fearful) relevant article. They go to `data/processed/events_candidates.json`
    (27 now; three picked sessions had no relevant article). The owner approves events and
    writes notes locally; only approved ones (≤ 30, https links) are exported. No headline was
    shown in chat.
  - **Licence check:** 8-word shingles of every headline and abstract, plus whole headlines of
    5+ words, looked up in each line, quoted string and CSV field (a test caught that headlines
    stored as JSON values were otherwise missed). It scans git-tracked files, `data/exports/**`
    and `notebooks/*.ipynb`. A positive control on real data caught 197/197 sampled abstracts
    and 192/192 headlines, and flagged nothing in clean text. Current state: **passes**.

### Final runs (2026-12-11, each test read once)
- **Gold test split (140 articles, 23 relevant).** Stance macro-F1: A 0.46, B 0.48, C 0.48, D 0.40,
  E 0.43 (E8 0.51, size comparison only). **No model detectably beats FinBERT (A)**: every paired
  p ≥ 0.56. Relevance F1: E 0.70, E8 0.65, D 0.48. B and C tie at 0.4751; the Brier tie-break
  makes **C the primary model** (0.619 vs 0.626), a near coin-flip.
  - *Incident:* llama-server failed to start on the first attempt, and the script went on to log an
    evaluation with A-D only. E and E8 were then scored with unchanged settings and the evaluation
    rerun, hence two `evaluate_gold_test` lines in the log. A-D's numbers are identical in both,
    and the primary rule had been written down beforehand.
- **H1 not supported (out-of-sample, n = 961).** C: DM +0.03, p 0.49. A +1.25 (p 0.11), B +0.03,
  D -0.17, E -0.65. No volatility forecast improves at any horizon after Holm, so B's and A's
  in-sample 1-day gains did not repeat.
  - Exploratory: in regressions fitted on the period itself, fear has a *negative* 1-day
    volatility coefficient next to HAR + VIX (significant after Holm for A-C on the primary
    estimator, same sign in-sample except C's, which was about zero). That isn't a forecast gain.
    E also Granger-leads 5-lag volatility.
- **H2 not supported (n = 200 weeks).** C: t +0.22, p 0.59. Only E has the predicted sign (p 0.34).
  All 11 sectors excluded for low volume again.
- **Validation holds.** Correlation with EPU 0.52-0.86 (C 0.86), with VIX 0.33-0.57 (E highest).
- **Backtests: no evidence of skill.** SPY buy-and-hold Sharpe 1.06. S1 (z > 1) 0.60-0.96 vs the VIX
  rule's 0.99; the best variant (C, S1 z > 1.5) 1.16 but **deflated Sharpe at most 0.13**. C1 0.41-1.11
  and C2 0.03-0.69: the in-sample leader D fell from 1.12 to 0.41 on C1. S2 vs cash -0.45 to 0.98,
  below SPY for every model. Same-day execution gave no reliable gain (better in 18 of 30 pairs,
  mean Sharpe difference +0.04).
- **Verdict on the success claims (1.1):** (a) no; (b) yes; (c) done: predictive and trading
  results are null.

**After Phase 10 (not part of this plan's implementation)**: Diogo creates the public GitHub repo
(after key rotation); website integration in the Flask repo.

---

## 4. Open risks

| Risk | Impact | Mitigation |
|---|---|---|
| NYT licence (no ML training; no sharing of cached content; non-commercial) | Breach → key revoked, takedown, reputational damage with the target audience | Rules in 1.3 and CLAUDE.md; no training on NYT text; NYT data never leaves `data/` except the stated annotator exception; licence check in Phase 10 |
| Grey areas: "software product" wording; temperature scaling; ≤ 400 abstracts sent to a hosted 70B | Ambiguous reading of clauses 1.e(ii)–(iii); no written confirmation from NYT | Limits in 1.5 (per-request, no-retention provider, gold set only); all three disclosed in the report. Fallback: local ~14B annotator if NYT objects or the provider's retention terms are unclear |
| Single-outlet editorial bias (NYT) | The index reflects one newsroom's framing | EPU (10 papers) as the primary independent benchmark; GDELT attention share (2017+) as exploratory; report the agreement |
| GDELT coverage break (monitored universe ~8× smaller by 2026, missing days, no data before 2017) | Misleading cross-check if taken at face value | Share only (`value/norm`), breaks flagged, exploratory status; EPU is the primary independent benchmark |
| Desk/section taxonomy changes over 2015–2026 (NYT renamed desks) | Filter drops or admits different content over time | Track volume per desk per quarter; map old and new desk names explicitly |
| Lower daily volume than an aggregator | Noisier daily readings | Kalman filter weights by article count; uncertainty band shows it; weekly variants |
| Terms of use (free tier, redistribution) | Website can't show some content | Publish derived series + headlines/links with the required attribution only |
| Single human labeller | Weak ground truth | Self-agreement κ, 70B reference annotator, written guide, disagreement log |
| Small gold set (200 at start) | Wide CIs; models indistinguishable | Paired tests; extend by time spent only |
| Low statistical power (about 2,970 days; out-of-sample about 960 days; 22-day overlap ≈ 44 independent obs out of sample) | Null results likely | Pre-registered H1 at 5 days; honest reporting; deflated Sharpe |
| Reverse causality (markets drive headlines) | Spurious "prediction" | Granger both ways; VIX and lagged-return controls |
| Pascal GPU unsupported by recent PyTorch wheels | Slower runs | Pin a compatible PyTorch/CUDA build; CPU fallback; Colab |
| Laptop thermals on overnight runs | Interrupted jobs | Checkpoint and resume in every stage |
| LLM non-determinism across hardware or builds | Reproducibility | Temperature 0, pinned GGUF hash and llama.cpp version, cached outputs are the source of truth |
| HF free inference limits for the 70B reference | Reference annotator incomplete | Run in small batches over days; fall back to fewer articles |
| Keyword→sector table is hand-curated | Minor bias in the sector cross-check | Cross-check only; documented |
| SVXY exposure changed −1× → −0.5× on 2018-02-27; VXX history starts 2018-01 | S2 backtest mixes two products before 2018-03 | S2 starts 2018-03, or pre-change returns are rescaled; decided in-sample in Phase 9 and disclosed |

---

## 5. Future work
- **Options strategies** (straddles, variance-risk-premium timing) once free historical options data
  is found (check Alpha Vantage and other providers).
- **Intraday test** (minutes to hours after publication, not high-frequency): needs minute-level
  prices, verified publication times, article-level signals and realistic costs, probably on a
  faster feed than the NYT, and data after 2026-10 because 2023-2026 has been read.
- Live daily refresh (would require a licence-compatible news source).
- Full-text experiment (rejected for now: cost and licensing).
- StreetStats integration if Phase 0 shows usable history and permissive terms.
