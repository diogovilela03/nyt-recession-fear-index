# Phase 0 probe results

Run date: 2026-11-18. Raw responses: `data/raw/<source>/` (successes) and
`data/raw/<source>/_errors/` (failures, never served as cache hits). Summaries: `data/probes/`.

## Alpha Vantage — `NEWS_SENTIMENT` is premium-only ❌

| Call | Params | Result |
|---|---|---|
| 1 | `economy_macro`, 2020-01 → 2022-04, `limit=1000`, `EARLIEST` | "This is a premium endpoint" |
| 2 | `economy_macro`, June-2022 week, `limit=1000` | rejected: burst limit (1 request/second) |
| 3 | `economy_macro` only, all defaults | **"This is a premium endpoint"** |

- The free key gets **no news at all**: the endpoint itself is paywalled, not a parameter.
- Free-key limits observed: **25 requests/day** and **1 request/second**.
- Calls used today: 3 of 25.
- **Consequence:** PLAN.md decision 1.3 ("Alpha Vantage is the sole source of the index") is not
  feasible on €0. A replacement source is needed (decision pending).

## NewsAPI — works, but 30 days only ⚠️

- First attempt: `401 invalid key` (the rotated key wasn't in `.env` yet). After the update:
- Inside the window: `200 ok`, `content` truncated (max 215 chars).
- 40 days back: `426` — "Your plan permits you to request articles as far back as **2026-10-17**".
- **Consequence:** confirms NewsAPI can't supply history; at most a 30-day cross-check.

## NYT Archive API — index source ✅ (revision 1)

2 calls (2015-01 and 2026-10), cached under `data/raw/nyt/`.

| | 2015-01 | 2026-10 |
|---|---|---|
| Documents in the month | 6,906 | 4,424 |
| Raw response size | 20.4 MB | 8.1 MB |
| Share with abstract | 99.9% | 97.1% |
| Share with `lead_paragraph` | 98.9% | **0%** (field removed) |
| Mean abstract length | 128 chars | 127 chars |
| Docs with a macro subject keyword | 219 (**7.1/day**) | 171 (**5.3/day**) |
| Business-desk docs | 855 | 287 |
| Timestamp format | `2015-01-01T00:03:03+0000` | `2026-10-01T00:00:49Z` |

Macro-subject docs by desk: Business (~45%), Editorial/OpEd, Upshot, National/Washington,
SundayBusiness, Foreign.

**Schema drift found (must be handled in Phase 2):**
- Keyword type names changed: `subject`/`persons`/`organizations`/`glocations` →
  `Subject`/`Person`/`Organization`/`Location`. Matching is now case-insensitive and tested.
- `lead_paragraph` is gone by 2026, so **text = headline + abstract** for all years (consistent).
- `keywords` can be `null`; internal tags (e.g. `live-detached`, `internal-disable-fab`) appear
  as Subject values and must be filtered out.
- The month file for 2026-10 contains 114 docs dated 2026-11: **de-duplicate by `_id` and assign
  by `pub_date`**, never by the file's month.
- Two timestamp formats (`+0000` and `Z`): parse both to UTC, then convert to US Eastern.
- Desk taxonomy changes (e.g. `Politics`, `Express`, `Podcasts` are new; Business volume fell from
  855 to 287 docs a month). This confirms the risk "desk taxonomy changes over time": the attention
  share must be normalised and the desk mapping made explicit.

**Sizing:** 142 months × about 8–20 MB ≈ **1.5–2.5 GB raw**. Phase 1 should store raw responses
gzip-compressed (JSON typically compresses 5–10×). At 5 requests/minute the full backfill is
about 30 minutes.

**Full-corpus survey (Phase 2, 2026-11-19; metadata only, no text read):** 662,963 docs over
142 months.
- **Section rename:** `Business Day` ends in 2024 and `Business` starts in 2025. Both map to one
  `business` group in `configs/text.yaml`.
- **Mixed-case `document_type`** (`article` and `Article`) is compared case-insensitively.
- **Timestamps** also come with fractional seconds (`.22Z`). A few docs have a year-0001
  `pub_date`; they fall outside the window and are dropped.
- **⚠️ 2026-01 is truncated at the source:** the API returned only 694 docs, all dated 1–7
  January (normal months have 3,500–4,000). It is the only month below 75% of its neighbours.
  As a result, the 16 NYSE sessions from 2026-01-08 to 2026-01-30 had no articles. This falls
  in the out-of-sample period. The endpoint comparison (next section) later showed the cut is
  at about 10:00 ET on 7 January: 58 docs that day against 146 in Article Search.
  - **Re-fetched once (2026-11-19, owner's decision; a one-off exception to "raw is never
    re-fetched"):** the API returned the same 694 docs, with identical ids, all still dated 1–7
    January. The gap is in NYT's archive itself, not in our download.
  - The original response is kept at `data/raw/nyt/_superseded/2026-01_truncated_*.json.gz`.
  - **Filled from the NYT Article Search API** (owner's decision, 2026-11-19). See the next section.
  - While the fill was pending, the gap was declared in `known_gaps` (`configs/text.yaml`).
    After the fill the list is empty, so any session with no articles fails `build-articles`.
- **Edited headlines (known look-ahead):** the archive serves each story's *current* headline and
  abstract, which may have been edited after `pub_date`. This can't be avoided with this source;
  it is disclosed in the report.
- **Phase 2 funnel (2026-11-19, with the Article Search fill):** 666,461 raw docs (662,963
  Archive + 3,498 Article Search) → 206,100 articles (204,854 Archive, 1,246 Article Search).
  The largest drops are the section allowlist (−320k), `document_type` (−61k) and excluded
  material types (−77k). Exact repeats of an earlier text (−387, recurring series templates) and
  near-duplicates (−72) are reported as separate stages. All 2,975 sessions have articles (min
  18, median 61); 28.5% opinion. January 2026 now averages 68 articles per session (December
  2025: 54, February 2026: 70).

## NYT Article Search API — fill for 2026-01-07 → 31 ✅ (Phase 2)

- **Terms:** same NYT Developer APIs terms of use as the Archive (reviewed in the terms gate
  below), so the PLAN.md 1.3 rules apply unchanged: no ML training, content stays under `data/`.
  It is enabled on the same NYT app and uses the same key and quota (5/minute, 500/day).
- **Probe (2026-11-19, 3 calls):** `begin_date = end_date = 20260108` returned 179 hits, with
  10 docs per page.
  - The docs have the same fields as the Archive: `_id`, `web_url`, `pub_date`, `headline.main`,
    `abstract`, `section_name`, `news_desk`, `type_of_material`, `document_type`, `keywords`,
    `word_count`. Hits are reported under `response.metadata.hits`.
- **Server-side section filter not used:**
  - `fq=section_name:(...)` returns 0 hits.
  - `fq=section.name:(...)` returns 23 hits, but drops the `U.S.` section, which was 6 of the
    first 10 unfiltered docs.

  So every doc is fetched and filtered locally with the same pipeline as the Archive.
- **Design:** one paged query per day (sorted oldest first), each page an immutable cache entry.
  A day fails if its pages don't add up to `metadata.hits` unique docs.
  - **Query days are UTC dates:** the 2026-01-06 query returns docs from 19:00 ET on 5
    January. Every window (US Eastern dates) is therefore queried one extra day at the end
    (`nyt_search.query_days`), so the fetch covers 2026-01-06 → 2026-02-01 (27 days).
  - **Overlap check (2026-01-06, complete in both):** 136 Archive ids, 140 Article Search ids,
    135 in both (1 Archive-only, 5 Search-only). `endpoint_overlap` in `funnel.json`.
  - **7 January is partial in the Archive:** the Archive has 58 docs dated 7 January, all
    before ~10:00 ET; Article Search has 146 spread over the whole day. The fill therefore
    starts on 7 January, not 8.
  - Only docs dated (US Eastern) 7–31 January are added. The Archive copy wins wherever both
    endpoints hold a story, and every row records its `endpoint`.
  - **Fetch (2026-11-19):** 27/27 days complete; every day's pages added up to
    `metadata.hits`, with no errors.

## Reference annotator provider — Llama 3.3 70B via DeepInfra ✅ (Phase 3)

Desk research (2026-11-19); no gold-set text sent yet. **Approved by Diogo 2026-11-19:**
`meta-llama/Llama-3.3-70B-Instruct` via DeepInfra (`reference.provider_approved` in
`configs/gold.yaml`).

- **Hugging Face router** (`router.huggingface.co`, docs/inference-providers/security): HF says it
  does not store request or response bodies when routing and does not train on user data;
  debugging logs are kept up to 30 days. It defers to each provider's own data policy and offers
  no zero-retention switch. Account-level opt-outs at a provider (ZDR toggles) are not available
  to us when HF holds the provider account, so only a provider's *default* policy counts.
- **Who serves a ~70B model through HF** (live router list `router.huggingface.co/v1/models`,
  2026-11-19; the model page's `inferenceProviderMapping` listed fewer providers):
  Llama-3.3-70B-Instruct: deepinfra, groq, novita, parasail, akashml, cloudflare, coreweave,
  featherless-ai; Qwen2.5-72B-Instruct: deepinfra, featherless-ai.
- **Default policies, from each provider's own docs:**

  | Provider | Inputs/outputs kept by default? | Training on API data | Serves ~70B via HF |
  |---|---|---|---|
  | DeepInfra (docs.deepinfra.com/account/data-privacy) | No: in memory only, not written to disk; request content not logged | No (except Google/Anthropic models) | Llama 3.3 70B, Qwen2.5-72B |
  | Fireworks | No for open models (volatile memory) | not stated | none today |
  | Groq | No by default; logs up to 30 days for abuse/reliability | not stated | Llama 3.3 70B |
  | Cerebras | Privacy policy says inputs/outputs not retained | not stated | none today |
  | Together | Yes (prompt storage on until an org admin opts out) | opt-in | none today |
  | Nebius | Yes (kept for speculative decoding until ZDR is enabled) | No | none today |
  | Scaleway, Novita, Featherless | could not be verified (pages refused automated fetch or were empty) | — | — |

- **Choice:** `meta-llama/Llama-3.3-70B-Instruct` via **DeepInfra**, pinned in the request
  (`model: "meta-llama/Llama-3.3-70B-Instruct:deepinfra"`, so the router never falls back to
  another provider). HF commit `6f6073b4…` recorded as `model_rev` (weights are provider-hosted,
  so the revision documents the model card, not the served bytes; DeepInfra may serve reduced
  precision). Licence: Llama 3.3 Community License (gated on HF: the token's account must accept
  it); outputs are used only for evaluation; the report credits "Built with Llama".
- **Price** (router list, 2026-11-19): $0.10 / $0.32 per M input / output tokens. A full run is
  ~0.44M input + ~6k output tokens, about $0.05. (Qwen2.5-72B on DeepInfra: ~$0.16; Llama 3.3
  70B on Groq: ~$0.26.)
- **Run rules (enforced in code):** at most 400 articles (the drawn gold set), one request at a
  time, temperature 0, headline + abstract + section only (no date), prompt
  `prompts/reference_annotator_v1.txt` (frozen; edits need a new version), labels stored as ids +
  labels + model/prompt hashes only, no raw replies, errors without response bodies.

## Guardian Open Platform — dropped on its terms ❌ (revision 2)

Probed first (numbers below kept for the record), then dropped once the terms were read (see
the terms gate). The cached responses must be deleted within 24 h of fetching (clause 5).
**Only these summary counts are kept; no Guardian content.**

6 calls (2 weeks × 3 filters), cached under `data/raw/guardian/`.

| Filter | 2015-06 week | 2026-10 week | Production office |
|---|---|---|---|
| `section=business` + `production-office=us` | 7 (1.0/day) | 2 (0.3/day) | US |
| `tag=business/economics` | 51 (7.3/day) | 15 (2.1/day) | mostly UK |
| `tag=business/useconomy` | 7 (1.0/day) | 6 (0.9/day) | mostly US |

- US-focused Guardian coverage was about **1 article/day**: thin even before the terms issue.

## GDELT DOC 2.0 API — usable from 2017, with caveats ⚠️ (revision 2)

**Terms** (gdeltproject.org/about.html, fetched 2026-11-18): free for any academic, commercial or
governmental use; redistribution allowed; **must cite the GDELT Project and link to
https://www.gdeltproject.org/**. No restriction on derived statistics or ML tooling. ✅

Query: `(recession OR "economic slowdown") sourcecountry:US sourcelang:english`, mode
`timelinevolraw` (daily matching-article counts + `norm` = total articles monitored that day).

| Window | Result | Matches/day | Monitored/day (`norm`) | Share |
|---|---|---|---|---|
| 2015-01 | ❌ `Invalid query start date.` | — | — | — |
| 2017-06 | ✅ 30 daily points | ~885 | ~627,000 | 0.14% |
| 2026-10 | ⚠️ only **18 of 31 days** returned | ~30 | ~80,000 | 0.04% |
| 2026-10 tone | ❌ HTTP 429 (rate limit), not retried further | — | — | — |

Findings:
- **History starts 2017-01** (DOC API), so GDELT covers 2017-01 → 2026-10: most of in-sample and
  all of out-of-sample. 2015–2016 have no GDELT cross-check.
- **Large coverage break**: GDELT's monitored universe shrank about 8×, and the matching share
  fell about 3.7×, between 2017 and 2026; recent months also have **missing days**. Raw counts are
  unusable; only the share (`value / norm`) is meaningful, and even it has a likely structural
  break from the change in outlet mix.
- **Rate limit is stricter than documented**: sustained 429s at 6 s and 10 s spacing. The client
  now uses 20 s spacing + 90 s backoff (4 attempts) and resumes from cache. The 118-month backfill
  (2026-11-18/19) took six resumed runs.
- **Backfill result:** 118/118 months, 3,591 days, 45 missing days (2017-12: 2, 2020-10: 1,
  2023-03: 1, 2025-06: 16, 2025-07: 1, 2026-07: 4, 2026-09: 7, 2026-10: 13). Missing days are
  kept as NaN, never zero. Yearly median share: about 0.11% in 2017–18, peaks of 0.30% (2020) and
  0.25% (2022), then 0.04% in 2026. The downtrend reflects the coverage break above, not falling fear.
- **Decision:** GDELT is demoted to an **exploratory** cross-check (attention share, 2017+, with
  breaks flagged). **EPU is the primary independent news benchmark.** GDELT tone is optional.

## FRED — all planned series available ✅

| Series | First observation served | Last | Note |
|---|---|---|---|
| VIXCLS | 1990-01-02 | 2026-11-17 | |
| T10Y3M | 1982-01-04 | 2026-11-17 | |
| T10Y2Y | 1976-06-01 | 2026-11-17 | |
| BAA10Y | 1986-01-02 | 2026-11-16 | credit-spread control |
| **BAMLH0A0HYM2** | **2023-11-20** | 2026-11-17 | ICE licence: rolling ~3 years only → **exploratory only**, not a control |
| USEPUINDXD | 1985-01-01 | 2026-11-17 | daily EPU |
| DTB3 | 1954-01-04 | 2026-11-16 | T-bill (cash leg) |
| ICSA | 1967-01-07 | 2026-11-07 | weekly |
| SAHMREALTIME | 1959-12-01 | 2026-10-01 | monthly |
| NFCI | 1971-01-08 | 2026-11-13 | weekly |
| UMCSENT | 1952-11-01 | 2026-09-01 | monthly |
| UNRATE | 1948-01-01 | 2026-10-01 | monthly |

**Decision:** `BAA10Y` replaces HY OAS as the credit-spread control.

## Prices — Yahoo Finance via yfinance ✅ (Phase 1)

- **Terms:** Yahoo data is for personal use. Raw prices stay under `data/` and are never
  redistributed; only derived statistics (returns, volatility, backtest results) are published.
- Downloaded 2014-01-02 → 2026-11-17 (`snapshot_end`), unadjusted OHLC + Adj Close, one immutable
  parquet snapshot per ticker (`data/raw/prices/`). 18 tickers, 55,713 rows.
- **Late starts:** `VXX` from **2018-01-25** (the current VXX replaced the original ETN in 2018),
  `XLRE` from 2015-10-08, `XLC` from 2018-06-19.
- **SVXY changed exposure on 2018-02-27, from −1× to −0.5× short VIX futures.** Returns before
  and after aren't comparable, so the S2 backtest must either start after the change or rescale.
  Decided in Phase 9 (in-sample), recorded in PLAN risks.
- `^VIX` has 2 more rows than SPY (Cboe published on days NYSE was closed); Phase 2's NYSE
  calendar decides which rows are trading days.

## StreetStats — dropped ❌

- `robots.txt`: `Disallow:` (empty — crawling allowed).
- `/api/daily/treasuries`, `/api/daily/index/latest`, `/api/rates/corporates/summary`:
  all **401 Unauthorized** without a browser session.
- Using a browser session token would mean working around access control on an undocumented
  API, so it fails the rule "documented access + permissive terms". The data is also redundant
  with FRED (Treasuries, corporate spreads).

## Terms gate (PLAN 1.3) — done 2026-11-18 ✅

Neither terms page could be fetched automatically; Diogo pasted both in full. Reading of the text
(not legal advice):

**NYT Developer API terms of use**
| Clause | Content (paraphrased) | Decision |
|---|---|---|
| 1.e(i) | No commercial use | Research + portfolio: OK |
| 1.e(ii) | No using content to develop a software product or **train an ML/AI system** | **Distillation dropped.** Inference + evaluation only. Grey areas: "software product" wording, temperature scaling |
| 1.e(iii) | No providing archived/cached datasets containing content to others | NYT data never leaves `data/`; gold labels stored as IDs; website shows ~20–30 event headlines + links only. **Exception (grey area, Diogo's choice):** ≤ 400 gold-set headlines + abstracts sent per request to a hosted 70B reference annotator via a no-retention provider |
| 1.b | Follow the branding/attribution guidelines | Attribution on the site |
| 1.d | Register the app to confirm acceptable use | API key registered 2026-11-18; no separate acceptable-use confirmation requested. Grey areas are disclosed in the report instead |
| — | Storage | No time limit in the API terms. The incorporated NYTimes.com Terms of Service were not reviewed |

**Guardian Open Platform terms**
| Clause | Content (paraphrased) | Decision |
|---|---|---|
| 5 | Delete or refresh all content at least every 24 h | Incompatible with any historical store |
| 6(g)(i) | No ML/AI use; no text and data mining to generate patterns, trends or correlations | Incompatible with the project's core |
| Access page | Sentiment analysis and text/data mining require a commercial key | Confirms the above |
| → | | **Dropped.** All 6 cached probe responses deleted 2026-11-18 (within 24 h); only counts kept |

## Model E runtime — llama.cpp Vulkan on the GTX 1050 Ti ⚠️ (Phase 4, 2026-11-26)

- **Model (Diogo's choice):** Qwen3.5-4B (Apache 2.0), fallback Qwen3-4B-Instruct-2507 (Apache
  2.0). Qwen publishes no GGUF of either, so the weights are Unsloth's conversion
  `unsloth/Qwen3.5-4B-GGUF` @ `e87f176479d0`, file `Qwen3.5-4B-Q4_K_M.gguf` (2.74 GB), stored in
  git-ignored `tools/models/`.
- **Runtime:** official llama.cpp Windows Vulkan build `b12600` (2026-11-20,
  `llama-b12600-bin-win-vulkan-x64.zip`, SHA-256 verified against the GitHub release), in
  git-ignored `tools/llama.cpp/`. Current CUDA builds need CUDA 12+, which driver 457.49 lacks;
  the Vulkan build needs no driver change and lists the 1050 Ti (3.66 GB free).
- **Offload limit:** loading with more than 16 of the model's layers on the GPU fails with
  `vk::Queue::submit: ErrorDeviceLost` (VRAM is not the limit: 2.5 GiB of weights on a 4 GB card),
  most likely the old driver's Vulkan support. 16 layers work.
- **Speed (`llama-bench`, Q4_K_M):**

  | GPU layers | Prompt (tokens/s) | Generation (tokens/s) |
  |---|---|---|
  | 0 | 121 | 7.4 |
  | 8 | 128 | 9.6 |
  | 12 | 132 | 10.2 |
  | 16 | 132 | 11.7 |
  | 20+ | device lost | — |

- **What it means:** the gold set (≤ 400 articles) runs in well under an hour. Phase 5 (~45–60k
  articles) needs the shared prompt prefix cached (llama-server prompt caching), so each article
  costs only its own ~100 tokens plus a short answer: roughly 1–2 s per article, about one day
  in total. A newer NVIDIA driver (580 series, still supports Pascal) would likely allow full
  offload or the CUDA build and be several times faster; that is Diogo's call (system change).
- **Driver kept (Diogo, 2026-11-26).** Scoring design that makes this fast enough: one request per
  article, answer limited to **one token** (a letter A-D), class probabilities from that token's
  log-probabilities, the ~900-token instructions cached by llama-server. Measured: **0.84 s per
  article** with a warm cache (server start ~17 s); the 60 dev articles took 72 s. Phase 5 at
  ~50k articles is therefore ~12 hours.

- **Size comparison model (E8, 2026-11-26):** Qwen3-8B (Apache 2.0), Unsloth GGUF
  `unsloth/Qwen3-8B-GGUF` @ `a6adef130ffb`, `Qwen3-8B-Q4_K_M.gguf` (5.03 GB), same runtime and
  prompt as E. Its layers are larger, so the device-lost limit comes earlier: 10 GPU layers work,
  12+ fail. About 1.5 s per article (60 dev articles in 105 s including server start), so it is
  used on the gold set only, as PLAN 1.4 intends.

## GPU / PyTorch ✅

- Driver 457.49 (CUDA 11.x only) → `torch==2.7.1+cu118`.
- `torch.cuda.is_available() == True`, device GeForce GTX 1050 Ti, arch list includes `sm_61`.
- 20 × (2048×2048 matmul) in 1.13 s. No driver update needed.
