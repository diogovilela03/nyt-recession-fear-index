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

## GPU / PyTorch ✅

- Driver 457.49 (CUDA 11.x only) → `torch==2.7.1+cu118`.
- `torch.cuda.is_available() == True`, device GeForce GTX 1050 Ti, arch list includes `sm_61`.
- 20 × (2048×2048 matmul) in 1.13 s. No driver update needed.
