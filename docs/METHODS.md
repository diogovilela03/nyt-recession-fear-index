# Methods

Each technique gets three parts: the **intuition** (why it's there), the **formula** (what the
code computes) and the **interpretation** (how to read the number). Settings live in `configs/`;
every decision and its date are in `PLAN.md`.

Notation: *t* is a NYSE trading session; *i* an article; *z* an expanding z-score.

---

## 1. Data and the trading-day calendar

**Bucketing news into sessions.**
*Intuition:* a signal at session *t* may use only news a trader could have read by that
session's close.
*Formula:* article *i* belongs to the first session whose close is at or after its publication
time. The close is 16:00 ET, or 13:00 on early-close days; weekend and holiday news rolls to
the next session. All comparisons are in UTC, so daylight-saving changes need no special case.
The Phase 9 same-day variant moves every close 30 minutes earlier (news after 15:30 goes to the
next session).
*Interpretation:* `session` is the first close at which the article was public.

**Filters.**
*Intuition:* keep the business and economy news where recession fear shows up.
*Formula:* the NYT Archive (2015-01 → 2026-10) is filtered by document type, an excluded
type-of-material list and a section allowlist; `interim/funnel.json` reports every step.

**Licensing.** NYT text is used for inference and evaluation only: no model is trained on it,
and it never leaves `data/`. The licence check (§10) enforces this.

---

## 2. Ground truth: the gold set

**Sampling.**
*Intuition:* a uniform sample gives the true share of relevant articles; an enriched sample,
stratified by quarter × section group from economy-subject articles, gives enough relevant
cases to measure stance.
*Formula:* 200 uniform + 200 enriched articles, with a fixed seed. Draw orders 1–60 are the
**dev** split (prompt and hypothesis work); the rest are **test**, scored and evaluated once.

**Labels.**
*Intuition:* each label is first whether the article is about the US growth outlook, then its
stance: fear, neutral/mixed or no fear (`docs/LABELLING_GUIDE.md`).

**Agreement (Cohen's κ).**
*Formula:* κ = (p_o − p_e) / (1 − p_e), where p_o is observed agreement and p_e the agreement
expected by chance from each rater's class shares. It is computed for relevance and for stance,
both for 50 self re-labels at least a week apart and against a 70B reference annotator.
*Interpretation:* 0 means chance and 1 means perfect; the target was κ ≥ 0.7,
lowered to 0.65 by the owner after the result was known. Measured: relevance 0.67 (n = 50), which
misses the original target, and stance 0.06 (n = 5), too few articles to measure. Disagreements
with the reference are adjudicated by the owner.

---

## 3. Models and their probabilities

Every model outputs P(relevant) (NaN for tone models) and three stance probabilities that sum
to 1.

| Model | What it is | How the probabilities arise |
|---|---|---|
| A–C | Financial tone classifiers (FinBERT, FinBERT-tone, DistilRoBERTa) | softmax over negative / neutral / positive, mapped to fear / neutral_mixed / no_fear |
| D | DeBERTa-v3-large NLI, zero-shot | P(relevant) = P(entail \| relevance hypothesis); stance = softmax over the entailment log-odds of three stance hypotheses (`prompts/zeroshot_hypotheses_v1.yaml`) |
| E | Qwen3.5-4B (llama.cpp, temperature 0) | the prompt asks for one letter (A not relevant, B fear, C neutral, D no fear); probabilities come from that token's log-probs renormalised over the four letters: P(relevant) = 1 − P(A), stance = P(B, C, D) renormalised |

*Interpretation:* E's probabilities are the model's own uncertainty about a one-word answer,
not a generated "confidence" number.

**Temperature scaling (calibration check).**
*Formula:* choose T to minimise the stance negative log-likelihood of softmax(log p / T) on dev.
T > 1 means the model was over-confident.

---

## 4. Gold-set metrics

- **Relevance F1:** harmonic mean of precision and recall for P(relevant) ≥ 0.5.
- **Stance macro-F1** (relevant articles only): the mean of per-class F1, so each class counts
  equally.
- **Brier score:** mean of Σ_k (p_k − y_k)² over the three classes (0 is perfect).
- **ECE:** across 10 confidence bins, the share-weighted mean |accuracy − confidence|.
  Reliability tables give the bins.
- **Spearman ρ** between the expected stance (P(fear) − P(no fear)) and the label order.
- **Bootstrap CIs:** 2,000 resamples of articles; 95% percentile intervals.
- **Paired tests against FinBERT (A):** a paired bootstrap of the metric difference, and
  McNemar's test on the articles exactly one model gets right.

*Interpretation:* the dev split has only 9 relevant articles, so its intervals are wide; the
test split carries the verdict.

---

## 5. Two-stage scoring (stage 2)

*Intuition:* E is slow, so it reads only the articles D rates most relevant.
*Formula:* per session, rank articles by D's P(relevant) and keep an article if
rank < cap **and** (rank < floor **or** P(relevant) ≥ threshold), with threshold 0.05, cap 15,
floor 3. These were frozen from an in-sample report, and the cap uses only that session's
articles.
*Interpretation:* every session has at least 3 E readings, and news-flood days are capped.

---

## 6. The daily index

**Article score and daily mean.**
*Formula:* s_i = P(fear)_i − P(no fear)_i ∈ [−1, 1]. The daily raw value is
y_t = Σ w_i s_i / Σ w_i with w_i = P(relevant)_i (from D for A–D, from E itself for E).
*Interpretation:* positive means the day's relevant news leans fearful.

**Effective number of articles.**
*Formula:* n_eff,t = (Σ w_i)² / Σ w_i² (Kish).
*Intuition:* the variance of a weighted mean of independent scores with common variance r is
r / n_eff. In-sample data contradicted the alternative r / Σw (PLAN Phase 6).

**Local-level Kalman filter.**
*Intuition:* the true level of fear moves slowly and each day's reading is noisy; the filter
blends today's reading with yesterday's estimate in proportion to how noisy each is.
*Formula:* state x_t = x_{t−1} + η_t, η ~ N(0, λr); observation y_t = x_t + ε_t,
ε ~ N(0, r / n_eff,t). With the prediction variance P_t⁻ = P_{t−1} + λr, the gain is
K_t = P_t⁻ / (P_t⁻ + r/n_eff,t), the update x_t = x_{t−1} + K_t (y_t − x_{t−1}), and
P_t = (1 − K_t) P_t⁻. One parameter, λ = q/r, is fitted by maximum likelihood with r
concentrated out, on sessions ≤ 2022-12-31 only, then fixed. The first observation initialises
the state. Days without articles get the prediction step only, so the band widens.
*Interpretation:* `kalman` is the **filtered** estimate (it uses data up to *t* only; it is
never smoothed with future data). The band is ±1.96 √P_t. The fitted half-lives are about 9
sessions for E and 14 for D.

**EWMA benchmark:** an exponentially weighted mean of y_t with a half-life of 10 sessions.

**Expanding z-score.**
*Formula:* z_t = (x_t − mean(x_1..x_t)) / sd(x_1..x_t), after 252 sessions.
*Interpretation:* "how unusual is fear today, judged only by the past".

**Attention share:** the mean of D's P(relevant) over all of a session's articles, i.e. how
much of the business news is about the outlook at all.

**Truncation test:** for any session t after the in-sample end, rerunning the whole pipeline on
data ≤ t reproduces the full run's value at t exactly. This is the no-look-ahead proof.

---

## 7. Predictive tests (Phase 7)

**Targets** (from the close of t): log returns t → t+h (S&P 500, GLD, TLT; h = 1, 5);
realised variance RV_{t,h} = mean daily variance over t+1..t+h; ΔVIX_{t,h} = VIX_{t+h} − VIX_t.

**Daily variance estimators.**
- Garman–Klass: σ²_GK = ½ ln(H/L)² − (2 ln 2 − 1) ln(C/O)².
- Primary: GK plus the squared overnight gap ln(O_t / C_{t−1})².
- Robustness: plain GK and squared close-to-close returns.
- Prices are dividend-adjusted SPY.

*Interpretation:* range-based estimators use the whole day's path, so they are less noisy than
squared returns.

**Predictive regressions with Newey–West errors.**
*Formula:* y_{t,h} = a + b·fear_t + c·controls_t + e, with controls r_t, VIX_t, the term spread
(T10Y3M) and the credit spread (BAA10Y). Fear is scaled by its in-sample SD. Standard errors
are HAC with max(h, 5) lags, because overlapping h-day targets are autocorrelated.
*Interpretation:* b is the move in the target per 1 SD of fear, holding the controls fixed.
**Rank IC** (Spearman ρ of fear with the target) is reported alongside.

**HAR-RV with VIX: the H1 test.**
*Formula:* log RV_{t,h} = β₀ + Σ_w β_w log RV̄_w(t) + β_v log VIX²_t [+ β_f fear_t] + e, with
w ∈ {1, 5, 22} sessions. The variance forecast is exp(fitted) × mean(exp(residual)) (Duan's
smearing). At origin t the regression is refitted on every row whose target window has ended by
t (an expanding window).
*Interpretation:* HAR captures volatility persistence; VIX adds the market's own forecast. Fear
helps only if it improves on both.

**QLIKE loss and the Diebold–Mariano test.**
*Formula:* QLIKE = RV/F − ln(RV/F) − 1. With d_t = QLIKE_base − QLIKE_fear,
DM = mean(d) / √(Newey–West long-run variance(d) / n), with h−1 lags and the
Harvey–Leybourne–Newbold small-sample correction; p is one-sided (fear forecasts better).
*Interpretation:* QLIKE is robust to noise in the measured RV. A positive DM means adding fear
lowered the loss.

**Granger tests.**
*Formula:* the F-test that p = 5 lags of X add nothing to an AR(p) of Y. It is run both ways
between daily changes of the index and SPX returns, log daily variance and daily ΔVIX.
*Interpretation:* "X helps predict Y beyond Y's own past", not causality.

**Holm correction.**
*Formula:* sort the m exploratory p-values ascending; the adjusted p_(k) is
max_{j≤k} min(1, (m − j + 1) p_(j)). It is applied within each model; the pre-registered H1 is
never adjusted.
*Interpretation:* it controls the chance of any false positive across the family.

**External validation:** Pearson and Spearman correlations of each index with VIX and with a
22-session mean of EPU, NYT attention vs GDELT recession attention (2017+), and correlations
across models, on levels and on 22-session changes.

---

## 8. Sectors and H2 (Phase 8)

**Soft sector tags.**
*Formula:* E answers one letter (A–K, the GICS sectors; L economy-wide), and p_ik is that
letter's probability. An article adds w_i p_ik s_i to sector k's fear sum and p_ik to its
volume.
**Weekly series:** EWM (4-week half-life) of the fear sums divided by the EWM of the weight
sums. It's causal, and empty weeks keep the last level. A sector is kept only if its in-sample
volume averages ≥ 0.5 articles a week.
**Keyword cross-check:** the share of E's confident tags (top letter ≥ 0.5) that carry a
matching NYT subject term (a curated table).
**H2:**
*Formula:* (XLY − XLP log return over the next h weeks) = a + b·fear(week end) + controls,
with HAC errors, and a one-sided p for b < 0. The primary horizon is 1 week.

---

## 9. Backtests (Phase 9)

**Accounting.**
*Formula:* weights chosen at the close of t trade at the close of t+1 (same-day variant: the
close of t), so they earn returns from t+2 (or t+1). The net return is Σ_a w_a r_a − Σ_a c_a |Δw_a|,
with per-side costs c (SPY 1 bp, SVXY/VXX 10 bp). Cash earns the previous day's 3-month T-bill
rate / 252. SVXY returns before 2018-02-27 are halved, so the whole sample is −0.5×.

**Rules** (z = the fear z-score):
- **S1:** T-bills when z > 1, SPY otherwise.
- **S2:** SVXY while z < 0 and z_t ≤ z_{t−5}.
- **C1/C2** (9b, contrarian): SPY/SVXY for 22 sessions after z > 1 and z_t < z_{t−5}.
- **Walk-forward S1:** each January, the threshold in {0.5, 1, 1.5} with the best trailing
  Sharpe.
- **Weekly variants:** decide on a week's last session only.

**Metrics.**
- **Sharpe** = mean(excess) / sd(excess) × √252, where excess is net return minus T-bills.
- **Sortino** uses the downside deviation √mean(min(excess, 0)²) instead of the sd.
- **Max drawdown** is the largest fall of compounded wealth from a peak.

**Random benchmark.**
*Formula:* 300 two-state Markov paths with the strategy's own probabilities of staying in and
out, so turnover and time in the market match.
*Interpretation:* the share of random paths a strategy beats says whether its timing beats luck
at the same activity level.

**Deflated Sharpe ratio** (Bailey and López de Prado).
*Formula:* DSR = Φ( (SR − SR₀) √(T−1) / √(1 − γ₃ SR + (γ₄−1)/4 · SR²) ), where SR is the
per-period Sharpe, γ₃ and γ₄ are the skewness and kurtosis of returns, and
SR₀ = √V[SR_trials] ((1−γ) Φ⁻¹(1 − 1/N) + γ Φ⁻¹(1 − 1/(N e))) is the best Sharpe expected from
N unskilled trials (γ is the Euler–Mascheroni constant). N counts every distinct variant in the
variant log.
*Interpretation:* the probability that the true Sharpe beats what N tries would produce by luck;
convention asks for ≥ 0.95.

---

## 10. Reproducibility and licence controls

- `data/raw/` is written once; everything else rebuilds from it plus `configs/` and the CLI.
- Score rows carry the model revision and prompt version. Prompts are versioned files, and
  LLMs run at temperature 0.
- The gold test split and the out-of-sample period are each read once, in runs logged in
  `data/processed/final_runs.jsonl`. The out-of-sample run covers Phases 7–9 together.
- **Licence check:** every NYT headline and abstract is fingerprinted as runs of 8 consecutive
  words, plus whole headlines of 5+ words. Git-tracked files, the exports and the notebook are
  scanned. A finding names the file, line and article id, never the text. The only exception is
  the ≤ 30 approved event headlines, with their links, in `events.json`.
