# Labelling guide — recession fear (v1, APPROVED by Diogo 2026-11-19)

This guide is frozen before any labelling starts (PLAN.md 1.2, 1.5). Changing it after approval
means a new version (`v2`), a note in the change log below, and re-labelling whatever the change
affects. The guide version is stored with every label.

## 1. What you label

- **Unit:** the headline + abstract shown in the labeller, which is exactly what the models see.
  Do not open the link, and do not use what you know happened afterwards: label what *this text*
  says, as of its own date.
- **Two questions, in order:**
  1. **Relevant?** `yes` / `no`
  2. **If relevant, stance:** `fear` / `neutral_mixed` / `no_fear`
- Optional: tick **unsure** when you hesitate between two answers, and write a short **note**
  explaining why (your own words, see section 6).

## 2. Relevant: is the article about the US growth outlook?

**Yes** when the text says something about the direction of **US economic activity** now or over
the next ~12 months: output/GDP, jobs and unemployment, layoffs across the economy, consumer
spending, business investment, housing activity, credit conditions as they affect growth, or
recession risk explicitly.

**Also yes** when one of these topics is **explicitly linked to US growth** in the text:

| Topic | Relevant only if the text links it to US growth / jobs / recession |
|---|---|
| Inflation, the Fed, interest rates | e.g. "rate rises could tip the economy into a downturn"; see the rule below |
| Tariffs, trade, government shutdowns, fiscal policy | e.g. "tariffs are expected to slow hiring" |
| A company or sector | e.g. "trucking slump seen as a sign of a broader slowdown" |
| Stock, bond or oil markets | e.g. "stocks fell on fears of a recession" |
| Non-US economies (China, Europe…) | e.g. "Europe's slump could drag on US exports and growth" |

**Inflation and Fed stories (D1): it depends on what the inflation or Fed comments say.**
- **Relevant** when the comments bear on US growth, jobs or recession risk, even briefly or
  implicitly: the Fed cites a cooling labour market, officials say rates are hurting (or not
  hurting) hiring, a "soft landing" or "hard landing" is discussed, inflation is said to be
  squeezing consumer spending, stagflation is raised.
- **Not relevant** when the comments are only about prices or the rate path: "CPI rose 0.3%",
  "Fed holds rates; inflation still sticky", "markets now expect two cuts this year".

**No** for everything else, including:
- Inflation, Fed or rate stories whose comments stay on prices or the rate path (rule above).
- Company, deal or sector news not tied to the US economy.
- Market moves with no macro explanation, or explained by non-growth causes.
- **History or long-run pieces** (the 2008 crisis, productivity in 2040) unless they draw a lesson
  for the outlook in the next ~12 months.
- Personal finance advice, politics, culture, sport, profiles, unless the text is about the US
  growth outlook itself.

## 3. Stance (only when relevant)

Judge the **framing of the article**, not your own view and not what happened later. Quoted
views count when the article presents them as its main point. In opinion pieces, use the
author's view.

| Stance | Use when the text, on balance… |
|---|---|
| `fear` | expresses or reports a perceived risk that the US is in, or will enter, a recession or a clear slowdown within ~12 months; or presents growth deterioration as a warning sign (contraction, rising unemployment, widespread layoffs, consumer or business retrenchment, yield-curve inversion as a warning, "hard landing", an earnings recession blamed on the economy) |
| `no_fear` | presents the US economy as resilient or improving, or recession risk as low or falling ("soft landing", strong hiring, spending holds up, "recession fears fade") |
| `neutral_mixed` | is relevant but balanced (both sides weigh about equally), purely descriptive with no direction, or the direction is unclear |

Tie-breakers:
- **Headline and abstract disagree:** go by the overall gist; if they truly pull in opposite
  directions, `neutral_mixed`.
- **Denials count against fear:** "Recession? Not so fast" → `no_fear`.
- **Hedged fear is still fear** when the risk is the point of the article ("economists warn the
  odds of a downturn are rising, though a recession is not yet certain").
- **Good news with a warning attached:** pick the side the article emphasises; if neither,
  `neutral_mixed`.
- **Strength is not labelled.** "Mild worry" and "panic" are both `fear`.

## 4. Worked edge cases (synthetic examples written for this guide, not NYT text)

| # | Headline + abstract (synthetic) | Relevant | Stance | Why |
|---|---|---|---|---|
| 1 | "Hiring Slows Sharply as Employers Pull Back. — Payrolls grew by the smallest amount in two years and unemployment ticked up." | yes | fear | Jobs deteriorating, framed as a pullback |
| 2 | "Economy Adds 300,000 Jobs, Easing Recession Worries." | yes | no_fear | Explicitly says fears are easing |
| 3 | "Consumer Prices Rise 0.3% in March. — Gasoline and rent drove the increase." | no | — | Inflation with no growth link |
| 4 | "Fed Signals More Rate Increases, Raising Risk of a Downturn." | yes | fear | Fed policy linked to growth damage |
| 5 | "Fed Cuts Rates as Inflation Cools; Officials Say Economy Remains Solid." | yes | no_fear | Growth link present, framed as solid |
| 5a | "Fed Holds Rates, Noting the Job Market Has Started to Cool." | yes | fear | The Fed comment is about jobs weakening |
| 5b | "Markets Now Expect Two Rate Cuts This Year After Mild Inflation Data." | no | — | Only the rate path and prices |
| 5c | "Prices Keep Climbing, and Shoppers Are Cutting Back." | yes | fear | Inflation linked to consumer retrenchment |
| 6 | "Tech Giant Lays Off 5% of Staff After Weak Ad Sales." | no | — | Company news not tied to the US economy |
| 7 | "Layoffs Spread Beyond Tech to Retail and Manufacturing, Signaling a Wider Slowdown." | yes | fear | Explicitly economy-wide |
| 8 | "Stocks Slide as Investors Fear a Recession." | yes | fear | Market move attributed to recession fear |
| 9 | "Stocks Fall After Chipmaker's Earnings Miss." | no | — | Market move, no macro explanation |
| 10 | "China's Slowdown Deepens. — Factory output fell for a third month." | no | — | Non-US, no link to US growth |
| 11 | "Europe's Slump Threatens American Exporters and Could Weigh on US Growth." | yes | fear | Non-US linked to US growth |
| 12 | "Is a Recession Coming? Economists Are Split. — Some point to the inverted yield curve; others to strong spending." | yes | neutral_mixed | Both sides weigh equally |
| 13 | "Ten Years After the Crisis, Lessons From 2008." — retrospective with no view on the outlook | no | — | History piece, no near-term outlook |
| 14 | "Recession? Not So Fast, Say Forecasters Who See Growth Holding Up." | yes | no_fear | Denial of fear |
| 15 | "New Tariffs Could Cost Thousands of Jobs, Economists Warn." | yes | fear | Trade policy linked to jobs |
| 16 | "GDP Grew 2.1% in the Second Quarter. — The figure matched forecasts." | yes | neutral_mixed | Growth data, no framing either way |
| 17 | "How to Recession-Proof Your Budget." — personal finance tips | no | — | Advice piece, not about the outlook itself |

## 5. Process

- **Order:** label in the draw order shown by the labeller. The first 60 are the **dev** split,
  from #61 on the **test** split. Start with 200 in total; extend only based on time spent, never
  on model results.
- **Blind:** the labeller never shows model scores. It shows section and headline + abstract;
  the publication date is hidden by default to limit hindsight (see decision D2).
- **Re-label:** 50 articles drawn at random from those already labelled, re-labelled **at least
  7 days** after their first label, without seeing the first label. Target **Cohen's κ ≥ 0.7** on
  relevance and on stance; below that, revise the guide (new version) and re-label.
- **Reference annotator:** a ~70B open model labels the same gold set with this guide as its
  prompt (PLAN.md 1.5). Disagreements with your labels are adjudicated by you and logged.
- **Adjudication:** each disagreement is shown with the two labels as *Option A* and *Option B*,
  without saying which is yours; pick the label this guide gives, which may be a third one.
  Articles in the re-label set are adjudicated only after their blind re-label, so the
  reference label can't influence it. The gold set is your first-pass label, replaced by your
  adjudication where one exists; re-labels only measure agreement.

## 6. Licence rule for notes

Labels are stored as `article_id` + labels + notes only. **Notes must be your own words: never
paste or quote headline or abstract text.** (NYT content never leaves `data/`; CLAUDE.md.)

## 7. Decisions (approved)

- **D1 — Inflation/Fed stories:** relevant depending on what the comments say about growth,
  jobs or recession risk (section 2 rule, cases 3–5c). *Agreed (Diogo: "depends on the
  inflation or Fed comments"; wording confirmed 2026-11-19).*
- **D2 — The publication date is hidden in the labeller** to limit hindsight bias. *Agreed.*
- **D3 — A clear slowdown counts as `fear`**, not only an explicit recession. *Agreed.*

## Change log

- v1 (draft, 2026-11-19): first version; D1 refined after Diogo's review (inflation/Fed
  relevance depends on what the comments say about growth); D1-D3 agreed; approved 2026-11-19.
- v1 process note (2026-11-25): blind adjudication added; the re-label set is fixed early and its
  pass opens 7 days after the first labels. Labelling rules unchanged.
