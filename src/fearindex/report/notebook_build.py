"""Source of notebooks/report.ipynb: a validation-report structure over cached artifacts.

`report notebook` rebuilds the notebook from these cells and executes it. Cells only read files
(no network, no model inference) and never print article text; final out-of-sample sections
show "pending" until that run is logged.
"""

from __future__ import annotations

import nbformat

SETUP = """\
import pandas as pd
from IPython.display import Markdown, display

from fearindex.config import Settings
from fearindex.report import figures as fg

pd.set_option("display.precision", 3)
pd.set_option("display.width", 160)
art = fg.Artifacts(Settings().data_dir)
FINAL = "market_oos" in art.final_runs()


def show(frame, empty="pending: not produced yet"):
    display(frame if frame is not None else Markdown(f"*{empty}*"))
"""

CELLS: list[tuple[str, str]] = [
    (
        "md",
        """# US recession-fear index from NYT news: validation report

This notebook reads cached artifacts only. It makes no API calls, runs no models and shows no
article text. Everything was decided on in-sample data (2015–2022); the out-of-sample period
(2023-01 to 2026-10) is read once, in a single logged run. Sections that depend on it say
*pending* until that run exists. Methods: `docs/METHODS.md`; every decision: `PLAN.md`.""",
    ),
    ("code", SETUP),
    ("md", "## 0. Status of the one-time final runs"),
    ("code", "show(fg.status(art))"),
    (
        "md",
        """## 1. Data
NYT Archive (2015-01 to 2026-10), filtered to business and economy desks. The funnel shows how
many articles each step keeps.""",
    ),
    ("code", "show(fg.funnel(art))"),
    (
        "md",
        """## 2. Models on the gold set
Human labels (relevance; stance fear / neutral-mixed / no fear). The **dev** split guided
prompt work; the **test** split is scored once, after the labelling closes. The dev split has
few relevant articles, so its confidence intervals are wide.""",
    ),
    (
        "code",
        """dev = fg.gold_table(art, "dev")
display(Markdown(f"dev split: {dev.attrs['n']} articles, {dev.attrs['n_relevant']} relevant"))
show(dev)
show(fg.gold_table(art, "test"), "test split: pending (scored once after the labelling closes)")""",
    ),
    (
        "md",
        """## 3. The daily index
Per model: the P(relevant)-weighted daily mean of P(fear) − P(no fear), filtered by a
local-level Kalman filter whose single parameter was fitted in-sample (filtered values only,
never smoothed). The bottom panel is the attention share: the mean relevance of all of a day's
articles.""",
    ),
    ("code", "fig = fg.index_figure(art)"),
    (
        "md",
        """## 4. External validation
Correlation of each index with VIX and with the EPU index (Baker, Bloom and Davis), of NYT
attention with GDELT recession attention, and between models (in-sample).""",
    ),
    ("code", 'show(art.table("market_insample_validation"))'),
    (
        "md",
        """## 5. Predictive tests (Phase 7)
**H1 (pre-registered):** the index improves 5-day realised-volatility forecasts beyond HAR +
VIX. In-sample, the forecasts are fitted on an expanding window and scored on 2019–2022. A
positive Diebold–Mariano statistic means fear helps; `p` is one-sided.""",
    ),
    (
        "code",
        """show(fg.h1_table(art))
display(Markdown("**Out-of-sample H1**"))
show(fg.h1_table(art, "oos") if FINAL else None, "pending: the final run is not logged yet")""",
    ),
    ("md", "Diebold–Mariano statistics for every volatility target (positive = fear helps):"),
    ("code", 'show(fg.family_pivot(art, "forecast"))'),
    ("md", "Return and ΔVIX regressions: Newey–West t-statistics of the fear coefficient:"),
    ("code", 'show(pd.concat([fg.family_pivot(art, "returns"), fg.family_pivot(art, "dvix")]))'),
    ("md", "Granger F-statistics in both directions (fear changes vs market series):"),
    ("code", 'show(fg.family_pivot(art, "granger"))'),
    (
        "md",
        """## 6. Sectors and H2 (Phase 8)
E tagged its relevant articles by GICS sector. A sector series is kept only with enough
volume. **H2:** fear predicts XLY − XLP over the next week with a negative sign
(one-sided `p`).""",
    ),
    (
        "code",
        """show(art.table("sectors_insample_volume"))
show(art.table("sectors_insample_crosscheck"))
tests = art.table("sectors_insample_tests")
show(tests[tests["is_h2"]][["model", "target", "horizon", "coef", "stat", "p", "n"]])""",
    ),
    (
        "md",
        """## 7. Backtests (Phase 9 and 9b)
Pre-registered rules: S1 moves SPY to T-bills when fear is high; S2 holds SVXY while fear is
low and not rising. The contrarian rules (9b, chosen after seeing in-sample results, so a
consistency check only) hold SPY (C1) or SVXY (C2) for 22 sessions after fear peaks. The
benchmarks are the same rules on VIX, buy-and-hold and turnover-matched random signals. The
deflated Sharpe ratio counts every variant ever tried.""",
    ),
    (
        "code",
        """fig = fg.sharpe_figure(art)
show(fg.backtest_pivot(art))
v = art.table("backtest_insample_variants")
show(v[v["kind"] == "fear"].nlargest(10, "deflated_sharpe")[
    ["variant", "sharpe", "max_drawdown", "deflated_sharpe", "sharpe_minus_vix"]])
show(art.table("backtest_insample_random"))
show(art.table("backtest_insample_meta"))""",
    ),
    (
        "md",
        """## 8. Limitations
- One newsroom (NYT): EPU, a 10-newspaper index, is the independent benchmark.
- The gold set is small. The test split is scored once and its confidence intervals are wide.
- 2016–2022 holds few independent fear episodes. Sharpe ratios have a standard error near
  ±0.4, and the contrarian results rest mostly on the 2019 and 2020 rebounds.
- In-sample results guided the Phase 9b rules; only the out-of-sample run can confirm them.
- NYT content is used for inference and evaluation only: no model was trained on it, and no
  article text appears in this report or the exports.""",
    ),
]


def build() -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    nb.cells = [
        nbformat.v4.new_markdown_cell(src.strip())
        if kind == "md"
        else nbformat.v4.new_code_cell(src.strip())
        for kind, src in CELLS
    ]
    return nb
