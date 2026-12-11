"""Tables and charts for notebooks/report.ipynb, from cached artifacts only (no network, no
models, no article text)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

MODEL_LABELS = {
    "A": "A FinBERT",
    "B": "B FinBERT-tone",
    "C": "C DistilRoBERTa",
    "D": "D DeBERTa zero-shot",
    "E": "E Qwen3.5-4B",
    "E8": "E8 Qwen3-8B",
}


class Artifacts:
    """Paths into the data directory; every read is a cached file."""

    def __init__(self, data_dir: Path) -> None:
        self.data = data_dir
        self.processed = data_dir / "processed"
        self.eval = self.processed / "eval"

    def json(self, name: str) -> dict | None:
        path = self.eval / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def table(self, name: str) -> pd.DataFrame | None:
        path = self.eval / f"{name}.parquet"
        return pd.read_parquet(path) if path.exists() else None

    def daily(self, key: str) -> pd.DataFrame:
        return pd.read_parquet(self.processed / f"daily_{key}.parquet").set_index("session")

    def final_runs(self) -> list[str]:
        path = self.processed / "final_runs.jsonl"
        if not path.exists():
            return []
        return [json.loads(ln)["kind"] for ln in path.read_text().splitlines() if ln.strip()]


def status(art: Artifacts) -> pd.DataFrame:
    logged = set(art.final_runs())
    rows = [
        ("Gold test split scored", "score_gold_test"),
        ("Gold test split evaluated", "evaluate_gold_test"),
        ("Out-of-sample market run (H1, H2, sectors, backtests)", "market_oos"),
    ]
    return pd.DataFrame({"step": [r[0] for r in rows], "logged": [r[1] in logged for r in rows]})


def funnel(art: Artifacts) -> pd.DataFrame:
    stages = json.loads((art.data / "interim" / "funnel.json").read_text())["stages"]
    return pd.DataFrame(stages)


def gold_table(art: Artifacts, split: str = "dev") -> pd.DataFrame | None:
    report = art.json(f"gold_{split}.json")
    if report is None:
        return None
    rows = []
    for key, m in report["models"].items():
        rel = m.get("relevant", {})
        rows.append(
            {
                "model": MODEL_LABELS.get(key, key),
                "relevance_f1": m.get("relevance_f1"),
                "relevance_f1_ci": m.get("relevance_f1_ci"),
                "stance_macro_f1": rel.get("macro_f1"),
                "stance_macro_f1_ci": rel.get("macro_f1_ci"),
                "brier": rel.get("brier"),
                "ece": rel.get("ece"),
                "spearman": rel.get("spearman"),
            }
        )
    out = pd.DataFrame(rows)
    out.attrs = {"n": report["n_articles"], "n_relevant": report["n_relevant"]}
    return out


def index_figure(art: Artifacts, keys=("E", "D"), in_sample_end: str = "2022-12-31"):
    fig, axes = plt.subplots(len(keys) + 1, 1, figsize=(11, 2.6 * (len(keys) + 1)), sharex=True)
    for ax, key in zip(axes, keys, strict=False):
        d = art.daily(key)
        ax.fill_between(d.index, d["kalman_lo"], d["kalman_hi"], color="tab:red", alpha=0.15, lw=0)
        ax.plot(d.index, d["kalman"], color="tab:red", lw=1)
        ax.set_ylabel(MODEL_LABELS[key].split(" ", 1)[1], fontsize=9)
        ax.axhline(0, color="grey", lw=0.5)
    att = art.daily("D")["attention"]
    axes[-1].plot(att.index, att.rolling(22, min_periods=5).mean(), color="tab:blue", lw=1)
    axes[-1].set_ylabel("attention share\n(22-session mean)", fontsize=9)
    for ax in axes:
        ax.axvline(pd.Timestamp(in_sample_end), color="black", ls="--", lw=0.8)
    axes[0].set_title("Filtered fear index (95% band); dashed line = end of the in-sample period")
    fig.tight_layout()
    return fig


def h1_table(art: Artifacts, mode: str = "insample") -> pd.DataFrame | None:
    tests = art.table(f"market_{mode}_tests")
    if tests is None:
        return None
    cols = ["model", "target", "stat", "p", "qlike_base", "qlike_fear", "n"]
    return tests[tests["is_h1"]][cols].reset_index(drop=True)


def family_pivot(art: Artifacts, family: str, value: str = "stat", mode: str = "insample"):
    tests = art.table(f"market_{mode}_tests")
    if tests is None:
        return None
    sub = tests[tests["family"] == family]
    return sub.pivot(index="target", columns="model", values=value)


def validation_table(art: Artifacts) -> pd.DataFrame | None:
    """In-sample correlations with the out-of-sample ones alongside (if they exist)."""
    insample, oos = (art.table(f"market_{m}_validation") for m in ("insample", "oos"))
    if insample is None or oos is None:
        return insample
    return insample.merge(oos, on=["left", "right"], how="left", suffixes=("_in", "_oos"))


def h2_table(art: Artifacts, mode: str = "insample") -> pd.DataFrame | None:
    tests = art.table(f"sectors_{mode}_tests")
    if tests is None:
        return None
    cols = ["model", "target", "horizon", "coef", "stat", "p", "n"]
    return tests[tests["is_h2"]][cols].reset_index(drop=True)


def top_variants(art: Artifacts, mode: str = "insample", n: int = 10) -> pd.DataFrame | None:
    """The fear variants with the highest deflated Sharpe ratio."""
    v = art.table(f"backtest_{mode}_variants")
    if v is None:
        return None
    cols = ["variant", "sharpe", "max_drawdown", "deflated_sharpe", "sharpe_minus_vix"]
    return v[v["kind"] == "fear"].nlargest(n, "deflated_sharpe")[cols]


def backtest_pivot(art: Artifacts, mode: str = "insample", value: str = "sharpe"):
    v = art.table(f"backtest_{mode}_variants")
    if v is None:
        return None
    daily = v[(v["rebalance"].isin(["daily", "none"])) & (v["timing"] == "next_close")]
    return daily.pivot_table(index="strategy", columns="model", values=value)


def sharpe_figure(art: Artifacts, mode: str = "insample"):
    pivot = backtest_pivot(art, mode)
    if pivot is None:
        return None
    fig, ax = plt.subplots(figsize=(11, 3.5))
    strategies = [s for s in pivot.index if s not in ("SPY", "SVXY")]
    pivot.loc[strategies].drop(columns="buy_hold", errors="ignore").plot.bar(ax=ax, width=0.8)
    for asset, style in (("SPY", "--"), ("SVXY", ":")):
        if asset in pivot.index:
            ax.axhline(
                pivot.loc[asset, "buy_hold"],
                color="black",
                ls=style,
                lw=1,
                label=f"{asset} buy-and-hold",
            )
    ax.set_ylabel("Sharpe (net, vs T-bills)")
    period = "in-sample" if mode == "insample" else "out-of-sample"
    ax.set_title(f"Daily, next-close variants by strategy and signal ({period})")
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    return fig
