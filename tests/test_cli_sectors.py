"""Phase 8 CLI: which articles get tagged, `score sectors` (fake tagger), `evaluate sectors`
in-sample (never reads later prices) and the final run (market + sectors, logged once)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tests.test_cli_aggregate import MCFG, scored_dir  # noqa: F401  (fixture)
from typer.testing import CliRunner

from fearindex import cli, cli_backtest, cli_market, cli_sectors
from fearindex.backtest_config import RandomConfig, load_backtest_config
from fearindex.config import Settings
from fearindex.evaluation_config import load_evaluation_config
from fearindex.models.base import ScoreStore
from fearindex.models.gold import model_id_of
from fearindex.sectors.tags import tag_store, tagger_id
from fearindex.sectors_config import load_sectors_config

runner = CliRunner()
SCFG = load_sectors_config()
ECFG = load_evaluation_config().model_copy(update={"models": ("D", "E"), "attention_model": "D"})
BCFG = load_backtest_config().model_copy(
    update={"models": ("D", "E"), "random": RandomConfig(n=3, seed=0)}
)
TICKERS = ("^GSPC", "SPY", "GLD", "TLT", "SVXY", "VXX", *(s.etf for s in SCFG.sectors.values()))
VXX_START = pd.Timestamp("2018-01-25")
SNAPSHOT = pd.Timestamp("2026-11-17").date()


def test_relevant_articles_are_the_stage2_selection_above_the_cut(scored_dir: Path) -> None:  # noqa: F811
    settings = Settings(_env_file=None, data_dir=scored_dir)
    out = cli_sectors.relevant_articles(settings, MCFG, SCFG)
    e = ScoreStore(scored_dir / "processed" / "scores", "E").current(model_id_of("E", MCFG))
    extras = set(e["article_id"].iloc[-5:])  # the fixture's five articles outside stage 2
    assert out["p_relevant"].ge(SCFG.min_relevance).all() and not extras & set(out["article_id"])
    chosen = e[~e["article_id"].isin(extras)]
    assert len(out) == int((chosen["p_relevant"] >= SCFG.min_relevance).sum())


def _prices(sessions: pd.DatetimeIndex, rng, poison_after=None) -> pd.DataFrame:
    frames = []
    for ticker in TICKERS:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(sessions))))
        open_ = close * np.exp(rng.normal(0, 0.003, len(sessions)))
        spread = np.abs(rng.normal(0, 0.006, len(sessions)))
        frames.append(
            pd.DataFrame(
                {
                    "ticker": ticker,
                    "date": sessions,
                    "open": open_,
                    "high": np.maximum(open_, close) * (1 + spread),
                    "low": np.minimum(open_, close) * (1 - spread),
                    "close": close,
                    "adj_close": close,
                    "volume": 1,
                }
            )
        )
    out = pd.concat(frames, ignore_index=True)
    out = out[(out["ticker"] != "VXX") | (out["date"] >= VXX_START)]  # VXX starts in 2018
    if poison_after is not None:
        later = out["date"] > poison_after
        out.loc[later, ["open", "high", "low", "close", "adj_close"]] = np.nan
    return out


def _build(tmp_path: Path, monkeypatch, poison: bool) -> Path:
    rng = np.random.default_rng(1)
    sessions = cli_market.study_sessions(SNAPSHOT)
    interim, processed = tmp_path / "interim", tmp_path / "processed"
    interim.mkdir()
    processed.mkdir()
    cut = pd.Timestamp(ECFG.in_sample_end) if poison else None
    _prices(sessions, rng, cut).to_parquet(interim / "prices.parquet")
    pd.concat(
        [
            pd.DataFrame(
                {
                    "series_id": sid,
                    "date": sessions,
                    "value": base + rng.normal(0, 1, len(sessions)),
                }
            )
            for sid, base in (
                ("VIXCLS", 20),
                ("T10Y3M", 1),
                ("BAA10Y", 2),
                ("USEPUINDXD", 100),
                ("DTB3", 2),
            )
        ]
    ).to_parquet(interim / "fred.parquet")
    days = pd.date_range("2017-01-01", SNAPSHOT)
    pd.DataFrame(
        {"date": days, "share": rng.uniform(0, 0.01, len(days)), "missing": False}
    ).to_parquet(interim / "gdelt_attention.parquet")
    index_sessions = sessions[(sessions >= "2015-01-02") & (sessions <= "2026-10-30")]
    z_start = index_sessions >= pd.Timestamp("2016-01-04")  # an expanding z needs a year
    for key in ECFG.models:
        for name in ("daily", "daily_same_day"):
            pd.DataFrame(
                {
                    "session": index_sessions,
                    "kalman": np.cumsum(rng.normal(0, 0.02, len(index_sessions))),
                    "attention": rng.uniform(0, 0.1, len(index_sessions)),
                    "z_kalman": np.where(z_start, rng.normal(0, 1, len(index_sessions)), np.nan),
                }
            ).to_parquet(processed / f"{name}_{key}.parquet")
    art_sessions = index_sessions[::2]
    ids = [f"a{i:05d}" for i in range(len(art_sessions))]
    subjects = [
        np.array(["Banking and Financial Institutions"]) if i % 2 else None for i in range(len(ids))
    ]
    pd.DataFrame(
        {"article_id": ids, "session": art_sessions, "subjects": subjects, "text": "synthetic"}
    ).to_parquet(interim / "articles.parquet")
    fear = rng.uniform(0.05, 0.6, len(ids))
    relevant = pd.DataFrame(
        {
            "article_id": ids,
            "p_relevant": rng.uniform(0.5, 1, len(ids)),
            "p_fear": fear,
            "p_no_fear": (1 - fear) / 2,
        }
    )
    mid = tagger_id("E", MCFG.llm["E"], SCFG)
    probs = {f"p_{k}": 0.0 for k in SCFG.letters} | {"p_G": 0.7, "p_L": 0.3}
    tag_store(processed, "E", SCFG).append(
        pd.DataFrame(
            [
                {
                    "article_id": i,
                    "model": "E",
                    "model_rev": mid.model_rev,
                    "prompt_ver": mid.prompt_ver,
                    **probs,
                }
                for i in ids
            ]
        )
    )
    settings = Settings(_env_file=None, data_dir=tmp_path)
    for mod in (cli_sectors, cli_market, cli_backtest):  # every command's own Settings()
        monkeypatch.setattr(mod, "Settings", lambda: settings)
        monkeypatch.setattr(mod, "load_evaluation_config", lambda: ECFG)
    monkeypatch.setattr(cli_sectors, "relevant_articles", lambda *a: relevant)
    monkeypatch.setattr(cli_market, "load_models_config", lambda: MCFG)
    monkeypatch.setattr(cli_backtest, "load_backtest_config", lambda: BCFG)
    return tmp_path


@pytest.fixture
def poisoned(tmp_path: Path, monkeypatch) -> Path:
    return _build(tmp_path, monkeypatch, poison=True)


@pytest.fixture
def clean(tmp_path: Path, monkeypatch) -> Path:
    return _build(tmp_path, monkeypatch, poison=False)


def test_evaluate_sectors_in_sample_never_reads_later_prices(poisoned: Path) -> None:
    result = runner.invoke(cli.app, ["evaluate", "sectors"])
    assert result.exit_code == 0, result.output
    assert "Financials" in result.output and "kept" in result.output
    eval_dir = poisoned / "processed" / "eval"
    summary = json.loads((eval_dir / "sectors_insample.json").read_text())
    assert summary["sectors_kept"] == ["Financials"] and len(summary["sectors_excluded"]) == 10
    assert {r["model"] for r in summary["h2"]} == {"D", "E"}
    tests = pd.read_parquet(eval_dir / "sectors_insample_tests.parquet")
    assert set(tests.loc[tests["family"] == "sector", "target"]) == {"XLF-SPY"}
    cross = pd.read_parquet(eval_dir / "sectors_insample_crosscheck.parquet").set_index("letter")
    assert cross.loc["G", "e_tagged"] > 0 and cross.loc["G", "share_of_e_confirmed"] == 0.5
    weekly = pd.read_parquet(eval_dir / "sectors_insample_weekly.parquet")
    assert weekly["week"].max() <= pd.Timestamp(ECFG.in_sample_end)


def test_evaluate_sectors_needs_every_relevant_article_tagged(poisoned: Path, monkeypatch) -> None:
    extra = pd.DataFrame(
        {"article_id": ["zzz"], "p_relevant": [0.9], "p_fear": [0.5], "p_no_fear": [0.2]}
    )
    monkeypatch.setattr(cli_sectors, "relevant_articles", lambda *a: extra)
    result = runner.invoke(cli.app, ["evaluate", "sectors"])
    assert result.exit_code == 1 and "run `score sectors`" in result.output


def test_final_run_writes_market_and_sector_tables_and_logs_once(clean: Path) -> None:
    log = clean / "processed" / "final_runs.jsonl"
    log.write_text(json.dumps({"at": "2026-12-07", "kind": cli_market.GOLD_FINAL_KIND}) + "\n")
    result = runner.invoke(cli.app, ["evaluate", "market", "--final", "--primary", "E"])
    assert result.exit_code == 0, result.output
    eval_dir = clean / "processed" / "eval"
    assert (eval_dir / "market_oos.json").exists() and (eval_dir / "sectors_oos.json").exists()
    meta = pd.read_parquet(eval_dir / "backtest_oos_meta.parquet").iloc[0]
    assert meta["start"] == pd.Timestamp(ECFG.oos_start) and meta["n_trials"] == 48
    weekly = pd.read_parquet(eval_dir / "sectors_oos_weekly.parquet")
    assert weekly["week"].max() > pd.Timestamp(ECFG.oos_start)
    kinds = [json.loads(line)["kind"] for line in log.read_text().splitlines()]
    assert kinds == [cli_market.GOLD_FINAL_KIND, cli_market.MARKET_FINAL_KIND]
    again = runner.invoke(cli.app, ["evaluate", "market", "--final", "--primary", "E"])
    assert again.exit_code == 1 and "already logged" in again.output


class FakeTagger:
    def __init__(self, key, llm, cfg) -> None:
        self.model_id = tagger_id(key, llm, cfg)
        self.closed = False

    def score(self, texts):
        row = {f"p_{k}": 0.0 for k in SCFG.letters} | {"p_L": 1.0}
        return pd.DataFrame([row] * len(texts))

    def close(self) -> None:
        self.closed = True


def test_score_sectors_tags_only_new_articles(poisoned: Path, monkeypatch) -> None:
    monkeypatch.setattr(cli_sectors, "SectorTagger", FakeTagger)
    store = tag_store(poisoned / "processed", "E", SCFG)
    before = len(store.load())
    result = runner.invoke(cli.app, ["score", "sectors"])
    assert result.exit_code == 0, result.output
    assert "already tagged" in result.output and "tagged 0" in result.output
    assert len(store.load()) == before
    store.dir.joinpath("part-000000.parquet").unlink()
    result = runner.invoke(cli.app, ["score", "sectors", "--limit", "7"])
    assert result.exit_code == 0 and "tagged 7" in result.output and len(store.load()) == 7
