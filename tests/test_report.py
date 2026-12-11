"""Phase 10 on synthetic data: event rule and review, exports and manifest, licence check,
report figures and notebook source, and the `report` CLI."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from fearindex import cli, cli_report
from fearindex.config import Settings
from fearindex.report import events as ev
from fearindex.report import exports as ex
from fearindex.report import figures as fg
from fearindex.report import licence
from fearindex.report.notebook_build import CELLS, build
from fearindex.report_config import load_report_config

matplotlib.use("Agg")
runner = CliRunner()
RCFG = load_report_config()
DAYS = pd.bdate_range("2019-01-01", periods=120)


# --- events ----------------------------------------------------------------------------------


def test_pick_sessions_takes_extremes_with_a_gap() -> None:
    z = pd.Series(0.0, index=DAYS)
    z.iloc[[10, 12, 60, 100]] = [3.0, 2.9, 2.0, 1.0]
    z.iloc[40] = -2.5
    assert ev.pick_sessions(z, 3, True, 30) == [DAYS[10], DAYS[60], DAYS[100]]  # 12 too close
    assert ev.pick_sessions(z, 1, False, 30) == [DAYS[40]]


def _event_inputs():
    daily = pd.DataFrame({"session": DAYS, "z_kalman": np.where(np.arange(120) == 50, 3.0, 0.0)})
    daily.loc[90, "z_kalman"] = -3.0
    ids = ["x1", "x2", "x3", "x4"]
    scores = pd.DataFrame(
        {
            "article_id": ids,
            "p_relevant": [0.9, 0.9, 0.2, 0.8],
            "p_fear": [0.4, 0.8, 0.99, 0.1],
            "p_no_fear": [0.3, 0.1, 0.0, 0.7],
        }
    )
    articles = pd.DataFrame(
        {
            "article_id": ids,
            "session": DAYS[[50, 50, 50, 90]],
            "headline": ["h1", "h2", "h3", "h4"],
            "web_url": [f"https://example.com/{i}" for i in ids],
        }
    )
    return daily, scores, articles


def test_candidates_pick_the_most_fearful_relevant_article_per_peak() -> None:
    cfg = RCFG.events.model_copy(update={"peaks": 1, "troughs": 1})
    out = ev.candidates(*_event_inputs(), cfg)
    assert [(e["kind"], e["article_id"]) for e in out] == [("peak", "x2"), ("trough", "x4")]
    assert all(e["approved"] is False and e["note"] == "" for e in out)  # x3 is not relevant


def test_reviews_survive_a_rerun_only_for_the_same_article() -> None:
    fresh = [
        {"session": "2019-03-01", "article_id": "a", "approved": False, "note": ""},
        {"session": "2019-04-01", "article_id": "b", "approved": False, "note": ""},
    ]
    old = [
        {"session": "2019-03-01", "article_id": "a", "approved": True, "note": "Fed"},
        {"session": "2019-04-01", "article_id": "z", "approved": True, "note": "old"},
    ]
    merged = ev.merge_reviews(fresh, old)
    assert merged[0]["approved"] is True and merged[0]["note"] == "Fed"
    assert merged[1]["approved"] is False


def test_published_events_are_capped_and_need_links() -> None:
    base = {
        "session": "2020-03-16",
        "kind": "peak",
        "note": "n",
        "headline": "h",
        "z": 3.0,
        "article_id": "a",
        "web_url": "https://www.nytimes.com/x",
        "approved": True,
    }
    out = ev.published([base, base | {"approved": False}], RCFG.events)
    assert len(out) == 1 and set(out[0]) == {
        "session",
        "kind",
        "note",
        "headline",
        "web_url",
        "source",
    }
    with pytest.raises(ev.EventsError, match="at most"):
        ev.published([base] * (RCFG.events.max_published + 1), RCFG.events)
    with pytest.raises(ev.EventsError, match="https"):
        ev.published([base | {"web_url": ""}], RCFG.events)


# --- exports ---------------------------------------------------------------------------------


def test_to_jsonable_handles_nan_timestamps_and_numpy() -> None:
    frame = pd.DataFrame({"a": [1.0, np.nan], "d": pd.to_datetime(["2020-01-02", "2020-01-03"])})
    out = ex.to_jsonable(
        {"t": frame, "n": np.int64(3), "b": np.bool_(True), "x": (np.float32(0.5),)}
    )
    assert out["t"][1]["a"] is None and out["t"][0]["d"] == "2020-01-02"
    assert out["n"] == 3 and out["b"] is True and out["x"] == [0.5]
    json.dumps(out, allow_nan=False)


def test_manifest_lists_files_and_enforces_the_size_limit(tmp_path: Path) -> None:
    (tmp_path / "a.json").write_text("{}")
    meta = ex.manifest(tmp_path, {"k": 1}, max_mb=1)
    assert meta["files"][0]["file"] == "a.json" and len(meta["files"][0]["sha256"]) == 64
    (tmp_path / "big.csv").write_bytes(b"x" * 2_000_000)
    with pytest.raises(ex.ExportError, match="limit"):
        ex.manifest(tmp_path, {}, max_mb=1)
    assert set(ex.git_state()) == {"commit", "dirty"}


def test_results_blocks_mark_missing_modes(tmp_path: Path) -> None:
    pd.DataFrame({"x": [1]}).to_parquet(tmp_path / "market_insample_tests.parquet")
    (tmp_path / "market_insample.json").write_text('{"mode": "insample"}')
    block = ex.results(tmp_path, "market", ["tests", "validation"])
    assert block["oos"] is None and block["insample"]["summary"]["mode"] == "insample"
    assert "validation" not in block["insample"] and len(block["insample"]["tests"]) == 1


# --- licence check ---------------------------------------------------------------------------

ARTICLES = pd.DataFrame(
    {
        "article_id": ["n1", "n2"],
        "headline": ["Factories Slow As Orders Fade Across Midwest", "Short Title"],
        "abstract": [
            "Purchasing managers said new orders dropped sharply for the third straight month "
            "as customers delayed spending.",
            None,
        ],
    }
)


def test_scan_finds_shingles_across_lines_and_whole_headlines() -> None:
    fp = licence.fingerprints(ARTICLES, 8, 5)
    leaked = "intro\nPurchasing managers said new orders\ndropped sharply for the third\n"
    found = licence.scan_text(leaked, fp)
    assert found and {a for _, a in found} == {"n1"} and found[0][0] == 2
    assert licence.scan_text("x\nfactories slow, as orders FADE across midwest!\n", fp) == [
        (2, "n1")
    ]
    assert licence.scan_text("Orders were slow and factories quiet in the Midwest.", fp) == []
    assert licence.scan_text("Short Title", fp) == []  # under 5 words: too generic to match alone


def test_scan_files_allows_only_approved_event_headlines(tmp_path: Path) -> None:
    fp = licence.fingerprints(ARTICLES, 8, 5)
    url = "https://www.nytimes.com/n1"
    events = {"events": [{"headline": ARTICLES.loc[0, "headline"], "web_url": url, "note": "ok"}]}
    (tmp_path / "events.json").write_text(json.dumps(events))
    assert licence.scan_files([tmp_path / "events.json"], fp, {url}, tmp_path) == []
    assert licence.scan_files([tmp_path / "events.json"], fp, set(), tmp_path)  # not approved
    events["events"][0]["note"] = ARTICLES.loc[0, "abstract"]  # abstracts are never allowed
    (tmp_path / "events.json").write_text(json.dumps(events))
    assert licence.scan_files([tmp_path / "events.json"], fp, {url}, tmp_path)
    (tmp_path / "blob.bin").write_bytes(b"\xff\xfe\x00")
    assert (
        licence.scan_files([tmp_path / "blob.bin", tmp_path / "missing"], fp, set(), tmp_path) == []
    )


# --- figures and notebook --------------------------------------------------------------------


def _artifacts(root: Path) -> Path:
    (root / "processed" / "eval").mkdir(parents=True)
    (root / "interim").mkdir()
    rng = np.random.default_rng(0)
    for key in ("D", "E"):
        level = np.cumsum(rng.normal(0, 0.02, 120))
        pd.DataFrame(
            {
                "session": DAYS,
                "kalman": level,
                "kalman_lo": level - 0.1,
                "kalman_hi": level + 0.1,
                "z_kalman": rng.normal(size=120),
                "raw": level,
                "n_scored": 5,
                "attention": rng.uniform(0, 0.1, 120),
            }
        ).to_parquet(root / "processed" / f"daily_{key}.parquet")
    (root / "interim" / "funnel.json").write_text(
        json.dumps({"stages": [{"stage": "raw", "kept": 9, "dropped": 0}]})
    )
    gold = {
        "n_articles": 60,
        "n_relevant": 9,
        "models": {"E": {"relevance_f1": 0.6, "relevant": {"macro_f1": 0.7}}},
    }
    (root / "processed" / "eval" / "gold_dev.json").write_text(json.dumps(gold))
    pd.DataFrame(
        {
            "model": ["E"],
            "target": ["rv_gk_gap_5"],
            "family": ["forecast"],
            "stat": [1.0],
            "p": [0.2],
            "qlike_base": [0.3],
            "qlike_fear": [0.29],
            "n": [900],
            "is_h1": [True],
        }
    ).to_parquet(root / "processed" / "eval" / "market_insample_tests.parquet")
    pd.DataFrame(
        {
            "model": ["E", "buy_hold"],
            "strategy": ["s1_z1", "SPY"],
            "rebalance": ["daily", "none"],
            "timing": ["next_close", "next_close"],
            "sharpe": [0.4, 0.6],
        }
    ).to_parquet(root / "processed" / "eval" / "backtest_insample_variants.parquet")
    return root


def test_figures_read_artifacts(tmp_path: Path) -> None:
    art = fg.Artifacts(_artifacts(tmp_path))
    assert not fg.status(art)["logged"].any()
    gold = fg.gold_table(art)
    assert gold.attrs["n_relevant"] == 9 and gold.loc[0, "stance_macro_f1"] == 0.7
    assert fg.gold_table(art, "test") is None and fg.h1_table(art, "oos") is None
    assert fg.h1_table(art).loc[0, "stat"] == 1.0 and fg.family_pivot(art, "forecast").shape == (
        1,
        1,
    )
    assert fg.family_pivot(art, "forecast", mode="oos") is None
    assert fg.backtest_pivot(art).loc["SPY", "buy_hold"] == 0.6
    assert fg.backtest_pivot(art, "oos") is None and len(fg.funnel(art)) == 1
    assert fg.index_figure(art).axes and fg.sharpe_figure(art).axes
    (tmp_path / "processed" / "final_runs.jsonl").write_text('{"kind": "market_oos"}\n\n')
    assert fg.status(art)["logged"].iloc[2]


def test_out_of_sample_tables_appear_only_when_they_exist(tmp_path: Path) -> None:
    art = fg.Artifacts(_artifacts(tmp_path))
    corr = pd.DataFrame({"left": ["A"], "right": ["VIX"], "pearson": [0.3]})
    corr.to_parquet(art.eval / "market_insample_validation.parquet")
    assert list(fg.validation_table(art)["pearson"]) == [0.3]  # in-sample alone
    assert fg.h2_table(art, "oos") is None and fg.top_variants(art, "oos") is None
    assert fg.sharpe_figure(art, "oos") is None

    corr.assign(pearson=0.5).to_parquet(art.eval / "market_oos_validation.parquet")
    both = fg.validation_table(art).loc[0]
    assert (both["pearson_in"], both["pearson_oos"]) == (0.3, 0.5)

    h2 = {"target": "XLY-XLP", "horizon": 1, "coef": 0.1, "stat": 1.0, "p": 0.8, "n": 200}
    pd.DataFrame([{"model": m, "is_h2": m == "C", **h2} for m in "CD"]).to_parquet(
        art.eval / "sectors_oos_tests.parquet"
    )
    assert list(fg.h2_table(art, "oos")["model"]) == ["C"]

    rows = [("a", "fear", 0.1), ("b", "fear", 0.3), ("v", "vix", 0.9)]
    variants = pd.DataFrame(rows, columns=["variant", "kind", "deflated_sharpe"])
    variants.assign(sharpe=1.0, max_drawdown=-0.1, sharpe_minus_vix=0.0).to_parquet(
        art.eval / "backtest_oos_variants.parquet"
    )
    assert list(fg.top_variants(art, "oos")["variant"]) == ["b", "a"]  # fear variants only


def test_notebook_source_compiles() -> None:
    nb = build()
    assert len(nb.cells) == len(CELLS) and nb.cells[1].cell_type == "code"
    for cell in nb.cells:
        if cell.cell_type == "code":
            compile(cell.source, "<cell>", "exec")


# --- CLI -------------------------------------------------------------------------------------


@pytest.fixture
def report_dir(tmp_path: Path, monkeypatch) -> Path:
    from tests.test_cli_aggregate import MCFG

    from fearindex.evaluation_config import load_evaluation_config

    root = _artifacts(tmp_path)
    planted, scores, articles = _event_inputs()
    pd.DataFrame(articles).to_parquet(root / "interim" / "articles.parquet")
    daily_e = pd.read_parquet(root / "processed" / "daily_E.parquet")
    daily_e.assign(z_kalman=planted["z_kalman"].to_numpy()).to_parquet(
        root / "processed" / "daily_E.parquet"
    )
    from fearindex.models.base import ScoreStore
    from fearindex.models.gold import model_id_of

    mid = model_id_of("E", MCFG)
    ScoreStore(root / "processed" / "scores", "E").append(
        scores.assign(
            model="E", model_rev=mid.model_rev, prompt_ver=mid.prompt_ver, p_neutral_mixed=0.0
        )
    )
    ecfg = load_evaluation_config().model_copy(
        update={"models": ("D", "E"), "attention_model": "D"}
    )
    settings = Settings(_env_file=None, data_dir=root)
    monkeypatch.setattr(cli_report, "Settings", lambda: settings)
    monkeypatch.setattr(cli_report, "load_evaluation_config", lambda: ecfg)
    monkeypatch.setattr(cli_report, "load_models_config", lambda: MCFG)
    return root


def test_cli_events_exports_and_licence_check(report_dir: Path, monkeypatch) -> None:
    result = runner.invoke(cli.app, ["report", "events"])
    assert result.exit_code == 0 and "approved" in result.output
    cands = json.loads((report_dir / "processed" / "events_candidates.json").read_text())
    assert cands and "headline" in cands[0] and "h" not in result.output.split("candidates")[0]
    cands[0] |= {"approved": True, "note": "a test event"}
    (report_dir / "processed" / "events_candidates.json").write_text(json.dumps(cands))
    result = runner.invoke(cli.app, ["report", "exports"])
    assert result.exit_code == 0, result.output
    out = report_dir / "exports" / "v1"
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["results_status"].startswith("in-sample") and len(manifest["files"]) == 8
    assert json.loads((out / "events.json").read_text())["events"][0]["note"] == "a test event"
    assert "D_kalman" in pd.read_csv(out / "daily_index.csv").columns

    pd.DataFrame(
        {
            "article_id": ["n1"],
            "headline": ["Factories Slow As Orders Fade Across Midwest"],
            "abstract": ["x"],
        }
    ).to_parquet(report_dir / "interim" / "articles.parquet")
    clean = report_dir / "clean.md"
    clean.write_text("nothing to see")
    monkeypatch.setattr(cli_report, "_scan_paths", lambda rcfg: [clean])
    assert runner.invoke(cli.app, ["report", "licence-check"]).exit_code == 0
    clean.write_text("Factories slow as orders fade across Midwest")
    failed = runner.invoke(cli.app, ["report", "licence-check"])
    assert (
        failed.exit_code == 1 and "article n1" in failed.output and "Factories" not in failed.output
    )
