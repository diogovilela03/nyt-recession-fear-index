"""Phase 5 stage 2: per-session selection, coverage, in-sample report and the CLI."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from fearindex import cli, cli_stage2
from fearindex.config import Settings
from fearindex.models import stage2
from fearindex.models.base import ModelId, ScoreStore
from fearindex.models.gold import model_id_of
from fearindex.models_config import load_models_config

runner = CliRunner()
MCFG = load_models_config()


def scored(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "article_id": [r[0] for r in rows],
            "session": pd.to_datetime([r[1] for r in rows]),
            "p_relevant": [r[2] for r in rows],
        }
    )


DAYS = scored(
    [
        ("a1", "2022-12-29", 0.95),
        ("a2", "2022-12-29", 0.80),
        ("a3", "2022-12-29", 0.80),
        ("a4", "2022-12-29", 0.20),
        ("b1", "2023-01-03", 0.99),
        ("b2", "2023-01-03", 0.60),
    ]
)


def test_select_caps_each_session_with_threshold_and_stable_ties() -> None:
    out = stage2.select(DAYS, threshold=0.5, cap=2)
    assert list(out["article_id"]) == ["a1", "a2", "b1", "b2"]  # a2 beats a3 on id tie-break


def test_select_floor_adds_top_articles_below_threshold_but_never_exceeds_cap() -> None:
    out = stage2.select(DAYS, threshold=0.9, cap=3, floor=2)
    assert list(out["article_id"]) == ["a1", "a2", "b1", "b2"]  # a2, b2 are below 0.9
    tight = stage2.select(DAYS, threshold=0.0, cap=1, floor=3)
    assert list(tight["article_id"]) == ["a1", "b1"]


def test_select_with_floor_leaves_no_session_empty() -> None:
    cov = stage2.coverage(DAYS, stage2.select(DAYS, threshold=0.999, cap=5, floor=1), 0.999)
    assert (cov["n_llm"] == 1).all() and cov["n_above"].sum() == 0


def test_select_uses_only_each_sessions_own_articles() -> None:
    early = stage2.select(DAYS[DAYS["session"] < "2023-01-01"], threshold=0.5, cap=2)
    full = stage2.select(DAYS, threshold=0.5, cap=2)
    assert list(full[full["session"] < "2023-01-01"]["article_id"]) == list(early["article_id"])


def test_coverage_counts_per_session() -> None:
    chosen = stage2.select(DAYS, threshold=0.7, cap=1)
    cov = stage2.coverage(DAYS, chosen, threshold=0.7)
    assert cov["n_articles"].tolist() == [4, 2]
    assert cov["n_above"].tolist() == [3, 1] and cov["n_llm"].tolist() == [1, 1]


def test_in_sample_report_ignores_later_sessions() -> None:
    rows = stage2.in_sample_report(DAYS, pd.Timestamp("2022-12-31"), (0.5,), (1, 5))
    capped, loose = rows
    assert capped["llm_articles_in_sample"] == 1 and capped["share_covered"] == pytest.approx(1 / 3)
    assert loose["llm_articles_in_sample"] == 3 and loose["share_days_capped"] == 0.0
    strict = stage2.in_sample_report(DAYS, pd.Timestamp("2022-12-31"), (0.99,), (5,))[0]
    floored = stage2.in_sample_report(DAYS, pd.Timestamp("2022-12-31"), (0.99,), (5,), 2)[0]
    assert strict["share_days_empty"] == 1.0 and floored["share_days_empty"] == 0.0
    assert floored["llm_articles_in_sample"] == 2 and floored["floor"] == 2


def test_with_sessions_requires_a_d_score_for_every_article() -> None:
    arts = DAYS[["article_id", "session"]]
    with pytest.raises(stage2.Stage2Error, match="no D score"):
        stage2.with_sessions(DAYS.head(3)[["article_id", "p_relevant"]], arts)


# --- CLI ------------------------------------------------------------------------------------


class FakeLlm:
    def __init__(self, key: str) -> None:
        self.model_id = model_id_of(key, MCFG)
        self.closed = False

    def score(self, texts: list[str]) -> pd.DataFrame:
        n = len(texts)
        return pd.DataFrame(
            {"p_relevant": [0.9] * n, "p_fear": 0.5, "p_neutral_mixed": 0.3, "p_no_fear": 0.2}
        )

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def with_d_scores(data_dir: Path, monkeypatch):
    arts = pd.read_parquet(data_dir / "interim" / "articles.parquet")
    mid: ModelId = model_id_of("D", MCFG)
    rng = np.random.default_rng(0)
    d = pd.DataFrame(
        {
            "article_id": arts["article_id"],
            "model": "D",
            "model_rev": mid.model_rev,
            "prompt_ver": mid.prompt_ver,
            "p_relevant": rng.uniform(size=len(arts)),
            "p_fear": 0.2,
            "p_neutral_mixed": 0.3,
            "p_no_fear": 0.5,
        }
    )
    ScoreStore(data_dir / "processed" / "scores", "D").append(d)
    monkeypatch.setattr(cli_stage2, "Settings", lambda: Settings(_env_file=None, data_dir=data_dir))
    monkeypatch.setattr(cli_stage2, "build_scorer", lambda key, mcfg: FakeLlm(key))
    return data_dir


def frozen(threshold: float | None, cap: int | None, floor: int = 0):
    s2 = MCFG.stage2.model_copy(update={"threshold": threshold, "cap": cap, "floor": floor})
    return MCFG.model_copy(update={"stage2": s2})


def test_repo_config_freezes_the_approved_stage2_rule() -> None:
    s2 = MCFG.stage2
    assert s2.frozen and (s2.threshold, s2.cap, s2.floor) == (0.05, 15, 3)


def test_cli_stage2_plan_writes_report(with_d_scores) -> None:
    result = runner.invoke(cli.app, ["score", "stage2-plan"])
    assert result.exit_code == 0, result.output
    assert (with_d_scores / "processed" / "eval" / "stage2_plan.json").exists()


def test_cli_stage2_refuses_until_frozen(with_d_scores, monkeypatch) -> None:
    monkeypatch.setattr(cli_stage2, "load_models_config", lambda: frozen(None, None))
    result = runner.invoke(cli.app, ["score", "stage2", "-m", "E"])
    assert result.exit_code == 1 and "freeze" in result.output
    assert runner.invoke(cli.app, ["score", "stage2", "-m", "A"]).exit_code == 1


def test_cli_stage2_scores_selection_and_resumes(with_d_scores, monkeypatch) -> None:
    monkeypatch.setattr(cli_stage2, "load_models_config", lambda: frozen(0.5, 2, floor=1))
    first = runner.invoke(cli.app, ["score", "stage2", "-m", "E"])
    assert first.exit_code == 0, first.output
    cov = pd.read_parquet(with_d_scores / "processed" / "stage2_coverage_E.parquet")
    assert (cov["n_llm"] <= 2).all() and (cov["n_llm"] >= 1).all()
    stored = ScoreStore(with_d_scores / "processed" / "scores", "E").load()
    assert len(stored) == cov["n_llm"].sum()
    again = runner.invoke(cli.app, ["score", "stage2", "-m", "E"])
    assert "scored 0" in again.output


def test_cli_stage2_needs_complete_d_scores(data_dir: Path, monkeypatch) -> None:
    monkeypatch.setattr(cli_stage2, "Settings", lambda: Settings(_env_file=None, data_dir=data_dir))
    result = runner.invoke(cli.app, ["score", "stage2-plan"])
    assert result.exit_code == 1 and "no D score" in result.output
