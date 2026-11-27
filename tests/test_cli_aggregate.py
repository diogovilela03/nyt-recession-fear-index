"""Phase 6 CLI: `aggregate` writes per-model daily files, uses only the stage-2 selection for E,
and refuses incomplete scoring."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tests.test_aggregation import SESSIONS
from typer.testing import CliRunner

from fearindex import cli, cli_aggregate, cli_stage2
from fearindex.config import Settings
from fearindex.models import stage2
from fearindex.models.base import ScoreStore
from fearindex.models.gold import model_id_of
from fearindex.models_config import load_models_config

runner = CliRunner()
MCFG = load_models_config()


def _rows(key: str, ids, rng, relevant: bool) -> pd.DataFrame:
    mid = model_id_of(key, MCFG)
    fear = rng.uniform(0.05, 0.6, len(ids))
    return pd.DataFrame(
        {
            "article_id": ids,
            "model": key,
            "model_rev": mid.model_rev,
            "prompt_ver": mid.prompt_ver,
            "p_relevant": rng.uniform(0, 1, len(ids)) if relevant else np.nan,
            "p_fear": fear,
            "p_neutral_mixed": (1 - fear) / 2,
            "p_no_fear": (1 - fear) / 2,
        }
    )


@pytest.fixture
def scored_dir(tmp_path: Path, monkeypatch) -> Path:
    rng = np.random.default_rng(0)
    sess = np.repeat(SESSIONS, 8)
    ids = [f"id{i:05d}" for i in range(len(sess))]
    (tmp_path / "interim").mkdir()
    pd.DataFrame({"article_id": ids, "session": sess}).to_parquet(
        tmp_path / "interim" / "articles.parquet"
    )
    root = tmp_path / "processed" / "scores"
    d = _rows("D", ids, rng, relevant=True)
    ScoreStore(root, "D").append(d)
    ScoreStore(root, "A").append(_rows("A", ids, rng, relevant=False))
    s2 = MCFG.stage2
    chosen = stage2.select(
        d[["article_id", "p_relevant"]].assign(session=sess), s2.threshold, s2.cap, s2.floor
    )
    extra = sorted(set(ids) - set(chosen["article_id"]))[:5]  # e.g. gold articles outside stage 2
    ScoreStore(root, "E").append(_rows("E", list(chosen["article_id"]) + extra, rng, True))
    settings = Settings(_env_file=None, data_dir=tmp_path)
    for mod in (cli_aggregate, cli_stage2):
        monkeypatch.setattr(mod, "Settings", lambda: settings)
    monkeypatch.setattr(cli_aggregate, "_study_sessions", lambda: SESSIONS)
    return tmp_path


def test_cli_aggregate_writes_daily_files_and_params(scored_dir: Path) -> None:
    result = runner.invoke(cli.app, ["aggregate", "-m", "A", "-m", "D", "-m", "E"])
    assert result.exit_code == 0, result.output
    params = json.loads((scored_dir / "processed" / "aggregation_params.json").read_text())
    assert set(params) == {"A", "D", "E"} and params["A"]["weights_from"] == "D"
    a = pd.read_parquet(scored_dir / "processed" / "daily_A.parquet")
    assert len(a) == len(SESSIONS) and a["kalman"].notna().all() and a["n_scored"].eq(8).all()
    e = pd.read_parquet(scored_dir / "processed" / "daily_E.parquet")
    assert e["n_scored"].between(3, 15).all()  # the stage-2 floor and cap, extras left out
    assert (
        e["n_scored"].sum() == len(ScoreStore(scored_dir / "processed" / "scores", "E").load()) - 5
    )


def test_cli_aggregate_refuses_incomplete_scores(scored_dir: Path) -> None:
    result = runner.invoke(cli.app, ["aggregate", "-m", "B"])
    assert result.exit_code == 1 and "score corpus -m B" in result.output
    assert runner.invoke(cli.app, ["aggregate", "-m", "Z"]).exit_code == 1
