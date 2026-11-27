"""Phase 8 units on synthetic data: config checks, the sector tagger (mocked llama-server),
weekly sector series, the keyword cross-check and the weekly H2 / sector tests."""

import math

import numpy as np
import pandas as pd
import pytest
import responses
from tests.test_llm import URL, FakeServer, reply

from fearindex.models.base import ScoreError
from fearindex.models_config import load_models_config
from fearindex.sectors import evaluate, keywords, tags, weekly
from fearindex.sectors_config import SectorsConfig, load_keywords, load_sectors_config

SCFG = load_sectors_config()
LLM = load_models_config().llm["E"]
LETTERS = SCFG.letters
SESSIONS = pd.bdate_range("2019-01-01", "2023-06-30")


def _cfg(**changes) -> dict:
    raw = SCFG.model_dump()
    raw.update(changes)
    return raw


# --- config ----------------------------------------------------------------------------------


def test_repo_config_and_keyword_table_load() -> None:
    assert len(SCFG.sectors) == 11 and LETTERS[-1] == "L"
    table = load_keywords(SCFG)
    assert table["oil (petroleum) and gasoline"] == "A" and table["mortgages"] == "G"


def test_config_rejects_bad_letters_etfs_and_horizons() -> None:
    with pytest.raises(ValueError, match="distinct single capitals"):
        SectorsConfig.model_validate(_cfg(economy_wide="A"))
    with pytest.raises(ValueError, match="sector ETFs"):
        SectorsConfig.model_validate(_cfg(h2={"long": "SPY", "short": "XLP", "horizon_weeks": 1}))
    with pytest.raises(ValueError, match="horizons_weeks"):
        SectorsConfig.model_validate(_cfg(h2={"long": "XLY", "short": "XLP", "horizon_weeks": 9}))


def test_keyword_table_rejects_unknown_letters_and_duplicates(tmp_path) -> None:
    (tmp_path / "kw.yaml").write_text("Z: [Oil]\n")
    cfg = SCFG.model_copy(update={"keywords": "kw.yaml"})
    with pytest.raises(ValueError, match="not a sector"):
        load_keywords(cfg, root=tmp_path)
    (tmp_path / "kw.yaml").write_text("A: [Oil]\nB: [oil]\n")
    with pytest.raises(ValueError, match="two sectors"):
        load_keywords(cfg, root=tmp_path)


# --- tagger ----------------------------------------------------------------------------------


@responses.activate
def test_tagger_returns_twelve_letter_probabilities() -> None:
    responses.post(f"{URL}/v1/chat/completions", json=reply({"G": 0.6, "L": 0.3, "K": 0.1}))
    server = FakeServer()
    tagger = tags.SectorTagger("E", LLM, SCFG, server=server)
    out = tagger.score(["synthetic bank story"])
    assert list(out.columns) == [f"p_{k}" for k in LETTERS]
    assert out["p_G"].iloc[0] == pytest.approx(0.6) and out["p_A"].iloc[0] == 0
    framed = out.assign(article_id="x", model="E", model_rev="r", prompt_ver="p")
    tags.validate_tags(framed, SCFG)
    sent = responses.calls[0].request.body.decode()
    assert "GICS sector" in sent and '"max_tokens": 1' in sent
    assert tagger.model_id.prompt_ver == "llm_sectors_v1" and server.started == 1
    tagger.close()
    assert server.closed == 1


def test_validate_tags_refuses_bad_rows() -> None:
    row = {f"p_{k}": 0.0 for k in LETTERS} | {"p_L": 0.5}
    with pytest.raises(ScoreError, match="sum to 1"):
        tags.validate_tags(pd.DataFrame([row]), SCFG)
    with pytest.raises(ScoreError, match="within"):
        tags.validate_tags(pd.DataFrame([row | {"p_L": math.nan}]), SCFG)


def test_tag_store_round_trip(tmp_path) -> None:
    store = tags.tag_store(tmp_path, "E", SCFG)
    row = {"article_id": "a", "model": "E", "model_rev": "r", "prompt_ver": "p"}
    store.append(pd.DataFrame([row | {f"p_{k}": 1.0 / 12 for k in LETTERS}]))
    assert list(store.load().columns) == list(tags.tag_columns(SCFG))
    assert (tmp_path / "sector_tags" / "E").is_dir()


# --- weekly series ---------------------------------------------------------------------------


def _tag_rows(ids, letter_probs: dict[str, float]) -> pd.DataFrame:
    probs = {f"p_{k}": letter_probs.get(k, 0.0) for k in LETTERS}
    return pd.DataFrame([{"article_id": i, **probs} for i in ids])


def test_week_last_session_handles_short_weeks() -> None:
    grid = pd.DatetimeIndex(["2024-03-25", "2024-03-26", "2024-03-27", "2024-03-28", "2024-04-01"])
    weeks = weekly.week_last_session(grid, "W-FRI")  # Good Friday 2024-03-29 is not a session
    assert (weeks.iloc[:4] == pd.Timestamp("2024-03-28")).all()
    assert weeks.iloc[4] == pd.Timestamp("2024-04-01")


def test_weekly_sums_fear_and_volume() -> None:
    grid = SESSIONS[:14]  # three weeks: 1-4, 7-11 and 14-18 January 2019
    arts = pd.DataFrame({"article_id": ["a", "b", "c"], "session": grid[[0, 1, 10]]})
    rel = pd.DataFrame(
        {
            "article_id": ["a", "b", "c"],
            "p_relevant": [1.0, 0.5, 1.0],
            "p_fear": [0.9, 0.1, 0.5],
            "p_no_fear": [0.1, 0.7, 0.5],
        }
    )
    tg = pd.concat(
        [
            _tag_rows(["a"], {"G": 1.0}),
            _tag_rows(["b"], {"G": 0.5, "L": 0.5}),
            _tag_rows(["c"], {"L": 1.0}),
        ]
    )
    sums = weekly.weekly_sums(tg, rel, arts, grid, SCFG)
    first = sums.iloc[0]
    assert first["W_G"] == pytest.approx(1.0 + 0.25)
    assert first["S_G"] == pytest.approx(0.8 + 0.25 * -0.6) and first["V_G"] == pytest.approx(1.5)
    assert sums["V_G"].iloc[1:].eq(0).all() and len(sums) == 3
    fear = weekly.sector_fear(sums, SCFG)
    assert fear["G"].iloc[0] == pytest.approx((0.8 - 0.15) / 1.25)
    assert fear["G"].iloc[2] == pytest.approx(fear["G"].iloc[0])  # empty weeks keep the level
    assert fear["A"].isna().all()
    vol = weekly.volume_table(sums, grid[-1], SCFG).set_index("letter")
    assert vol.loc["G", "per_week"] == pytest.approx(0.5) and vol.loc["G", "kept"]
    assert not vol.loc["A", "kept"]


# --- keyword cross-check ---------------------------------------------------------------------


def test_cross_check_counts_agreement() -> None:
    tg = pd.concat(
        [
            _tag_rows(["a"], {"G": 0.9, "L": 0.1}),
            _tag_rows(["b"], {"G": 0.6, "A": 0.4}),
            _tag_rows(["c"], {"L": 1.0}),
            _tag_rows(["d"], {"A": 0.4, "L": 0.35, "G": 0.25}),
        ]
    )
    subjects = pd.DataFrame(
        {
            "article_id": ["a", "b", "c", "d"],
            "subjects": [
                np.array(["Mortgages"]),
                np.array(["Labor and Jobs"]),
                None,
                np.array(["OIL (PETROLEUM) AND GASOLINE"]),
            ],
        }
    )
    table = keywords.cross_check(tg, subjects, load_keywords(SCFG), SCFG).set_index("letter")
    assert table.loc["G", "e_tagged"] == 2 and table.loc["G", "both"] == 1
    assert table.loc["G", "share_of_e_confirmed"] == pytest.approx(0.5)
    assert table.loc["A", "e_tagged"] == 0 and table.loc["A", "keyword_tagged"] == 1  # d: < 0.5
    assert table.loc["L", "e_tagged"] == 1 and table.loc["L", "share_of_e_confirmed"] == 1.0


# --- weekly tests ----------------------------------------------------------------------------


def test_etf_closes_allow_a_late_start_but_not_later_gaps() -> None:
    grid = SESSIONS[:4]
    prices = pd.DataFrame({"ticker": "XLC", "date": grid[1:], "adj_close": [1.0, 2.0, 3.0]})
    out = evaluate.etf_closes(prices, ["XLC"], grid)
    assert np.isnan(out["XLC"].iloc[0]) and out["XLC"].iloc[3] == 3.0
    gap = prices[prices["date"] != grid[2]]
    with pytest.raises(evaluate.MarketDataError, match="after its first day"):
        evaluate.etf_closes(gap, ["XLC"], grid)


def test_spread_returns_and_one_sided_p() -> None:
    panel = pd.DataFrame({"X": [100.0, 110.0, 121.0], "Y": [100.0, 100.0, 100.0]})
    fwd, past = evaluate.spread_returns(panel, "X", "Y", 1)
    assert fwd.iloc[0] == pytest.approx(math.log(1.1)) and np.isnan(fwd.iloc[2])
    assert past.iloc[1] == pytest.approx(math.log(1.1)) and np.isnan(past.iloc[0])
    assert evaluate.one_sided_negative(-1.645) == pytest.approx(0.05, abs=1e-3)


def _weekly_market(seed: int = 0):
    rng = np.random.default_rng(seed)
    weeks = pd.bdate_range("2015-01-02", "2022-12-30", freq="W-FRI")
    fear = pd.Series(rng.normal(size=len(weeks)), index=weeks)
    spread_ret = -0.01 * fear + rng.normal(0, 0.01, len(weeks))  # fear -> XLY lags XLP next week
    xlp = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(weeks))))
    xly = xlp * np.exp(np.concatenate([[0.0], np.cumsum(spread_ret[:-1].to_numpy())]))
    panel = pd.DataFrame(
        {
            "XLY": xly,
            "XLP": xlp,
            "SPY": xlp,
            "XLF": xlp * 1.01,
            "vix": 20 + rng.normal(0, 1, len(weeks)),
            "curve": 1.0 + rng.normal(0, 0.1, len(weeks)),
            "credit": 2.0 + rng.normal(0, 0.1, len(weeks)),
        },
        index=weeks,
    )
    return fear, panel


def test_weekly_tests_find_a_planted_h2_effect_and_holm_the_rest() -> None:
    from fearindex.evaluation_config import load_evaluation_config

    ecfg = load_evaluation_config()
    fear, panel = _weekly_market()
    sector = pd.DataFrame({"G": fear.shift(1)})
    sample = (panel.index[0], pd.Timestamp(ecfg.in_sample_end))
    out = evaluate.weekly_tests({"E": fear, "D": -fear}, sector, panel, ecfg, SCFG, sample)
    h2 = out[out["is_h2"]].set_index("model")
    assert h2.loc["E", "coef"] < 0 and h2.loc["E", "p"] < 1e-6  # one-sided, negative effect
    assert h2.loc["D", "p"] > 0.99 and h2["p_holm"].isna().all()
    rest = out[~out["is_h2"]]
    assert rest["p_holm"].notna().all() and set(rest["family"]) == {"h2", "sector"}
    assert set(out.loc[out["family"] == "sector", "model"]) == {"E"}  # sector rows: tagger only
    short = evaluate.weekly_tests({"E": fear}, sector, panel.iloc[:10], ecfg, SCFG, sample)
    assert short["note"].notna().all()
