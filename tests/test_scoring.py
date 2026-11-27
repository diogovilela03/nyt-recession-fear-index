"""Score store, scorers (with fake transformers), test-split lock and the score/evaluate CLI."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tests.gold_helpers import approved
from typer.testing import CliRunner

from fearindex import cli, cli_score
from fearindex.config import Settings
from fearindex.gold.labels import LabelEvent, append_label, now_utc
from fearindex.gold_config import load_gold_config
from fearindex.models import hf_models
from fearindex.models.base import (
    ModelId,
    ScoreError,
    ScoreStore,
    by_length,
    score_items,
    validate_scores,
)
from fearindex.models.gold import SplitLockedError, check_split, labelled_items, model_id_of
from fearindex.models_config import Hypotheses, load_hypotheses, load_models_config

runner = CliRunner()
MCFG = load_models_config()


class FakeScorer:
    def __init__(self, key: str = "A", rev: str = "r" * 40, prompt: str = "none") -> None:
        self.model_id = ModelId(key, rev, prompt)
        self.calls = 0

    def score(self, texts: list[str]) -> pd.DataFrame:
        self.calls += 1
        n = len(texts)
        return pd.DataFrame(
            {"p_relevant": np.nan, "p_fear": [0.6] * n, "p_neutral_mixed": 0.3, "p_no_fear": 0.1}
        )


def items(n: int) -> pd.DataFrame:
    return pd.DataFrame({"article_id": [f"{i:016x}" for i in range(n)], "text": "synthetic"})


def test_store_resumes_and_keys_on_revision_and_prompt(tmp_path: Path) -> None:
    store = ScoreStore(tmp_path, "A")
    scorer = FakeScorer()
    assert score_items(scorer, items(5), store, batch_size=2) == 5
    assert scorer.calls == 3 and len(list((tmp_path / "A").glob("part-*.parquet"))) == 3
    assert score_items(scorer, items(7), store, batch_size=2) == 2  # only the 2 new ones
    assert len(store.current(scorer.model_id)) == 7
    other = FakeScorer(prompt="hyp_v2")
    assert store.done(other.model_id) == set()  # a new prompt version is a new score set
    assert "synthetic" not in pd.read_parquet(tmp_path / "A" / "part-000000.parquet").to_string()


def test_chunked_writes_buffer_batches_and_flush_the_tail(tmp_path: Path) -> None:
    store = ScoreStore(tmp_path, "A")
    scorer = FakeScorer()
    assert score_items(scorer, items(7), store, batch_size=2, chunk_rows=4) == 7
    sizes = [len(pd.read_parquet(p)) for p in sorted((tmp_path / "A").glob("part-*.parquet"))]
    assert sizes == [4, 3] and scorer.calls == 4


def test_by_length_orders_short_texts_first_without_mutating() -> None:
    frame = pd.DataFrame({"article_id": ["a", "b", "c"], "text": ["xxx", "x", "xx"]})
    out = by_length(frame)
    assert list(out["article_id"]) == ["b", "c", "a"]
    assert list(frame["article_id"]) == ["a", "b", "c"]


def test_validate_scores_rejects_bad_probabilities() -> None:
    ok = pd.DataFrame(
        {"p_relevant": [0.5], "p_fear": [0.2], "p_neutral_mixed": [0.3], "p_no_fear": [0.5]}
    )
    validate_scores(ok)
    with pytest.raises(ScoreError, match="sum to 1"):
        validate_scores(ok.assign(p_fear=0.5))
    with pytest.raises(ScoreError, match="p_relevant"):
        validate_scores(ok.assign(p_relevant=1.5))


def test_label_index_is_case_insensitive_and_strict() -> None:
    assert hf_models.label_index({0: "Neutral", 1: "Positive", 2: "Negative"}, "negative") == 2
    with pytest.raises(ValueError):
        hf_models.label_index({0: "pos"}, "negative")


class FakeEncoding(dict):
    def to(self, device: str) -> "FakeEncoding":
        return self


class FakeTokenizer:
    def __call__(self, texts, *pairs, **kw) -> FakeEncoding:
        hyp = pairs[0][0] if pairs else ""
        return FakeEncoding(n=len(texts), hyp=hyp)


class FakeModel:
    """Tone: fixed logits; NLI: entailment likely only for the 'fear' and relevance hypotheses."""

    def __init__(self, id2label: dict[int, str]) -> None:
        self.config = type("C", (), {"id2label": id2label})()

    def __call__(self, n: int, hyp: str):
        import torch

        if len(self.config.id2label) == 2:
            entail = 3.0 if ("warns" in hyp or "outlook" in hyp) else -3.0
            logits = torch.tensor([[entail, 0.0]] * n)
        else:
            logits = torch.tensor([[0.0, 1.0, 3.0]] * n)  # Neutral, Positive, Negative
        return type("O", (), {"logits": logits})()


def test_tone_scorer_maps_labels_by_name(monkeypatch) -> None:
    monkeypatch.setattr(
        hf_models,
        "_load",
        lambda *a: (FakeTokenizer(), FakeModel({0: "Neutral", 1: "Positive", 2: "Negative"})),
    )
    scorer = hf_models.ToneScorer(
        "B", MCFG.tone["B"], MCFG.scoring.model_copy(update={"device": "cpu"})
    )
    out = scorer.score(["a", "b"])
    assert out["p_fear"].iloc[0] > out["p_no_fear"].iloc[0] > out["p_neutral_mixed"].iloc[0]
    assert out["p_relevant"].isna().all()
    validate_scores(out)


def test_zeroshot_scorer_relevance_and_stance(monkeypatch) -> None:
    monkeypatch.setattr(
        hf_models,
        "_load",
        lambda *a: (FakeTokenizer(), FakeModel({0: "entailment", 1: "not_entailment"})),
    )
    z = MCFG.zeroshot["D"]
    scorer = hf_models.ZeroShotScorer(
        "D", z, load_hypotheses(z), MCFG.scoring.model_copy(update={"device": "cpu"})
    )
    out = scorer.score(["a"])
    assert out["p_relevant"].iloc[0] > 0.9
    assert out["p_fear"].iloc[0] > 0.9
    assert scorer.model_id.prompt_ver == "zeroshot_hypotheses_v1"
    validate_scores(out)


def test_hypotheses_must_cover_all_stances() -> None:
    with pytest.raises(ValueError):
        Hypotheses(relevance="This text is about the economy.", stance={"fear": "x"})


def test_model_id_of_known_and_unknown() -> None:
    assert model_id_of("D", MCFG).prompt_ver == "zeroshot_hypotheses_v1"
    with pytest.raises(KeyError):
        model_id_of("Z", MCFG)


# --- gold items, lock and CLI ---------------------------------------------------------------


@pytest.fixture
def labelled(data_dir: Path, monkeypatch):
    runner.invoke(cli.app, ["gold", "draw"])
    cfg = approved(load_gold_config())
    draw = pd.read_parquet(data_dir / "gold" / "draw_v1.parquet").sort_values("draw_order")
    for i, a in enumerate(draw["article_id"].head(30)):
        relevant = i % 3 == 0
        append_label(
            data_dir / "gold" / "labels_v1.jsonl",
            LabelEvent(
                article_id=a,
                pass_="first",
                relevant=relevant,
                stance=["fear", "no_fear", "neutral_mixed"][i // 3 % 3] if relevant else None,
                guide_version="v1",
                annotator="human",
                labelled_at=now_utc(),
            ),
        )
    monkeypatch.setattr(cli_score, "Settings", lambda: Settings(_env_file=None, data_dir=data_dir))
    monkeypatch.setattr(cli_score, "load_gold_config", lambda: cfg)
    monkeypatch.setattr(cli_score, "build_scorer", lambda key, mcfg: FakeScorer(key, mcfg_rev(key)))
    return cfg, data_dir


def mcfg_rev(key: str) -> str:
    return model_id_of(key, MCFG).model_rev


def test_labelled_items_split_and_lock(labelled) -> None:
    cfg, data_dir = labelled
    dev = labelled_items(cfg, data_dir, "dev")
    assert set(dev["split"]) == {"dev"} and len(dev) == 6  # dev = draw order 1-6 in the fixture
    with pytest.raises(SplitLockedError, match="--final"):
        check_split("test", False, cfg, data_dir)
    with pytest.raises(SplitLockedError, match="Phase 3 is not closed"):
        check_split("test", True, cfg, data_dir)
    with pytest.raises(SplitLockedError, match="test split only"):
        check_split("dev", True, cfg, data_dir)


def test_cli_score_and_evaluate_dev(labelled) -> None:
    _, data_dir = labelled
    scored = runner.invoke(cli.app, ["score", "gold", "-m", "A", "-m", "B"])
    assert scored.exit_code == 0, scored.output
    assert runner.invoke(cli.app, ["score", "gold", "-m", "A"]).output.count("scored 0") == 1
    result = runner.invoke(cli.app, ["evaluate", "gold"])
    assert result.exit_code == 0, result.output
    report = json.loads((data_dir / "processed" / "eval" / "gold_dev.json").read_text())
    assert set(report["models"]) == {"A", "B"} and report["split"] == "dev"
    assert (data_dir / "processed" / "eval" / "temperatures.json").exists()


def test_cli_refuses_test_split_and_unknown_models(labelled) -> None:
    locked = runner.invoke(cli.app, ["score", "gold", "-m", "A", "--split", "test"])
    assert locked.exit_code == 1 and "--final" in locked.output
    final = runner.invoke(cli.app, ["evaluate", "gold", "--split", "test", "--final"])
    assert final.exit_code == 1 and "Phase 3 is not closed" in final.output
    unknown = runner.invoke(cli.app, ["score", "gold", "-m", "Z"])
    assert unknown.exit_code == 1 and "unknown model" in unknown.output


def test_cli_evaluate_without_scores_fails(labelled) -> None:
    result = runner.invoke(cli.app, ["evaluate", "gold"])
    assert result.exit_code == 1 and "score gold" in result.output


def test_cli_score_corpus_resumes_and_refuses_llms(labelled) -> None:
    _, data_dir = labelled
    n = len(pd.read_parquet(data_dir / "interim" / "articles.parquet"))
    first = runner.invoke(cli.app, ["score", "corpus", "-m", "A", "--limit", "5"])
    assert first.exit_code == 0 and "0 cached, 5 to score" in first.output, first.output
    rest = runner.invoke(cli.app, ["score", "corpus", "-m", "A"])
    assert f"5 cached, {n - 5} to score" in rest.output
    assert len(ScoreStore(data_dir / "processed" / "scores", "A").load()) == n
    llm = runner.invoke(cli.app, ["score", "corpus", "-m", "E"])
    assert llm.exit_code == 1 and "stage-2" in llm.output


def test_split_on_oom_halves_batches_until_they_fit_and_keeps_order() -> None:
    import torch

    from fearindex.models.hf_models import split_on_oom

    seen: list[int] = []

    def run(texts: list[str]) -> np.ndarray:
        seen.append(len(texts))
        if len(texts) > 2:
            raise torch.cuda.OutOfMemoryError("synthetic")
        return np.array([[float(t)] for t in texts])

    out = split_on_oom(run, [str(i) for i in range(7)])
    assert out[:, 0].tolist() == list(range(7))
    assert seen == [7, 3, 1, 2, 4, 2, 2]  # each oversize batch halves until it fits
    with pytest.raises(torch.cuda.OutOfMemoryError):
        split_on_oom(lambda t: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("x")), ["a"])
