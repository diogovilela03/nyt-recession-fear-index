"""Model E: letter probabilities, class mapping, server command, scorer (mocked llama-server)."""

import math

import pytest
import responses

from fearindex.models import llm
from fearindex.models.base import validate_scores
from fearindex.models.gold import model_id_of
from fearindex.models_config import load_models_config

CFG = load_models_config().llm["E"]
URL = f"http://127.0.0.1:{CFG.port}"


def top(**probs: float) -> list[dict]:
    return [{"token": t, "logprob": math.log(p)} for t, p in probs.items()]


def test_letter_probs_renormalise_and_merge_token_variants() -> None:
    probs = llm.letter_probs(top(**{"B": 0.6, " B": 0.1, "A": 0.2, "x": 0.1}))
    assert probs["B"] == pytest.approx(0.7 / 0.9) and probs["A"] == pytest.approx(0.2 / 0.9)
    assert sum(probs.values()) == pytest.approx(1.0)


def test_letter_probs_refuse_a_non_letter_answer() -> None:
    with pytest.raises(llm.LlmError, match="carry only"):
        llm.letter_probs(top(Sure=0.9, A=0.05))


def test_class_probs_mapping() -> None:
    out = llm.class_probs({"A": 0.2, "B": 0.4, "C": 0.2, "D": 0.2})
    assert out["p_relevant"] == pytest.approx(0.8)
    assert out["p_fear"] == pytest.approx(0.5) and out["p_no_fear"] == pytest.approx(0.25)
    sure_not = llm.class_probs({"A": 1.0, "B": 0.0, "C": 0.0, "D": 0.0})
    assert sure_not["p_relevant"] == 0 and sure_not["p_fear"] == pytest.approx(1 / 3)


def test_server_command_is_local_and_pinned() -> None:
    cmd = llm.server_command(CFG)
    assert cmd[0].endswith("llama-server.exe")
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[cmd.index("-ngl") + 1] == "16"
    assert cmd[cmd.index("--reasoning") + 1] == "off"


class FakeServer:
    url = URL

    def __init__(self) -> None:
        self.started = self.closed = 0

    def start(self) -> None:
        self.started += 1

    def close(self) -> None:
        self.closed += 1


def reply(probs: dict) -> dict:
    return {"choices": [{"logprobs": {"content": [{"top_logprobs": top(**probs)}]}}]}


@responses.activate
def test_scorer_sends_one_token_requests_and_maps_letters() -> None:
    responses.post(f"{URL}/v1/chat/completions", json=reply({"B": 0.9, "A": 0.05, "D": 0.05}))
    server = FakeServer()
    scorer = llm.LlmScorer("E", CFG, server=server)
    out = scorer.score(["synthetic one", "synthetic two"])
    validate_scores(out)
    assert out["p_fear"].iloc[0] > 0.9 and len(out) == 2
    assert server.started == 1  # started once, lazily
    sent = responses.calls[0].request.body.decode()
    assert '"max_tokens": 1' in sent and '"temperature": 0' in sent and "synthetic one" in sent
    scorer.close()
    assert server.closed == 1
    assert scorer.model_id == model_id_of("E", load_models_config())


@responses.activate
def test_scorer_errors_do_not_echo_the_body() -> None:
    responses.post(f"{URL}/v1/chat/completions", status=500, body="synthetic article text")
    scorer = llm.LlmScorer("E", CFG, server=FakeServer())
    with pytest.raises(llm.LlmError) as exc:
        scorer.score(["x"])
    assert "synthetic" not in str(exc.value)
    responses.replace(responses.POST, f"{URL}/v1/chat/completions", json={"choices": []})
    with pytest.raises(llm.LlmError, match="log-probabilities"):
        scorer.score(["x"])


def test_server_start_fails_cleanly_when_the_binary_exits(monkeypatch) -> None:
    class Proc:
        returncode = 3

        def poll(self) -> int:
            return 3

    monkeypatch.setattr(llm.subprocess, "Popen", lambda *a, **k: Proc())
    with pytest.raises(llm.LlmError, match="exited with code 3"):
        llm.LlamaServer(CFG, startup_s=5).start()
