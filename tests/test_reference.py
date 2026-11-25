"""Reference annotator: prompt, parsing, retries, approval and cap gates, CLI (mocked HTTP)."""

import json
from pathlib import Path

import pandas as pd
import pytest
import requests
import responses
from tests.gold_helpers import approved
from typer.testing import CliRunner

from fearindex import cli, cli_gold
from fearindex.config import KEY_FIELDS, Settings
from fearindex.data.pacing import Pacer
from fearindex.gold import reference as ref
from fearindex.gold_config import load_gold_config

PROJECT = load_gold_config().reference
URL = PROJECT.endpoint
CFG = PROJECT.model_copy(update={"provider_approved": False})  # the gate, tested explicitly
OK = PROJECT.model_copy(update={"provider_approved": True, "backoff_s": 0.0})


def reply(content: str) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def no_wait() -> Pacer:
    return Pacer(0.0, lambda _: None)


def items(n: int = 3) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "article_id": [f"{i:016x}" for i in range(n)],
            "draw_order": range(n, 0, -1),
            "section_group": "business",
            "headline": [f"Synthetic headline {i}" for i in range(n)],
            "abstract": "Synthetic abstract.",
        }
    )


def test_project_prompt_is_versioned_and_pins_the_provider() -> None:
    prompt = ref.load_prompt(PROJECT)
    assert prompt.version == "reference_annotator_v1" and len(prompt.sha) == 16
    assert PROJECT.routed_model == "meta-llama/Llama-3.3-70B-Instruct:deepinfra"
    assert PROJECT.provider_approved is True  # approved by Diogo 2026-11-19


def test_messages_carry_section_headline_abstract_only() -> None:
    msgs = ref.build_messages(ref.Prompt("p_v1", "SYSTEM"), "us", "Head", "Abs")
    assert msgs[0] == {"role": "system", "content": "SYSTEM"}
    assert msgs[1]["content"] == "Section: us\nHeadline: Head\nAbstract: Abs"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"relevant": false, "stance": null}', (False, None)),
        ('Sure: {"relevant": true, "stance": "fear"}', (True, "fear")),
        ('{"relevant": true, "stance": "no_fear"}', (True, "no_fear")),
        ('{"relevant": false}', (False, None)),
    ],
)
def test_parse_reply_accepts_the_four_labels(text, expected) -> None:
    assert ref.parse_reply(text) == expected


@pytest.mark.parametrize(
    "text",
    ["no json here", '{"relevant": true}', '{"relevant": true, "stance": "panic"}', "{bad json}"],
)
def test_parse_reply_rejects_anything_else(text) -> None:
    with pytest.raises(ref.ReplyError):
        ref.parse_reply(text)


@responses.activate
def test_ask_sends_temperature_zero_to_the_pinned_provider_and_retries_429() -> None:
    responses.post(URL, status=429, json={"error": "rate"})
    responses.post(URL, json=reply('{"relevant": true, "stance": "fear"}'))
    with requests.Session() as s:
        out = ref.ask(s, OK, "hf-secret", [{"role": "user", "content": "x"}], no_wait())
    assert "fear" in out
    sent = json.loads(responses.calls[1].request.body)
    assert sent["model"] == "meta-llama/Llama-3.3-70B-Instruct:deepinfra"
    assert sent["temperature"] == 0
    assert responses.calls[1].request.headers["Authorization"] == "Bearer hf-secret"


@responses.activate
def test_ask_stops_on_auth_errors_without_echoing_the_body() -> None:
    responses.post(URL, status=401, json={"error": "token hf-secret is invalid"})
    with requests.Session() as s, pytest.raises(ref.ReferenceError) as exc:
        ref.ask(s, OK, "hf-secret", [], no_wait())
    assert "hf-secret" not in str(exc.value)


@responses.activate
def test_ask_gives_up_after_max_attempts() -> None:
    for _ in range(OK.max_attempts):
        responses.post(URL, status=503)
    with requests.Session() as s, pytest.raises(ref.ReplyError, match="gave up"):
        ref.ask(s, OK, "t", [], no_wait())


def test_run_needs_approval_and_respects_the_licence_cap() -> None:
    with pytest.raises(ref.ReferenceError, match="not approved"):
        ref.check_run(CFG, items())
    with pytest.raises(ref.ReferenceError, match="licence cap"):
        ref.check_run(OK, pd.DataFrame({"article_id": range(401)}))


@responses.activate
def test_annotate_skips_done_saves_each_label_and_continues_past_bad_replies(
    tmp_path: Path,
) -> None:
    responses.post(URL, json=reply("not json"))
    responses.post(URL, json=reply('{"relevant": true, "stance": "no_fear"}'))
    path = tmp_path / "reference.jsonl"
    prompt = ref.Prompt("reference_annotator_v1", "SYSTEM")
    done = {f"{2:016x}"}  # draw order 1: already labelled
    with requests.Session() as s:
        results = ref.annotate(
            s, OK, "t", prompt, items(), done, no_wait(), ref.save_reference(path)
        )
    assert [r.status for r in results] == ["skipped", "invalid", "ok"]  # in draw order
    saved = ref.load_reference(path)
    assert saved["article_id"].tolist() == [f"{0:016x}"]
    assert saved.loc[0, "model_rev"] == CFG.model_rev and saved.loc[0, "prompt_sha"] == prompt.sha
    assert "Synthetic" not in path.read_text(encoding="utf-8")  # no article text stored
    assert ref.done_ids(saved, OK, prompt) == {f"{0:016x}"}
    assert ref.done_ids(saved, OK, ref.Prompt("reference_annotator_v1", "EDITED")) == set()


# --- CLI ----------------------------------------------------------------------------------

runner = CliRunner()


@pytest.fixture
def ref_env(data_dir: Path, monkeypatch: pytest.MonkeyPatch):
    for name in (f.upper() for f in KEY_FIELDS):
        monkeypatch.delenv(name, raising=False)
    runner.invoke(cli.app, ["gold", "draw"])
    return data_dir


def use_config(monkeypatch, reference) -> None:
    cfg = approved(load_gold_config())
    cfg = cfg.model_copy(update={"reference": reference})
    monkeypatch.setattr(cli_gold, "load_gold_config", lambda: cfg)


def test_cli_reference_refuses_without_approval(ref_env, monkeypatch) -> None:
    use_config(monkeypatch, CFG)
    result = runner.invoke(cli.app, ["gold", "reference", "--limit", "2"])
    assert result.exit_code == 1 and "not approved" in result.output


def test_cli_reference_needs_a_token(ref_env, monkeypatch) -> None:
    use_config(monkeypatch, OK)
    result = runner.invoke(cli.app, ["gold", "reference", "--limit", "2"])
    assert result.exit_code == 1 and "HF_TOKEN" in result.output


@responses.activate
def test_cli_reference_labels_resumes_and_feeds_agreement(ref_env, monkeypatch) -> None:
    use_config(monkeypatch, OK.model_copy(update={"min_interval_s": 0.001}))
    monkeypatch.setattr(
        cli_gold, "Settings", lambda: Settings(_env_file=None, data_dir=ref_env, hf_token="hf-x")
    )
    responses.post(URL, json=reply('{"relevant": true, "stance": "fear"}'))
    first = runner.invoke(cli.app, ["gold", "reference", "--limit", "3"])
    assert first.exit_code == 0, first.output
    assert "{'ok': 3}" in first.output and "hf-x" not in first.output
    again = runner.invoke(cli.app, ["gold", "reference", "--limit", "3"])
    assert "{'skipped': 3}" in again.output and len(responses.calls) == 3  # resumed, no resend
    result = runner.invoke(cli.app, ["gold", "agreement", "--against", "reference"])
    assert result.exit_code == 0, result.output
    assert (ref_env / "gold" / "agreement_reference_v1.json").exists()
    assert runner.invoke(cli.app, ["gold", "agreement", "--against", "x"]).exit_code == 1
