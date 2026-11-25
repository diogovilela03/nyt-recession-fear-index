"""Reference annotator: a ~70B open model labels the gold set with the guide as its prompt.

Licence exception (CLAUDE.md, PLAN.md 1.5): only gold-set headlines + abstracts (at most 400),
one request at a time, to one pinned provider that does not retain inputs, approved by Diogo.
Nothing else is ever sent. Replies are parsed into labels; raw replies, prompts and article text
are never written. Errors carry the HTTP status only, never a response body.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import requests
from pydantic import BaseModel, ConfigDict, Field

from fearindex.config import PROJECT_ROOT
from fearindex.data.pacing import Pacer
from fearindex.gold.labels import append_jsonl, now_utc, read_events
from fearindex.gold_config import ReferenceConfig

MAX_REFERENCE_ARTICLES = 400  # licence cap: never send more gold articles than this
STOP_STATUSES = frozenset({401, 402, 403})  # bad token, no credit, forbidden: stop the run
RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
JSON_RE = re.compile(r"\{[^{}]*\}")
PROMPTS_DIR = PROJECT_ROOT / "prompts"


class ReferenceError(RuntimeError):
    """The run can't continue (approval, cap, auth, quota)."""


class ReplyError(ValueError):
    """A reply that isn't one of the four allowed JSON labels."""


class ReferenceEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", protected_namespaces=())

    article_id: str = Field(pattern=r"^[0-9a-f]{16}$")
    relevant: bool
    stance: Literal["fear", "neutral_mixed", "no_fear"] | None
    model: str
    model_rev: str
    provider: str
    prompt_ver: str
    prompt_sha: str
    labelled_at: datetime


@dataclass(frozen=True)
class Prompt:
    version: str
    text: str

    @property
    def sha(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:16]


def load_prompt(cfg: ReferenceConfig, root: Path = PROMPTS_DIR) -> Prompt:
    return Prompt(cfg.prompt_ver, (root / cfg.prompt).read_text(encoding="utf-8"))


def build_messages(prompt: Prompt, section: str, headline: str, abstract: str) -> list[dict]:
    """What the model sees: the same fields as the human labeller (no date, no scores)."""
    user = f"Section: {section}\nHeadline: {headline}\nAbstract: {abstract}"
    return [{"role": "system", "content": prompt.text}, {"role": "user", "content": user}]


def parse_reply(text: str) -> tuple[bool, str | None]:
    """(relevant, stance) from the first JSON object in the reply."""
    match = JSON_RE.search(text or "")
    if not match:
        raise ReplyError("no JSON object in the reply")
    try:
        data = json.loads(match.group(0))
    except ValueError as exc:
        raise ReplyError("reply JSON does not parse") from exc
    relevant, stance = data.get("relevant"), data.get("stance")
    if relevant is False and stance in (None, "null", ""):
        return False, None
    if relevant is True and stance in ("fear", "neutral_mixed", "no_fear"):
        return True, stance
    raise ReplyError("reply is not one of the four allowed labels")


def _content(body: Any) -> str:
    try:
        return str(body["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError) as exc:
        raise ReplyError("unexpected response shape") from exc


def ask(
    session: requests.Session,
    cfg: ReferenceConfig,
    token: str,
    messages: list[dict],
    pacer: Pacer,
) -> str:
    """One chat completion at temperature 0, retried on 429/5xx/timeouts."""
    payload = {
        "model": cfg.routed_model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": cfg.max_tokens,
        "stream": False,
    }
    headers = {"Authorization": f"Bearer {token}"}
    last = "no attempt made"
    for attempt in range(cfg.max_attempts):
        if attempt:
            pacer.sleep(cfg.backoff_s)
        pacer.wait()
        try:
            resp = session.post(cfg.endpoint, json=payload, headers=headers, timeout=cfg.timeout_s)
        except requests.RequestException as exc:
            last = f"network error: {type(exc).__name__}"
            continue
        if resp.status_code in STOP_STATUSES:
            raise ReferenceError(f"HTTP {resp.status_code}: check HF_TOKEN and provider credit")
        if resp.status_code in RETRY_STATUSES:
            last = f"HTTP {resp.status_code}"
            continue
        if resp.status_code >= 400:
            raise ReplyError(f"HTTP {resp.status_code}")
        return _content(resp.json())
    raise ReplyError(f"gave up after {cfg.max_attempts} attempts ({last})")


@dataclass(frozen=True)
class ItemResult:
    article_id: str
    status: str  # ok | skipped | invalid
    event: ReferenceEvent | None = None
    error: str | None = None


def check_run(cfg: ReferenceConfig, items: pd.DataFrame) -> None:
    if not cfg.provider_approved:
        raise ReferenceError("provider not approved (set reference.provider_approved)")
    if len(items) > MAX_REFERENCE_ARTICLES:
        raise ReferenceError(f"{len(items)} articles exceeds the licence cap of 400")


def annotate(
    session: requests.Session,
    cfg: ReferenceConfig,
    token: str,
    prompt: Prompt,
    items: pd.DataFrame,
    done: set[str],
    pacer: Pacer,
    save: Callable[[ReferenceEvent], None],
    on_progress: Callable[[ItemResult], None] = lambda _: None,
) -> list[ItemResult]:
    """Label every item not in `done`, in draw order; each label is saved as soon as it lands."""
    check_run(cfg, items)
    results = []
    for row in _ordered(items):
        result = _one(session, cfg, token, prompt, row, done, pacer)
        if result.event is not None:
            save(result.event)
        on_progress(result)
        results.append(result)
    return results


def _ordered(items: pd.DataFrame) -> Iterable[Any]:
    return items.sort_values("draw_order").itertuples(index=False)


def _one(session, cfg, token, prompt, row, done, pacer) -> ItemResult:
    if row.article_id in done:
        return ItemResult(row.article_id, "skipped")
    messages = build_messages(prompt, row.section_group, row.headline, row.abstract)
    try:
        relevant, stance = parse_reply(ask(session, cfg, token, messages, pacer))
    except ReplyError as exc:
        return ItemResult(row.article_id, "invalid", error=str(exc))
    event = ReferenceEvent(
        article_id=row.article_id,
        relevant=relevant,
        stance=stance,
        model=cfg.model,
        model_rev=cfg.model_rev,
        provider=cfg.provider,
        prompt_ver=prompt.version,
        prompt_sha=prompt.sha,
        labelled_at=now_utc(),
    )
    return ItemResult(row.article_id, "ok", event=event)


def load_reference(path: Path) -> pd.DataFrame:
    """Reference labels in file order (same label columns as the human log, plus model info)."""
    cols = [*ReferenceEvent.model_fields, "seq"]
    return pd.DataFrame(read_events(path, ReferenceEvent), columns=cols)


def save_reference(path: Path) -> Callable[[ReferenceEvent], None]:
    return lambda event: append_jsonl(path, event)


def done_ids(reference: pd.DataFrame, cfg: ReferenceConfig, prompt: Prompt) -> set[str]:
    """Articles already labelled by this exact model, provider and prompt."""
    same = (
        (reference["model"] == cfg.model)
        & (reference["provider"] == cfg.provider)
        & (reference["prompt_sha"] == prompt.sha)
    )
    return set(reference.loc[same, "article_id"])


def current_reference(
    reference: pd.DataFrame, cfg: ReferenceConfig, prompt: Prompt
) -> pd.DataFrame:
    """Latest label per article from this exact model, provider and prompt (file order)."""
    same = reference[reference["article_id"].isin(done_ids(reference, cfg, prompt))]
    same = same[(same["model"] == cfg.model) & (same["prompt_sha"] == prompt.sha)]
    return same.sort_values("seq").drop_duplicates("article_id", keep="last").reset_index(drop=True)
