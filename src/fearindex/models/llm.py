"""Model E: a small instruct LLM run by a local llama.cpp server (Vulkan build, docs/PROBES.md).

Each article is one chat request at temperature 0 that may produce a single token. The prompt asks
for one letter (A not relevant, B fear, C neutral/mixed, D no fear) and the class probabilities come
from that token's log-probabilities, renormalised over the four letters:
p_relevant = 1 - P(A); stance = P(B), P(C), P(D) renormalised.
The long instructions are identical for every article, so llama-server's prompt cache reuses them
and each request only processes the article's own tokens.

The server listens on 127.0.0.1 only and its output is discarded (no article text in logs).
"""

from __future__ import annotations

import math
import subprocess
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from fearindex.config import PROJECT_ROOT
from fearindex.models.base import ModelId
from fearindex.models_config import PROMPTS_DIR, LlmModel

LETTERS = {"A": "not_relevant", "B": "fear", "C": "neutral_mixed", "D": "no_fear"}
MIN_LETTER_MASS = 0.5  # below this the model is not answering with a letter
FLOOR = 1e-9


class LlmError(RuntimeError):
    """The server failed to start, or a reply has no usable letter probabilities."""


def server_command(cfg: LlmModel, root: Path = PROJECT_ROOT) -> list[str]:
    return [
        str(root / cfg.runtime / "llama-server.exe"),
        "-m", str(root / cfg.gguf),
        "-ngl", str(cfg.gpu_layers),
        "-dev", cfg.device,
        "--host", "127.0.0.1",
        "--port", str(cfg.port),
        "-c", str(cfg.context),
        "-np", "1",
        "--reasoning", "off",
        "--cache-prompt",
    ]  # fmt: skip


class LlamaServer:
    """Starts llama-server on localhost, waits for /health, stops it on close."""

    def __init__(self, cfg: LlmModel, startup_s: float = 180.0) -> None:
        self.cfg = cfg
        self.url = f"http://127.0.0.1:{cfg.port}"
        self.startup_s = startup_s
        self.proc: subprocess.Popen | None = None

    def start(self) -> None:
        self.proc = subprocess.Popen(
            server_command(self.cfg), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        deadline = time.monotonic() + self.startup_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise LlmError(f"llama-server exited with code {self.proc.returncode}")
            if _healthy(self.url):
                return
            time.sleep(1.0)
        self.close()
        raise LlmError(f"llama-server not ready after {self.startup_s:.0f}s")

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


def _healthy(url: str) -> bool:
    try:
        return requests.get(f"{url}/health", timeout=2).status_code == 200
    except requests.RequestException:
        return False


def letter_probs(
    top_logprobs: list[dict[str, Any]], letters: Iterable[str] = tuple(LETTERS)
) -> dict[str, float]:
    """P(letter) from the first token's top log-probabilities, renormalised over `letters`."""
    mass = dict.fromkeys(letters, 0.0)
    for item in top_logprobs:
        token = str(item.get("token", "")).strip().upper()
        if token in mass:
            mass[token] += math.exp(float(item["logprob"]))
    total = sum(mass.values())
    if total < MIN_LETTER_MASS:
        raise LlmError(f"letters {''.join(mass)} carry only {total:.2f} of the probability")
    return {k: v / total for k, v in mass.items()}


def class_probs(letters: dict[str, float]) -> dict[str, float]:
    """Map letter probabilities to the score columns."""
    stance = np.array([max(letters[k], FLOOR) for k in ("B", "C", "D")])
    stance = stance / stance.sum()
    return {
        "p_relevant": 1.0 - letters["A"],
        "p_fear": float(stance[0]),
        "p_neutral_mixed": float(stance[1]),
        "p_no_fear": float(stance[2]),
    }


def build_messages(system: str, text: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": system}, {"role": "user", "content": text}]


def first_token_logprobs(
    session: requests.Session, server: LlamaServer, cfg: LlmModel, system: str, text: str
) -> list[dict[str, Any]]:
    """One temperature-0 request for a single token; returns its top log-probabilities."""
    payload = {
        "messages": build_messages(system, text),
        "max_tokens": 1,
        "temperature": 0,
        "seed": 0,
        "logprobs": True,
        "top_logprobs": cfg.top_logprobs,
        "cache_prompt": True,
    }
    resp = session.post(f"{server.url}/v1/chat/completions", json=payload, timeout=cfg.timeout_s)
    if resp.status_code != 200:
        raise LlmError(f"llama-server HTTP {resp.status_code}")  # body may echo the article
    try:
        return resp.json()["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise LlmError("reply has no token log-probabilities") from exc


class LlmScorer:
    """E: scores texts one request at a time against a running llama-server."""

    def __init__(self, key: str, cfg: LlmModel, server: LlamaServer | None = None) -> None:
        self.model_id = ModelId(key, f"{cfg.revision}+{Path(cfg.runtime).name}", cfg.prompt_ver)
        self.cfg = cfg
        self.system = (PROMPTS_DIR / cfg.prompt).read_text(encoding="utf-8")
        self.server = server or LlamaServer(cfg)
        self.session = requests.Session()
        self._started = False

    def score(self, texts: list[str]) -> pd.DataFrame:
        if not self._started:
            self.server.start()
            self._started = True
        return pd.DataFrame([class_probs(self._ask(t)) for t in texts])

    def _ask(self, text: str) -> dict[str, float]:
        return letter_probs(
            first_token_logprobs(self.session, self.server, self.cfg, self.system, text)
        )

    def close(self) -> None:
        self.session.close()
        self.server.close()
