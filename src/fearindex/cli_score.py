"""`python -m fearindex score gold ...` and `evaluate gold ...` — Phase 4 on the gold set.

The test split is locked: it needs `--final`, which is refused until Phase 3 is closed and is
logged in data/processed/final_runs.jsonl. Scoring runs offline from the local HF cache.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from fearindex.cli_stage2 import stage2_cmd, stage2_plan_cmd
from fearindex.config import Settings
from fearindex.data.cache import write_bytes_durable
from fearindex.evaluation.gold_report import fit_temperatures, gold_report, joined
from fearindex.gold_config import load_gold_config
from fearindex.models.base import ScoreStore, by_length, score_items
from fearindex.models.gold import (
    SplitLockedError,
    check_split,
    labelled_items,
    log_final_run,
    model_id_of,
)
from fearindex.models.registry import build_scorer
from fearindex.models_config import load_models_config

score_app = typer.Typer(
    help="Phase 4: score articles with models A-E.", pretty_exceptions_show_locals=False
)
score_app.command("stage2-plan")(stage2_plan_cmd)
score_app.command("stage2")(stage2_cmd)
evaluate_app = typer.Typer(help="Phase 4: gold-set metrics.", pretty_exceptions_show_locals=False)


def _fail(message: str) -> None:
    typer.echo(message, err=True)
    raise typer.Exit(code=1)


def _store_root(settings: Settings) -> Path:
    return settings.data_dir / "processed" / "scores"


def _eval_dir(settings: Settings) -> Path:
    return settings.data_dir / "processed" / "eval"


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_bytes_durable(path, json.dumps(payload, indent=2, default=str).encode("utf-8"))


@score_app.command("gold")
def score_gold_cmd(
    model: Annotated[list[str], typer.Option("--model", "-m", help="Model keys, e.g. A or E8")],
    split: str = typer.Option("dev", help="dev, or test with --final"),
    final: bool = typer.Option(False, "--final", help="The single, logged test-split run"),
) -> None:
    """Score the labelled gold articles of one split (resumable; probabilities only)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # weights come from the local cache only
    settings, gold_cfg, mcfg = Settings(), load_gold_config(), load_models_config()
    try:
        check_split(split, final, gold_cfg, settings.data_dir)
        ids = [model_id_of(k, mcfg) for k in model]
    except (SplitLockedError, KeyError, ValueError) as exc:
        _fail(f"score gold: {exc}")
    items = labelled_items(gold_cfg, settings.data_dir, split)
    for key in model:
        store = ScoreStore(_store_root(settings), key)
        scorer = build_scorer(key, mcfg)
        try:
            n = score_items(scorer, items, store, mcfg.scoring.batch_size)
        finally:
            if close := getattr(scorer, "close", None):  # E stops its llama-server
                close()
        typer.echo(
            f"  {key}: scored {n}, {len(items) - n} already cached ({split}, {len(items)} articles)"
        )
    if final:
        typer.echo(
            f"logged final run -> {log_final_run(settings.data_dir, 'score_gold_test', ids)}"
        )


@score_app.command("corpus")
def score_corpus_cmd(
    model: Annotated[list[str], typer.Option("--model", "-m", help="Model key(s): A, B, C, D")],
    limit: int = typer.Option(0, help="Score at most this many new articles (0 = all)"),
) -> None:
    """Phase 5 stage 1: score every filtered article (resumable overnight run, scores only)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    settings, mcfg = Settings(), load_models_config()
    try:
        [model_id_of(k, mcfg) for k in model]
    except (KeyError, ValueError) as exc:
        _fail(f"score corpus: {exc}")
    if bad := [k for k in model if k in mcfg.llm]:
        _fail(f"score corpus: {bad} are LLMs; they score the capped stage-2 set only")
    path = settings.data_dir / "interim" / "articles.parquet"
    items = by_length(pd.read_parquet(path, columns=["article_id", "text"]))
    for key in model:
        _score_corpus_one(key, items, settings, mcfg, limit)


def _score_corpus_one(key: str, items: pd.DataFrame, settings: Settings, mcfg, limit: int) -> None:
    store = ScoreStore(_store_root(settings), key)
    todo = items[~items["article_id"].isin(store.done(model_id_of(key, mcfg)))]
    cached = len(items) - len(todo)
    todo = todo.head(limit) if limit else todo
    typer.echo(f"  {key}: {cached} cached, {len(todo)} to score")
    scorer, step = build_scorer(key, mcfg), max(len(todo) // 20, 1)

    def progress(done: int, total: int) -> None:
        if done // step != (done - mcfg.scoring.batch_size) // step or done == total:
            typer.echo(f"    {key}: {done}/{total}")

    sc = mcfg.scoring
    score_items(scorer, todo, store, sc.batch_size, progress, chunk_rows=sc.chunk_rows)


@evaluate_app.command("gold")
def evaluate_gold_cmd(
    split: str = typer.Option("dev", help="dev, or test with --final"),
    final: bool = typer.Option(False, "--final", help="The single, logged test-split run"),
) -> None:
    """Metrics for every model scored on this split -> data/processed/eval/gold_<split>.json."""
    settings, gold_cfg, mcfg = Settings(), load_gold_config(), load_models_config()
    try:
        check_split(split, final, gold_cfg, settings.data_dir)
    except (SplitLockedError, ValueError) as exc:
        _fail(f"evaluate gold: {exc}")
    items = labelled_items(gold_cfg, settings.data_dir, split)
    scores = _scores_covering(settings, mcfg, items)
    if not scores:
        _fail(f"no model has scores for all {len(items)} {split} articles: run `score gold` first")
    temps_path = _eval_dir(settings) / "temperatures.json"
    if split == "dev":
        temps = fit_temperatures({k: joined(items, s) for k, s in scores.items()})
        _write_json(temps_path, temps)
    elif temps_path.exists():
        temps = json.loads(temps_path.read_text(encoding="utf-8"))
    else:
        _fail("no dev temperatures: run `evaluate gold --split dev` first")
    ev = mcfg.evaluation
    report = gold_report(items, scores, ev.baseline, ev.n_boot, ev.seed, temps)
    report |= {"split": split, "models_meta": {k: model_id_of(k, mcfg).__dict__ for k in scores}}
    out = _eval_dir(settings) / f"gold_{split}.json"
    _write_json(out, report)
    _print_table(report)
    if final:
        ids = [model_id_of(k, mcfg) for k in scores]
        typer.echo(
            f"logged final run -> {log_final_run(settings.data_dir, 'evaluate_gold_test', ids)}"
        )
    typer.echo(f"wrote {out}")


def _scores_covering(settings: Settings, mcfg, items) -> dict:
    out = {}
    for key in mcfg.keys:
        current = ScoreStore(_store_root(settings), key).current(model_id_of(key, mcfg))
        if set(items["article_id"]) <= set(current["article_id"]):
            out[key] = current
    return out


def _fmt(value: float | None) -> str:
    return "  -  " if value is None else f"{value:5.2f}"


def _print_table(report: dict) -> None:
    typer.echo(f"{report['n_articles']} articles, {report['n_relevant']} human-relevant")
    typer.echo("model  relF1  stanceF1 (95% CI)    Brier   ECE  Spearman  | all-view F1")
    for key, m in report["models"].items():
        rel = m["relevant"]
        lo, hi = rel.get("macro_f1_ci", (None, None))
        all_f1 = m.get("all", {}).get("macro_f1")
        typer.echo(
            f"  {key}    {_fmt(m.get('relevance_f1'))}  {_fmt(rel.get('macro_f1'))} "
            f"({_fmt(lo)}-{_fmt(hi)})  {_fmt(rel.get('brier'))} {_fmt(rel.get('ece'))}  "
            f"{_fmt(rel.get('spearman'))}   | {_fmt(all_f1)}"
        )
