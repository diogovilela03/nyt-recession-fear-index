"""`python -m fearindex report ...` — Phase 10: events, exports, licence check, notebook.

    report events         candidate events -> data/processed/events_candidates.json (review it)
    report exports        data/exports/<version>/ (derived numbers + approved events) + manifest
    report licence-check  no NYT headline/abstract text in tracked files, exports or notebooks
    report notebook       rebuild and execute notebooks/report.ipynb (artifacts only, no network)

Nothing here prints article text: commands report counts, files, lines and article ids.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd
import typer

from fearindex.config import PROJECT_ROOT, Settings
from fearindex.data_config import load_data_config
from fearindex.evaluation_config import load_evaluation_config
from fearindex.models.base import ScoreStore
from fearindex.models.gold import model_id_of
from fearindex.models_config import load_models_config
from fearindex.report import events as ev
from fearindex.report import exports as ex
from fearindex.report.licence import fingerprints, scan_files
from fearindex.report_config import ReportConfig, load_report_config
from fearindex.sectors_config import load_sectors_config

report_app = typer.Typer(
    help="Phase 10: exports, events, licence check, notebook.", pretty_exceptions_show_locals=False
)
CANDIDATES = "events_candidates.json"
NOTEBOOK = PROJECT_ROOT / "notebooks" / "report.ipynb"


def _fail(message: str) -> None:
    typer.echo(message, err=True)
    raise typer.Exit(code=1)


def _candidates_path(settings: Settings) -> Path:
    return settings.data_dir / "processed" / CANDIDATES


def _read_candidates(settings: Settings) -> list[dict]:
    path = _candidates_path(settings)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


@report_app.command("events")
def events_cmd() -> None:
    """Propose event candidates by the fixed rule; keeps earlier approvals and notes."""
    settings, rcfg, mcfg = Settings(), load_report_config(), load_models_config()
    key = rcfg.events.model
    processed = settings.data_dir / "processed"
    daily = pd.read_parquet(processed / f"daily_{key}.parquet")
    scores = ScoreStore(processed / "scores", key).current(model_id_of(key, mcfg))
    articles = pd.read_parquet(
        settings.data_dir / "interim" / "articles.parquet",
        columns=["article_id", "session", "headline", "web_url"],
    )
    fresh = ev.candidates(daily, scores, articles, rcfg.events)
    merged = ev.merge_reviews(fresh, _read_candidates(settings))
    path = _candidates_path(settings)
    path.write_text(json.dumps(merged, indent=1, ensure_ascii=False), encoding="utf-8")
    approved = sum(e["approved"] is True for e in merged)
    typer.echo(f"{len(merged)} candidates ({approved} approved) -> {path}")
    typer.echo('review it locally: set "approved": true and write a short "note" per event')


@report_app.command("exports")
def exports_cmd() -> None:
    """Build data/exports/<version>/ and its manifest (fails above the size limit)."""
    settings, rcfg = Settings(), load_report_config()
    try:
        out_dir = build_exports(settings, rcfg)
    except (ex.ExportError, ev.EventsError, FileNotFoundError) as exc:
        _fail(f"report exports: {exc}")
    meta = json.loads((out_dir / "manifest.json").read_text())
    typer.echo(f"wrote {len(meta['files'])} files ({meta['total_mb']} MB) -> {out_dir}")


def build_exports(settings: Settings, rcfg: ReportConfig) -> Path:
    ecfg = load_evaluation_config()
    processed, eval_dir = settings.data_dir / "processed", settings.data_dir / "processed" / "eval"
    out_dir = settings.data_dir / "exports" / rcfg.exports_version
    out_dir.mkdir(parents=True, exist_ok=True)
    index = ex.daily_index(processed, ecfg.models, ecfg.attention_model)
    index.to_csv(out_dir / "daily_index.csv", index=False)
    ex.write_json(out_dir / "daily_index.json", index)
    gold = {p.stem: json.loads(p.read_text()) for p in sorted(eval_dir.glob("gold_*.json"))}
    ex.write_json(out_dir / "model_comparison.json", gold)
    ex.write_json(
        out_dir / "predictive_tests.json", ex.results(eval_dir, "market", ["tests", "validation"])
    )
    ex.write_json(
        out_dir / "sectors.json",
        ex.results(eval_dir, "sectors", ["tests", "volume", "crosscheck", "weekly"]),
    )
    ex.write_json(
        out_dir / "backtests.json",
        ex.results(eval_dir, "backtest", ["variants", "walk_forward", "random", "costs", "meta"]),
    )
    ex.write_json(
        out_dir / "funnel.json",
        json.loads((settings.data_dir / "interim" / "funnel.json").read_text()),
    )
    events = ev.published(_read_candidates(settings), rcfg.events)
    ex.write_json(
        out_dir / "events.json",
        {"attribution": "Headlines and links: The New York Times", "events": events},
    )
    meta = _manifest_meta(settings, ecfg)
    ex.write_json(out_dir / "manifest.json", ex.manifest(out_dir, meta, rcfg.max_export_mb))
    return out_dir


def _manifest_meta(settings: Settings, ecfg) -> dict:
    data, mcfg, scfg = load_data_config(), load_models_config(), load_sectors_config()
    log = settings.data_dir / "processed" / "final_runs.jsonl"
    kinds = (
        [json.loads(ln)["kind"] for ln in log.read_text().splitlines() if ln.strip()]
        if log.exists()
        else []
    )
    return {
        "news_window": {"start": str(data.history.start), "end": str(data.history.end)},
        "market_data_snapshot": str(data.history.snapshot_end),
        "in_sample_end": str(ecfg.in_sample_end),
        "out_of_sample": {"start": str(ecfg.oos_start), "end": str(ecfg.oos_end)},
        "final_runs_logged": kinds,
        "results_status": "final"
        if "market_oos" in kinds
        else "in-sample only (final run pending)",
        "models": {k: model_id_of(k, mcfg).__dict__ for k in ecfg.models},
        "sector_prompt": scfg.prompt_ver,
        "git": ex.git_state(),
    }


@report_app.command("licence-check")
def licence_check_cmd() -> None:
    """Fail if any NYT headline or abstract text appears outside data/ (approved events aside)."""
    settings, rcfg = Settings(), load_report_config()
    articles = pd.read_parquet(
        settings.data_dir / "interim" / "articles.parquet",
        columns=["article_id", "headline", "abstract"],
    )
    fp = fingerprints(articles, rcfg.licence.shingle_words, rcfg.licence.min_headline_words)
    allowed = {e["web_url"] for e in _read_candidates(settings) if e.get("approved") is True}
    findings = scan_files(_scan_paths(rcfg), fp, allowed, PROJECT_ROOT)
    typer.echo(f"scanned for {len(fp.hashes)} fingerprints of {len(articles)} articles")
    if findings:
        for f in findings[:50]:
            typer.echo(f"  {f['file']}:{f['line']}  article {f['article_id']}")
        _fail(f"licence check FAILED: {len(findings)} findings (text not shown)")
    typer.echo("licence check passed: no NYT headline or abstract text found")


def _scan_paths(rcfg: ReportConfig) -> list[Path]:
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    paths = [PROJECT_ROOT / p for p in tracked]
    for pattern in rcfg.licence.scan_globs:
        paths += [p for p in PROJECT_ROOT.glob(pattern) if p.is_file()]
    return paths


@report_app.command("notebook")
def notebook_cmd(timeout: int = typer.Option(600, help="Seconds per cell")) -> None:
    """Rebuild notebooks/report.ipynb and execute it from cached artifacts."""
    import nbformat
    from nbclient import NotebookClient

    from fearindex.report.notebook_build import build

    nb = build()  # the notebook's source of truth is fearindex.report.notebook_build
    NotebookClient(
        nb,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOK.parent)}},
    ).execute()
    nbformat.write(nb, NOTEBOOK)
    typer.echo(f"executed {NOTEBOOK.relative_to(PROJECT_ROOT)} ({len(nb.cells)} cells)")
