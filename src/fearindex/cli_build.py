"""`python -m fearindex build-articles` — Phase 2 text pipeline (no network)."""

from __future__ import annotations

import json

import typer

from fearindex.config import Settings
from fearindex.data.cache import RawCache, write_bytes_durable, write_parquet_durable
from fearindex.data_config import load_data_config
from fearindex.text.articles import ArticlesSchemaError, MissingMonthError
from fearindex.text.build import build_articles
from fearindex.text_config import load_text_config


def build_articles_cmd() -> None:
    """Clean, filter, de-duplicate and session-align NYT articles -> interim/articles.parquet."""
    settings, data_cfg, text_cfg = Settings(), load_data_config(), load_text_config()
    cache = RawCache(settings.raw_dir, compress=data_cfg.nyt.compress)
    try:
        frame, summary = build_articles(cache, data_cfg, text_cfg)
    except (MissingMonthError, ArticlesSchemaError) as exc:
        typer.echo(f"build-articles failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    out_dir = settings.data_dir / "interim"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_parquet_durable(frame, out_dir / "articles.parquet")
    funnel = json.dumps(summary, indent=2, default=str).encode("utf-8")
    write_bytes_durable(out_dir / "funnel.json", funnel)
    for s in summary["stages"]:
        typer.echo(f"  {s['stage']:<18} kept {s['kept']:>8,}  dropped {s['dropped']:>8,}")
    typer.echo(f"wrote {len(frame):,} articles -> {out_dir / 'articles.parquet'}")
