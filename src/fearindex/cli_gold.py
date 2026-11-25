"""`python -m fearindex gold ...` — Phase 3 gold set (no network)."""

from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import sys
from pathlib import Path

import pandas as pd
import requests
import typer

from fearindex.config import MissingSecretError, Settings
from fearindex.data.cache import write_bytes_durable, write_parquet_durable
from fearindex.data.pacing import Pacer
from fearindex.gold import agreement as agr
from fearindex.gold import reference as ref
from fearindex.gold.labeller_access import ACCESS_CODE_ENV
from fearindex.gold.labels import current, final_labels, load_labels, torn_lines
from fearindex.gold.queue import GoldPaths, RelabelNotReady, relabel_opens_at, select_relabel
from fearindex.gold.sampling import DrawError, draw_gold, draw_summary
from fearindex.gold.workspace import load_items
from fearindex.gold_config import GoldConfig, load_gold_config

gold_app = typer.Typer(help="Phase 3 gold set.", pretty_exceptions_show_locals=False)
APP_PATH = Path(__file__).parent / "gold" / "labeller_app.py"
PORT = 8501


def _setup() -> tuple[Settings, GoldConfig, GoldPaths]:
    settings, cfg = Settings(), load_gold_config()
    return settings, cfg, GoldPaths(settings.data_dir / "gold", cfg.draw.version)


def _write_json(path: Path, payload: dict) -> None:
    write_bytes_durable(path, json.dumps(payload, indent=2, default=str).encode("utf-8"))


def _fail(message: str) -> None:
    typer.echo(message, err=True)
    raise typer.Exit(code=1)


@gold_app.command("draw")
def draw_cmd() -> None:
    """Draw the gold set once (ids + design weights) -> data/gold/draw_<version>.parquet."""
    settings, cfg, paths = _setup()
    if paths.draw.exists():
        _fail(f"{paths.draw.name} already exists; a draw is never redone (bump draw.version)")
    columns = ["article_id", "session", "section_group", "subjects"]
    articles = pd.read_parquet(settings.data_dir / "interim" / "articles.parquet", columns=columns)
    try:
        draw = draw_gold(articles, cfg.draw, cfg.splits.dev)
    except DrawError as exc:
        _fail(f"gold draw failed: {exc}")
    paths.root.mkdir(parents=True, exist_ok=True)
    write_parquet_durable(draw, paths.draw)
    summary = {"version": cfg.draw.version, "seed": cfg.draw.seed, "articles": len(articles)}
    summary |= draw_summary(draw)
    _write_json(paths.draw_summary, summary)
    typer.echo(json.dumps(summary, indent=2, default=str))


@gold_app.command("status")
def status_cmd() -> None:
    """Labelling progress per pass and split (counts only)."""
    _, cfg, paths = _setup()
    if not paths.draw.exists():
        _fail("no gold draw yet: run `python -m fearindex gold draw`")
    draw = pd.read_parquet(paths.draw, columns=["article_id", "split"])
    labels = load_labels(paths.labels)
    typer.echo(f"guide {cfg.labelling.guide_version} approved: {cfg.labelling.guide_approved}")
    if torn := torn_lines(paths.labels):
        typer.echo(f"  note: {torn} torn line(s) from an interrupted write were skipped")
    for pass_ in ("first", "relabel", "adjudicate"):
        done = current(labels, pass_).merge(draw, on="article_id")
        by_split = done["split"].value_counts().to_dict()
        typer.echo(f"  {pass_:<10} {len(done):>4} labelled  {by_split}")
    gold = final_labels(labels)
    typer.echo(f"  gold set   {len(gold):>4} labels  {gold['source'].value_counts().to_dict()}")


@gold_app.command("label")
def label_cmd(
    relabel: bool = typer.Option(False, "--relabel", help="Re-label pass"),
    adjudicate: bool = typer.Option(False, "--adjudicate", help="Settle reference disagreements"),
    lan: bool = typer.Option(False, "--lan", help="Serve on the home network (phone access)"),
) -> None:
    """Open the local Streamlit labeller (blind to model predictions)."""
    address = lan_ip() if lan else "localhost"  # LAN mode binds the home-network address only
    args = [sys.executable, "-m", "streamlit", "run", str(APP_PATH), f"--server.address={address}"]
    args += [f"--server.port={PORT}", "--browser.gatherUsageStats=false", "--server.headless=true"]
    if relabel and adjudicate:
        _fail("choose one of --relabel and --adjudicate")
    args += ["--"] + (["--relabel"] if relabel else []) + (["--adjudicate"] if adjudicate else [])
    env = dict(os.environ)
    if lan:
        code = secrets.token_urlsafe(9)
        env[ACCESS_CODE_ENV] = code
        typer.echo(f"On your phone (same Wi-Fi): http://{address}:{PORT}/?code={code}")
        typer.echo("The code is new on every start; without it the page shows nothing.")
    host = address if lan else "localhost"
    typer.echo(f"On this computer: http://{host}:{PORT}/" + (f"?code={code}" if lan else ""))
    raise typer.Exit(code=subprocess.call(args, env=env))


def lan_ip() -> str:
    """This machine's address on the local network (a UDP connect sends no packet)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.connect(("192.168.0.1", 9))
            return sock.getsockname()[0]
        except OSError:
            return "127.0.0.1"


@gold_app.command("relabel-set")
def relabel_set_cmd() -> None:
    """Fix the random re-label set once; the pass opens when its labels are `min_days` old."""
    _, cfg, paths = _setup()
    if paths.relabel.exists():
        _fail(f"{paths.relabel.name} already exists; the re-label set is fixed")
    first = current(load_labels(paths.labels), "first")
    r = cfg.relabel
    try:
        chosen = select_relabel(first, r.n, r.seed)
    except RelabelNotReady as exc:
        _fail(str(exc))
    write_parquet_durable(chosen, paths.relabel)
    opens = relabel_opens_at(first, chosen["article_id"].tolist(), r.min_days)
    typer.echo(f"re-label set: {len(chosen)} articles -> {paths.relabel}")
    typer.echo(f"the re-label pass opens on {opens:%Y-%m-%d %H:%M} UTC")


@gold_app.command("agreement")
def agreement_cmd(
    against: str = typer.Option("relabel", help="relabel (self, kappa gate) or reference (70B)"),
) -> None:
    """Cohen's kappa of your first-pass labels against the re-label pass or the reference model."""
    _, cfg, paths = _setup()
    if against not in ("relabel", "reference"):
        _fail("--against must be relabel or reference")
    labels = load_labels(paths.labels)
    first = current(labels, "first")
    if against == "relabel":
        second = current(labels, "relabel")
    else:
        prompt = ref.load_prompt(cfg.reference)
        second = ref.current_reference(ref.load_reference(paths.reference), cfg.reference, prompt)
    result = agr.agreement(first, second)
    if against == "relabel":
        result["required_n"] = cfg.relabel.n
        result["meets_target"] = agr.meets_target(result, cfg.relabel.kappa_target, cfg.relabel.n)
        result["target"] = cfg.relabel.kappa_target
    out_json, out_csv = paths.agreement_for(against)
    _write_json(out_json, result)
    log = agr.disagreements(first, second).to_csv(index=False).encode("utf-8")
    write_bytes_durable(out_csv, log)
    typer.echo(json.dumps(result, indent=2))


@gold_app.command("reference")
def reference_cmd(
    limit: int = typer.Option(0, help="Only the first N articles in draw order (0 = all)"),
) -> None:
    """Label the gold set with the pinned ~70B reference model (needs HF_TOKEN + approval)."""
    settings, cfg, paths = _setup()
    rcfg = cfg.reference
    if not paths.draw.exists():
        _fail("no gold draw yet: run `python -m fearindex gold draw`")
    draw = pd.read_parquet(paths.draw)
    items = load_items(settings.data_dir / "interim" / "articles.parquet", draw)
    items = items.sort_values("draw_order").head(limit) if limit else items
    prompt = ref.load_prompt(rcfg)
    try:
        ref.check_run(rcfg, items)
        token = settings.require("hf_token")
    except (ref.ReferenceError, MissingSecretError) as exc:
        _fail(f"gold reference: {exc}")
    done = ref.done_ids(ref.load_reference(paths.reference), rcfg, prompt)
    order = items.set_index("article_id")["draw_order"]

    def progress(r: ref.ItemResult) -> None:
        label = (r.event.stance or "not_relevant") if r.event else (r.error or "")
        typer.echo(f"  #{int(order[r.article_id]):>3}  {r.status:<8} {label}")

    typer.echo(f"{rcfg.routed_model} @ {rcfg.model_rev[:12]}, prompt {prompt.version}")
    with requests.Session() as session:
        try:
            results = ref.annotate(
                session,
                rcfg,
                token,
                prompt,
                items,
                done,
                Pacer(rcfg.min_interval_s),
                ref.save_reference(paths.reference),
                progress,
            )
        except ref.ReferenceError as exc:
            _fail(f"gold reference stopped: {exc}")
    counts = pd.Series([r.status for r in results]).value_counts().to_dict()
    typer.echo(f"reference: {counts}")
    if counts.get("invalid"):
        raise typer.Exit(code=1)
