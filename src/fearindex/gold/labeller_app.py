"""Streamlit labeller (local only): `python -m fearindex gold label [--relabel | --adjudicate]`.

Blind to model predictions; dates hidden unless configs/gold.yaml says otherwise; the re-label
pass never shows first-pass labels; the adjudication pass shows the two disagreeing labels
without saying which is yours. Every click is saved immediately and is tied to the article on
screen: a click on an article already labelled in this pass (another device, a double tap) is
ignored unless you came back to it with Back to correct it.

Keys (computer): 0 not relevant, 1 fear, 2 neutral/mixed, 3 no fear, b back, u unsure; ignored
while typing a note and on key repeat.
"""

from __future__ import annotations

import os
import sys

import streamlit as st

from fearindex.config import Settings
from fearindex.gold.adjudication import CLASS_TEXT
from fearindex.gold.labeller_access import access_allowed
from fearindex.gold.labels import LabelError
from fearindex.gold.workspace import Workspace, WorkspaceError, open_workspace
from fearindex.gold_config import load_gold_config

BUTTONS = (  # (choice, label, key)
    ("not_relevant", "Not relevant", "0"),
    ("fear", "Fear", "1"),
    ("neutral_mixed", "Neutral / mixed", "2"),
    ("no_fear", "No fear", "3"),
)
KEYS_JS = """<script>
const keys = {"0": "btn_not_relevant_", "1": "btn_fear_", "2": "btn_neutral_mixed_",
              "3": "btn_no_fear_", "b": "btn_back", "u": "unsure_"};
if (!window.__goldKeys) {
  window.__goldKeys = true;
  document.addEventListener("keydown", (e) => {
    const tag = (document.activeElement || {}).tagName;
    if (e.repeat || tag === "INPUT" || tag === "TEXTAREA") return;
    if (e.ctrlKey || e.altKey || e.metaKey) return;
    const key = keys[e.key.toLowerCase()];
    const el = key && document.querySelector(
      `[class*="st-key-${key}"] button, [class*="st-key-${key}"] input`);
    if (el) { e.preventDefault(); el.click(); }
  });
}
</script>"""


def _pass_from_argv() -> str:
    if "--adjudicate" in sys.argv:
        return "adjudicate"
    return "relabel" if "--relabel" in sys.argv else "first"


@st.cache_resource
def _workspace(pass_: str) -> Workspace:
    return open_workspace(load_gold_config(), Settings().data_dir, pass_)


def _save(ws: Workspace, article_id: str, choice: str) -> None:
    """Button callback: runs before the rerun, with the id of the article that was on screen."""
    editing = st.session_state.get("back") == article_id
    if not editing and article_id in set(ws.labelled()["article_id"]):
        st.session_state["flash"] = "That article was already labelled (another device?); ignored."
        return
    unsure = bool(st.session_state.get(f"unsure_{article_id}", False))
    note = st.session_state.get(f"note_{article_id}", "")
    try:
        ws.record(article_id, choice, unsure, note)
    except LabelError as exc:
        st.session_state["flash"] = str(exc)
        return
    st.session_state.pop("back", None)


def _back(ws: Workspace, shown: str | None) -> None:
    target = ws.previous(shown)
    if target is None:
        st.session_state["flash"] = "Nothing earlier to go back to."
        return
    st.session_state["back"] = target
    _prefill(ws, target)


def _prefill(ws: Workspace, article_id: str) -> None:
    """Seed the widgets with this pass's stored unsure flag and note (never another pass's)."""
    prior = ws.labelled().set_index("article_id")
    if article_id in prior.index:
        st.session_state[f"unsure_{article_id}"] = bool(prior.at[article_id, "unsure"])
        st.session_state[f"note_{article_id}"] = str(prior.at[article_id, "note"])


def _show_article(ws: Workspace, article_id: str) -> None:
    item = ws.items.loc[article_id]
    meta = [f"#{int(item['draw_order'])}", item["split"], item["section_group"]]
    if ws.cfg.labelling.show_date:
        meta.append(f"{item['published_et']:%Y-%m-%d}")
    st.caption(" · ".join(meta))
    st.markdown(f"### {item['headline']}")
    st.write(item["abstract"])
    if ws.pass_ == "adjudicate":
        _show_options(ws, article_id)
    prior = ws.labelled().set_index("article_id")
    if article_id in prior.index:  # only this pass's own label, so the re-label stays blind
        label = prior.at[article_id, "stance"] or "not relevant"
        st.info(f"Current label: {label} — a click replaces it")


def _show_options(ws: Workspace, article_id: str) -> None:
    """The two disagreeing labels, unattributed. Pick one of them, or another label."""
    option_a, option_b = ws.options(article_id)
    st.markdown(f"**Option A:** {CLASS_TEXT[option_a]}")
    st.markdown(f"**Option B:** {CLASS_TEXT[option_b]}")
    st.caption("One is yours, one is the reference model's. Choose the label the guide gives.")


def _controls(ws: Workspace, article_id: str) -> None:
    st.checkbox("Unsure (u)", key=f"unsure_{article_id}")
    st.text_input("Note (your own words; never quote the article)", key=f"note_{article_id}")
    cols = st.columns(len(BUTTONS) + 1)
    for col, (choice, label, key) in zip(cols, BUTTONS, strict=False):
        col.button(
            f"{label} ({key})",
            key=f"btn_{choice}_{article_id}",
            on_click=_save,
            args=(ws, article_id, choice),
            use_container_width=True,
        )
    cols[-1].button(
        "Back (b)", key="btn_back", on_click=_back, args=(ws, article_id), use_container_width=True
    )


def main() -> None:
    pass_ = _pass_from_argv()
    st.set_page_config(page_title=f"Gold labeller ({pass_})", layout="centered")
    if not access_allowed(os.environ, st.query_params.get("code")):
        st.error("Access code missing or wrong: open the link printed by `gold label --lan`.")
        st.stop()
    try:
        ws = _workspace(pass_)
        queue = ws.queue()
    except WorkspaceError as exc:
        st.error(str(exc))
        st.stop()
    total = len(ws.sequence())
    st.progress((total - len(queue)) / total, text=f"{pass_} pass: {total - len(queue)} / {total}")
    if flash := st.session_state.pop("flash", None):
        st.warning(flash)
    article_id = st.session_state.get("back") or (queue[0] if queue else None)
    if article_id is None:
        st.success("All done for this pass.")
        st.button("Back (b)", key="btn_back", on_click=_back, args=(ws, None))
        st.stop()
    _show_article(ws, article_id)
    _controls(ws, article_id)
    st.html(KEYS_JS, unsafe_allow_javascript=True)


main()
