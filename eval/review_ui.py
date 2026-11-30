"""Streamlit human label-review interface for GroundCheck datasets.

Launch with: make review
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st

from eval.review_labels import (
    DEFAULT_CSV_PATH,
    export_csv,
    import_csv_text,
    load_dataset_rows,
    review_summary,
    save_dataset_rows,
)
from groundcheck.rubric import LABELING_RUBRIC

SOURCES_DIR = Path(__file__).resolve().parent / "data" / "sources"
MANIFEST_PATH = SOURCES_DIR / "manifest.json"


@st.cache_data
def _load_sources() -> tuple[dict[str, dict], dict[str, str]]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    meta_by_id = {m["source_id"]: m for m in manifest}
    texts = {
        m["source_id"]: (SOURCES_DIR / m["file"]).read_text(encoding="utf-8")
        for m in manifest
    }
    return meta_by_id, texts


def _update_claim(
    claim_id: str,
    *,
    new_label: str | None = None,
    note: str = "",
    discarded: bool = False,
    discard_reason: str = "",
) -> None:
    rows = load_dataset_rows("all")
    for row in rows:
        if row["claim_id"] == claim_id:
            if new_label is not None:
                row["label"] = new_label
            row["human_reviewed"] = True
            row["discarded"] = discarded
            row["discard_reason"] = discard_reason.strip() if discarded else ""
            row["review_note"] = note
            break
    save_dataset_rows(rows)


def main() -> None:
    st.set_page_config(page_title="GroundCheck Label Review", layout="wide")
    st.title("GroundCheck — Human Label Review")

    all_rows = load_dataset_rows("all")
    if not all_rows:
        st.warning("No dataset claims found yet. Run `python -m eval.build_dataset` first.")
        return

    source_meta, source_texts = _load_sources()
    summary = review_summary()

    with st.sidebar:
        st.subheader("Progress (Dev vs Test)")
        for sp in ("dev", "test"):
            s = summary[sp]
            pct = (s["reviewed"] / s["total"]) if s["total"] else 0.0
            st.write(
                f"**{sp.upper()}**: {s['reviewed']} / {s['total']} reviewed "
                f"(flipped: {s['flipped']}, discarded: {s['discarded']})"
            )
            st.progress(pct)

        st.divider()
        split_filter = st.selectbox("Split", ["all", "dev", "test"], index=0)
        queue_filter = st.selectbox(
            "Queue",
            ["Unreviewed only", "All claims", "Flipped from machine", "Discarded only"],
            index=0,
        )
        ptypes = sorted({r["perturbation_type"] for r in all_rows})
        ptype_filter = st.selectbox("Perturbation type", ["All"] + ptypes, index=0)

        st.divider()
        st.subheader("Labeling Rubric")
        st.code(LABELING_RUBRIC, language="text")

        st.divider()
        st.subheader("CSV Export / Import")
        if st.button("Save review_export.csv to disk"):
            n = export_csv(DEFAULT_CSV_PATH, split="all")
            st.success(f"Wrote {n} rows to {DEFAULT_CSV_PATH}")
        if not DEFAULT_CSV_PATH.exists():
            export_csv(DEFAULT_CSV_PATH, split="all")
        csv_text = DEFAULT_CSV_PATH.read_text(encoding="utf-8") if DEFAULT_CSV_PATH.exists() else ""
        st.download_button(
            "Download CSV",
            data=csv_text,
            file_name="groundcheck_review.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader("Import reviewed CSV", type=["csv"])
        if uploaded is not None:
            res = import_csv_text(uploaded.getvalue().decode("utf-8"))
            st.success(f"Imported: {res}")
            st.rerun()

    filtered = all_rows
    if split_filter != "all":
        filtered = [r for r in filtered if r["split"] == split_filter]
    if queue_filter == "Unreviewed only":
        filtered = [r for r in filtered if not r.get("human_reviewed")]
    elif queue_filter == "Flipped from machine":
        filtered = [
            r
            for r in filtered
            if not r.get("discarded") and r.get("label") != r.get("machine_label")
        ]
    elif queue_filter == "Discarded only":
        filtered = [r for r in filtered if r.get("discarded")]
    if ptype_filter != "All":
        filtered = [r for r in filtered if r["perturbation_type"] == ptype_filter]

    if not filtered:
        st.success("No claims match the current filter (all caught up!).")
        return

    if "review_idx" not in st.session_state:
        st.session_state.review_idx = 0
    idx = min(st.session_state.review_idx, len(filtered) - 1)

    nav1, nav2, nav3 = st.columns([1, 4, 1])
    with nav1:
        if st.button("Previous", disabled=idx == 0):
            st.session_state.review_idx = max(0, idx - 1)
            st.rerun()
    with nav2:
        if len(filtered) > 1:
            idx = st.slider("Claim in queue", 0, len(filtered) - 1, idx)
        else:
            st.caption("Showing 1 / 1 matching claim")
            idx = 0
        st.session_state.review_idx = idx
    with nav3:
        if st.button("Next", disabled=idx >= len(filtered) - 1):
            st.session_state.review_idx = min(len(filtered) - 1, idx + 1)
            st.rerun()

    item = filtered[idx]
    sid = item["source_id"]
    meta = source_meta.get(sid, {})

    left_col, right_col = st.columns([1.15, 1.0])

    with left_col:
        st.subheader(f"Source Passage: `{sid}` ({item['split']})")
        st.caption(
            f"Origin: {meta.get('origin', 'N/A')} | License: {meta.get('license', 'N/A')} | "
            f"Words: {meta.get('word_count', '?')}"
        )
        st.text_area(
            "Full source passage",
            value=source_texts.get(sid, ""),
            height=460,
            disabled=True,
            label_visibility="collapsed",
        )

    with right_col:
        if item.get("discarded"):
            status_badge = "DISCARDED"
        elif item.get("human_reviewed"):
            status_badge = "REVIEWED"
        else:
            status_badge = "UNREVIEWED"

        st.subheader(f"Claim `{item['claim_id']}` — {status_badge}")
        st.info(item["claim"])

        m1, m2, m3 = st.columns(3)
        m1.metric("Machine Label", item["machine_label"])
        m2.metric("Current Label", item["label"])
        m3.metric("Perturbation", item["perturbation_type"])

        if item.get("evidence_hint"):
            st.caption(f"**Generator evidence hint:** {item['evidence_hint']}")

        note = st.text_input(
            "Optional review note",
            value=item.get("review_note", ""),
            key=f"note_{item['claim_id']}",
        )
        discard_reason = st.text_input(
            "Discard reason (used if clicking Discard)",
            value=item.get("discard_reason", "") or "ambiguous wording / unclear ground truth",
            key=f"discard_reason_{item['claim_id']}",
        )

        st.markdown("#### Decision")
        b0, b1, b2, b3, b4 = st.columns(5)
        if b0.button(f"Accept ({item['machine_label']})", type="primary", use_container_width=True):
            _update_claim(item["claim_id"], new_label=item["machine_label"], note=note, discarded=False)
            st.rerun()
        if b1.button("SUPPORTED", use_container_width=True):
            _update_claim(item["claim_id"], new_label="SUPPORTED", note=note, discarded=False)
            st.rerun()
        if b2.button("UNSUPPORTED", use_container_width=True):
            _update_claim(item["claim_id"], new_label="UNSUPPORTED", note=note, discarded=False)
            st.rerun()
        if b3.button("CONTRADICTED", use_container_width=True):
            _update_claim(item["claim_id"], new_label="CONTRADICTED", note=note, discarded=False)
            st.rerun()
        if b4.button("Discard (ambiguous)", use_container_width=True):
            _update_claim(
                item["claim_id"],
                note=note,
                discarded=True,
                discard_reason=discard_reason,
            )
            st.rerun()

        with st.expander("Show Labeling Rubric"):
            st.code(LABELING_RUBRIC, language="text")


if __name__ == "__main__":
    main()
