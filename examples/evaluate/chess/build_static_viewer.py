"""Build a static HTML viewer for chess rollouts.

Walks ``eval_runs/chess/`` (or ``--root``), reads each run's ``summary.json``
plus per-episode ``metrics.json``, and writes one HTML file per index, run,
and episode under ``<root>/_viewer/``. Images stay where they are; HTML
files use relative links so a single ``python -m http.server`` rooted at
``<root>`` can serve everything cross-referenced.

Usage:
    python -m examples.evaluate.chess.build_static_viewer
    python -m examples.evaluate.chess.build_static_viewer --root=...

Or use the wrapper that also launches the http server:
    bash examples/evaluate/chess/run_static_viewer.sh
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "eval_runs" / "chess"
VIEWER_SUBDIR = "_viewer"


# ---------- shared CSS / JS --------------------------------------------------
CSS = """
:root {
  --bg: #ffffff;
  --fg: #262730;
  --fg-muted: #6c757d;
  --border: #e6e6e6;
  --row-hover: #f5f7fa;
  --accent: #ff4b4b;       /* streamlit red */
  --accent-faint: #fff5f5;
  --link: #0068c9;         /* streamlit blue */
  --ok-bg: #d4edda;
  --ok-fg: #155724;
  --bad-bg: #f8d7da;
  --bad-fg: #721c24;
  --code-bg: #f6f8fa;
  --metric-bg: #f7f7f9;
  --metric-border: #ececec;
  --shadow: 0 1px 3px rgba(0,0,0,0.04);
}
* { box-sizing: border-box; }
body {
  font-family: "Source Sans Pro", -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
  margin: 0; padding: 1.2em 2em 4em;
  max-width: 1180px; margin-left: auto; margin-right: auto;
  color: var(--fg); background: var(--bg); line-height: 1.5;
}
h1 { font-size: 2.0em; font-weight: 700; margin: 0.4em 0 0.2em; letter-spacing: -0.01em; }
h2 { font-size: 1.3em; font-weight: 600; margin: 1em 0 0.4em; }
h3 { font-size: 1.05em; font-weight: 600; margin: 0.8em 0 0.3em; }
a { color: var(--link); text-decoration: none; }
a:hover { text-decoration: underline; }
.muted { color: var(--fg-muted); }
.breadcrumb { font-size: 0.92em; color: var(--fg-muted); margin: 0 0 0.8em; }
.breadcrumb a { color: var(--fg-muted); }

/* Metric cards (mimics st.metric) */
.metrics { display: grid; grid-template-columns: repeat(6, 1fr); gap: 0.7em; margin: 1em 0 1.4em; }
.metric { padding: 0.7em 0.9em; border: 1px solid var(--metric-border); border-radius: 8px;
          background: var(--metric-bg); }
.metric .label { font-size: 0.78em; color: var(--fg-muted); text-transform: none;
                 letter-spacing: 0; font-weight: 500; margin-bottom: 0.2em; }
.metric .value { font-size: 1.65em; font-weight: 600; line-height: 1.1; color: var(--fg); }
.metric .delta { font-size: 0.78em; color: var(--fg-muted); margin-top: 0.15em; }
@media (max-width: 880px) {
  .metrics { grid-template-columns: repeat(2, 1fr); }
}

/* Filters */
.filters {
  margin: 1em 0; padding: 0.85em 1.1em;
  background: var(--metric-bg); border: 1px solid var(--metric-border); border-radius: 8px;
  display: flex; flex-wrap: wrap; gap: 0.9em 1.4em; align-items: center; font-size: 0.95em;
}
.filters label { display: inline-flex; align-items: center; gap: 0.45em; }
.filters input[type="number"] { width: 5.5em; padding: 3px 6px; border: 1px solid var(--border);
                                 border-radius: 4px; font: inherit; }
.filters select { padding: 3px 6px; border: 1px solid var(--border); border-radius: 4px;
                  font: inherit; background: white; }
.filters #count { margin-left: auto; color: var(--fg-muted); font-variant-numeric: tabular-nums; }

/* Table */
table { border-collapse: collapse; width: 100%; font-size: 0.95em;
        box-shadow: var(--shadow); border-radius: 6px; overflow: hidden;
        border: 1px solid var(--border); }
th, td { padding: 8px 12px; border-bottom: 1px solid var(--border); text-align: left;
         font-variant-numeric: tabular-nums; }
th { background: var(--metric-bg); cursor: pointer; user-select: none;
     font-weight: 600; font-size: 0.86em; color: var(--fg-muted);
     text-transform: uppercase; letter-spacing: 0.04em; }
th:hover { background: #efeff2; }
th.desc::after { content: " ▼"; color: var(--accent); }
th.asc::after  { content: " ▲"; color: var(--accent); }
tr:last-child td { border-bottom: 0; }
tbody tr:hover td { background: var(--row-hover); }
td.success { color: var(--ok-fg); font-weight: 600; }
td.fail    { color: var(--bad-fg); font-weight: 600; }

/* Episode page */
.ep-summary { font-size: 1.0em; color: var(--fg-muted); margin: 0.2em 0 1.2em; }
.ep-summary strong { color: var(--fg); }
.move-block {
  display: flex; gap: 1.5em; margin: 1.6em 0; padding: 1.2em;
  border: 1px solid var(--border); border-radius: 8px; background: white;
  box-shadow: var(--shadow);
}
.move-block .left  { flex: 1 1 50%; min-width: 0; }
.move-block .right { flex: 1 1 50%; min-width: 0; }
.move-block img { max-width: 100%; height: auto; border: 1px solid var(--border);
                  border-radius: 4px; display: block; }
.move-block .img-row { display: flex; gap: 0.6em; }
.move-block .img-cell { flex: 1; min-width: 0; }
.move-block .img-cell .cap { font-size: 0.8em; color: var(--fg-muted);
                              text-align: center; margin-top: 4px; }
.flag {
  display: inline-block; padding: 2px 9px; border-radius: 4px; font-size: 0.78em;
  margin-right: 5px; font-weight: 600; letter-spacing: 0.01em;
}
.flag.ok  { background: var(--ok-bg);  color: var(--ok-fg); }
.flag.bad { background: var(--bad-bg); color: var(--bad-fg); }
.move-meta { font-size: 0.9em; color: var(--fg-muted); margin: 0.4em 0 0.6em; }
.action-line { font-size: 1em; margin: 0.6em 0 0.3em; }
.action-line code { background: var(--code-bg); padding: 2px 7px; border-radius: 3px;
                    font-size: 0.95em; }

pre { background: var(--code-bg); padding: 10px 12px; overflow-x: auto;
      font-size: 0.85em; white-space: pre-wrap; line-height: 1.45;
      border-radius: 4px; max-height: 350px; overflow-y: auto;
      font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, monospace; }
details { margin-top: 0.5em; }
details > summary { cursor: pointer; font-size: 0.88em; color: var(--fg-muted);
                    padding: 5px 0; user-select: none; }
details > summary:hover { color: var(--fg); }
details[open] > summary { font-weight: 600; }

.initial-block { padding: 1em; border: 1px solid var(--border); border-radius: 8px;
                  background: white; box-shadow: var(--shadow); margin: 1em 0; }
.initial-block img { max-width: 420px; }
"""

RUN_PAGE_JS = r"""
const tbl = document.getElementById('episodes');
const tbody = tbl.tBodies[0];
const rows = Array.from(tbody.rows);
const filters = document.querySelectorAll('.filters input, .filters select');
filters.forEach(el => el.addEventListener('input', applyFilters));

function applyFilters() {
  const onlyFail = document.getElementById('only-fail').checked;
  const onlySucc = document.getElementById('only-succ').checked;
  const colorSel = document.getElementById('color').value;
  const minR = parseInt(document.getElementById('min-r').value) || 0;
  const maxR = parseInt(document.getElementById('max-r').value) || 999999;
  rows.forEach(r => {
    const success = r.dataset.success === 'true';
    const color = r.dataset.color;
    const rating = parseInt(r.dataset.rating) || 0;
    let show = true;
    if (onlyFail && success) show = false;
    if (onlySucc && !success) show = false;
    if (colorSel !== 'any' && color !== colorSel) show = false;
    if (rating < minR || rating > maxR) show = false;
    r.style.display = show ? '' : 'none';
  });
  const visible = rows.filter(r => r.style.display !== 'none').length;
  document.getElementById('count').textContent = `${visible} of ${rows.length} episodes`;
}

function getCellValue(row, idx, ds) {
  if (ds && row.dataset[ds] !== undefined) {
    const v = row.dataset[ds];
    const f = parseFloat(v);
    return isNaN(f) ? v : f;
  }
  return row.cells[idx].innerText;
}

document.querySelectorAll('th[data-k]').forEach(th => {
  th.addEventListener('click', () => {
    const idx = Array.from(th.parentNode.children).indexOf(th);
    const ds = th.dataset.ds;
    const desc = !th.classList.contains('desc');
    document.querySelectorAll('th').forEach(t => t.classList.remove('desc', 'asc'));
    th.classList.add(desc ? 'desc' : 'asc');
    rows.sort((a, b) => {
      const va = getCellValue(a, idx, ds), vb = getCellValue(b, idx, ds);
      if (va < vb) return desc ? 1 : -1;
      if (va > vb) return desc ? -1 : 1;
      return 0;
    });
    rows.forEach(r => tbody.appendChild(r));
  });
});

applyFilters();
"""


# ---------- io helpers -------------------------------------------------------
def _read_json(p: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def _list_runs(root: Path) -> List[Tuple[str, Path, Dict[str, Any]]]:
    """Yield (run_name, tag_dir, summary) for each run with a summary.json."""
    out: List[Tuple[str, Path, Dict[str, Any]]] = []
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir() or d.name == VIEWER_SUBDIR:
            continue
        for tag_dir in d.iterdir():
            if not tag_dir.is_dir():
                continue
            sj = tag_dir / "summary.json"
            if not sj.exists():
                continue
            summary = _read_json(sj)
            if summary is None:
                continue
            out.append((d.name, tag_dir, summary))
            break  # one tag dir per run is enough
    return out


def _per_turn_summary(per_turn: List[Dict[str, Any]]) -> Dict[str, float]:
    fmt = legal = match = n = 0
    for t in per_turn:
        info = t.get("info") or {}
        m = (info.get("metrics") or {}).get("turn_metrics") or {}
        if not m:
            continue
        n += 1
        fmt += int(m.get("action_is_valid", False))
        legal += int(m.get("move_is_legal", False))
        match += int(m.get("move_matches_solution", False))
    if n == 0:
        return {"n": 0, "format_rate": 0.0, "legal_rate": 0.0, "match_rate": 0.0}
    return {"n": n, "format_rate": fmt / n, "legal_rate": legal / n, "match_rate": match / n}


def _ep_meta(ep: Dict[str, Any]) -> Dict[str, Any]:
    info0 = (ep.get("per_turn") or [{}])[0].get("info", {})
    return {
        "puzzle_id": info0.get("puzzle_id", "?"),
        "rating": int(info0.get("puzzle_rating", 0) or 0),
        "color": info0.get("agent_color", "?"),
    }


# Threshold that catches a terminal mate (mate_bonus default = 2.0; per-step
# format/legal contribute another ~0.15). 1.5 cleanly separates "delivered
# mate" from "matched some solution moves but never finished." The old env
# had a too-lenient _puzzle_completed (matched ANY move => success); old
# dumps therefore have inflated success counts. This UI-side recomputation
# fixes that without rerunning. New env (post-fix) writes correct flags
# directly, so the heuristic agrees with summary.json on fresh runs.
_SUCCESS_REWARD_THRESHOLD = 1.5


def _recompute_success(ep: Dict[str, Any]) -> bool:
    """Re-derive whether the episode actually succeeded, from rewards.

    Conservative: marks success only when the last per-turn reward crossed
    the mate-bonus threshold. This means tactical-only solutions without a
    final mate (rare but possible in non-mate Lichess puzzles) get
    UNDERCOUNTED for old dumps. For the bundled smoke set and most
    rating-600..1500 Lichess puzzles this is fine — almost all "solved"
    cases involve mate.
    """
    rewards = [t.get("reward") for t in ep.get("per_turn") or [] if t.get("reward") is not None]
    if not rewards:
        return False
    return rewards[-1] >= _SUCCESS_REWARD_THRESHOLD


# ---------- page builders ---------------------------------------------------
def _metric(label: str, value: str, delta: str = "") -> str:
    delta_html = f'<div class="delta">{_esc(delta)}</div>' if delta else ""
    return (
        f'<div class="metric"><div class="label">{_esc(label)}</div>'
        f'<div class="value">{_esc(value)}</div>{delta_html}</div>'
    )


def _run_aggregate_rates(summary: Dict[str, Any]) -> Tuple[float, float]:
    """Mean per-episode format-correct and legal-move rates for a run."""
    eps = summary.get("episodes") or []
    if not eps:
        return 0.0, 0.0
    fmt = sum(_per_turn_summary(e.get("per_turn") or [])["format_rate"] for e in eps) / len(eps)
    legal = sum(_per_turn_summary(e.get("per_turn") or [])["legal_rate"] for e in eps) / len(eps)
    return fmt, legal


def _run_recomputed_success_rate(summary: Dict[str, Any]) -> float:
    """Recomputed-success rate using the conservative reward heuristic.

    Replaces summary['success_rate'] which can be inflated for runs done
    against the old (lenient) env where partial-match success was a bug.
    """
    eps = summary.get("episodes") or []
    if not eps:
        return 0.0
    return sum(_recompute_success(e) for e in eps) / len(eps)


def _index_html(root: Path, runs: List[Tuple[str, Path, Dict[str, Any]]]) -> str:
    # Per-run aggregates for the table cells AND the page-level cards.
    per_run = []  # (run, summary, fmt, legal)
    for run, _tag_dir, summary in runs:
        fmt, legal = _run_aggregate_rates(summary)
        per_run.append((run, summary, fmt, legal))

    # Top-of-page metric cards: weighted across all runs by episode count.
    if per_run:
        total_eps = sum(s.get("n_episodes", 0) for _, s, _, _ in per_run)
        if total_eps > 0:
            weighted_succ = sum(
                _run_recomputed_success_rate(s) * s.get("n_episodes", 0)
                for _, s, _, _ in per_run
            ) / total_eps
            weighted_r = sum(
                (s.get("avg_cumulative_reward", 0) or 0) * s.get("n_episodes", 0)
                for _, s, _, _ in per_run
            ) / total_eps
            weighted_fmt = sum(f * s.get("n_episodes", 0) for _, s, f, _ in per_run) / total_eps
            weighted_legal = sum(l * s.get("n_episodes", 0) for _, s, _, l in per_run) / total_eps
        else:
            weighted_succ = weighted_r = weighted_fmt = weighted_legal = 0.0
    else:
        total_eps = 0
        weighted_succ = weighted_r = weighted_fmt = weighted_legal = 0.0
    metrics_html = (
        '<div class="metrics">'
        + _metric("Runs", str(len(runs)))
        + _metric("Total episodes", f"{total_eps}")
        + _metric("Weighted success", f"{weighted_succ:.1%}")
        + _metric("Weighted mean reward", f"{weighted_r:+.2f}")
        + _metric("Weighted format rate", f"{weighted_fmt:.0%}")
        + _metric("Weighted legal-move", f"{weighted_legal:.0%}")
        + "</div>"
    )

    rows = []
    for run, summary, fmt, legal in per_run:
        succ_rate = _run_recomputed_success_rate(summary)
        rows.append(
            f'<tr><td><a href="{_esc(run)}/index.html"><strong>{_esc(run)}</strong></a></td>'
            f'<td>{summary.get("n_episodes", 0)}</td>'
            f'<td>{succ_rate:.1%}</td>'
            f'<td>{summary.get("avg_cumulative_reward", 0):+.2f}</td>'
            f'<td>{summary.get("avg_turns", 0):.1f}</td>'
            f'<td>{fmt:.0%}</td>'
            f'<td>{legal:.0%}</td></tr>'
        )
    body_rows = "\n".join(rows) if rows else (
        '<tr><td colspan="7" class="muted">No runs found.</td></tr>'
    )
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>VAGEN Chess Rollouts</title>
<style>{CSS}</style></head>
<body>
<h1>♟️ Chess rollout runs</h1>
<p class="breadcrumb">From <code>{_esc(root)}</code></p>
{metrics_html}
<h2>Runs</h2>
<table>
<thead><tr>
  <th>Run</th><th>Episodes</th><th>Success</th>
  <th>Mean reward</th><th>Mean turns</th>
  <th>Format rate</th><th>Legal-move rate</th>
</tr></thead>
<tbody>
{body_rows}
</tbody></table>
</body></html>
"""


def _run_html(run: str, summary: Dict[str, Any]) -> str:
    eps: List[Dict[str, Any]] = summary.get("episodes") or []

    # Aggregate format-correct and legal-move rates across episodes.
    if eps:
        format_rate = sum(_per_turn_summary(e.get("per_turn") or [])["format_rate"] for e in eps) / len(eps)
        legal_rate = sum(_per_turn_summary(e.get("per_turn") or [])["legal_rate"] for e in eps) / len(eps)
    else:
        format_rate = 0.0
        legal_rate = 0.0

    succ_rate = _run_recomputed_success_rate(summary)
    metrics_html = (
        '<div class="metrics">'
        + _metric("Episodes", f"{summary.get('n_episodes', 0)}")
        + _metric("Success", f"{succ_rate:.1%}")
        + _metric("Mean reward", f"{summary.get('avg_cumulative_reward', 0):+.2f}")
        + _metric("Mean turns", f"{summary.get('avg_turns', 0):.1f}")
        + _metric("Format rate", f"{format_rate:.0%}")
        + _metric("Legal-move rate", f"{legal_rate:.0%}")
        + "</div>"
        + '<p class="muted" style="margin-top:-0.6em;font-size:0.82em">'
        '"Success" is recomputed UI-side: terminal reward ≥ '
        f'{_SUCCESS_REWARD_THRESHOLD} (catches mate). Old dumps had a too-'
        'lenient flag baked in; this view ignores that flag.</p>'
    )

    rows = []
    for ep in eps:
        meta = _ep_meta(ep)
        success = _recompute_success(ep)
        rid = ep.get("rollout_id", "")
        result = "✓ solved" if success else "✗ failed"
        cls = "success" if success else "fail"
        rows.append(
            f'<tr data-success="{str(success).lower()}" '
            f'data-color="{_esc(meta["color"])}" '
            f'data-rating="{meta["rating"]}" '
            f'data-reward="{ep.get("cumulative_reward", 0):.6f}" '
            f'data-turns="{ep.get("num_turns", 0)}">'
            f'<td class="{cls}">{result}</td>'
            f'<td><a href="ep_{_esc(rid)}.html">{_esc(meta["puzzle_id"])}</a></td>'
            f'<td>{meta["rating"]}</td>'
            f'<td>{_esc(meta["color"])}</td>'
            f'<td>{ep.get("num_turns", 0)}</td>'
            f'<td>{ep.get("cumulative_reward", 0):+.2f}</td>'
            f'<td class="muted">{_esc(ep.get("finish_reason", "?"))}</td>'
            f'</tr>'
        )
    body_rows = "\n".join(rows)

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{_esc(run)}</title><style>{CSS}</style></head>
<body>
<p class="breadcrumb"><a href="../index.html">← All runs</a></p>
<h1>{_esc(run)}</h1>
{metrics_html}
<h2>Episodes</h2>
<div class="filters">
  <label><input type="checkbox" id="only-fail"> Only failed</label>
  <label><input type="checkbox" id="only-succ"> Only succeeded</label>
  <label>Color
    <select id="color"><option value="any">any</option>
      <option value="white">white</option><option value="black">black</option>
    </select>
  </label>
  <label>Min rating <input type="number" id="min-r" value="0" step="50"></label>
  <label>Max rating <input type="number" id="max-r" value="3000" step="50"></label>
  <span id="count"></span>
</div>
<table id="episodes">
<thead><tr>
  <th data-k="result" data-ds="success">Result</th>
  <th data-k="puzzle">Puzzle</th>
  <th data-k="rating" data-ds="rating">Rating</th>
  <th data-k="color">Color</th>
  <th data-k="turns" data-ds="turns">Turns</th>
  <th data-k="reward" data-ds="reward">Reward</th>
  <th data-k="finish">Finish</th>
</tr></thead>
<tbody>
{body_rows}
</tbody></table>
<script>
{RUN_PAGE_JS}
</script>
</body></html>
"""


def _episode_html(
    run: str, tag_dir: Path, ep: Dict[str, Any], metrics: Optional[Dict[str, Any]]
) -> str:
    """Per-episode drilldown. Image src paths are relative to <root>/_viewer/<run>/."""
    meta = _ep_meta(ep)
    rid = ep.get("rollout_id", "")
    success = _recompute_success(ep)  # UI-side, not the (often-wrong) saved flag
    result_html = (
        '<span class="success">✓ solved</span>' if success
        else '<span class="fail">✗ failed</span>'
    )

    # Per-turn drilldown sources from metrics.json (full info dicts).
    per_turn = (metrics or {}).get("infos") or [t.get("info") for t in (ep.get("per_turn") or [])]
    rewards = (metrics or {}).get("rewards") or [
        t.get("reward") for t in (ep.get("per_turn") or []) if t.get("reward") is not None
    ]
    agg = _per_turn_summary(ep.get("per_turn") or [])

    # Path from this HTML (lives in <root>/_viewer/<run>/) to a turn image
    # (which lives at <root>/<tag_dir.parent.name>/<tag_dir.name>/<rid>/images/...).
    rel_prefix = f"../../{tag_dir.parent.name}/{tag_dir.name}/{rid}/images"

    def img_paths(turn_idx: int) -> List[str]:
        d = tag_dir / rid / "images"
        if not d.exists():
            return []
        return [f"{rel_prefix}/{p.name}" for p in sorted(d.glob(f"turn_{turn_idx:02d}_*.png"))]

    # Note: we don't show a standalone "Initial position" block here because
    # Move 1's left panel already renders the same image (the agent's input
    # at Move 1 IS the initial position; turn_01_01.png is shared).

    # Per-move blocks (skip turn 0 = reset info).
    agent_turns = per_turn[1:]
    move_blocks: List[str] = []
    for i, turn in enumerate(agent_turns, start=1):
        tm = (turn.get("metrics") or {}).get("turn_metrics") or {}
        flags = []
        for label, key in [("format", "action_is_valid"), ("legal", "move_is_legal"),
                           ("solution-match", "move_matches_solution")]:
            ok = bool(tm.get(key))
            cls = "ok" if ok else "bad"
            flags.append(f'<span class="flag {cls}">{("✓ " if ok else "✗ ")}{label}</span>')
        flags_html = "".join(flags)

        r_idx = i - 1
        r_str = f"{rewards[r_idx]:+.2f}" if r_idx < len(rewards) and rewards[r_idx] is not None else "?"

        paths = img_paths(i)
        if not paths:
            img_html = '<p class="muted">(no board image)</p>'
        elif len(paths) == 1:
            cap = "Initial position" if i == 1 else "Position at this move"
            img_html = (
                f'<div class="img-cell"><img src="{_esc(paths[0])}" alt="">'
                f'<div class="cap">{cap}</div></div>'
            )
        else:
            captions = ["After your previous move", "After opponent's reply (your turn now)"]
            cells = "".join(
                f'<div class="img-cell"><img src="{_esc(p)}" alt="">'
                f'<div class="cap">{captions[j] if j < len(captions) else "image " + str(j + 1)}</div></div>'
                for j, p in enumerate(paths)
            )
            img_html = f'<div class="img-row">{cells}</div>'

        action = turn.get("action_content") or "<empty>"
        raw = turn.get("llm_raw_response", "")
        think = turn.get("think_content", "")
        think_block = (
            f'<details><summary>Parsed &lt;think&gt;</summary><pre>{_esc(think)}</pre></details>'
            if think else ""
        )

        move_blocks.append(
            f'<div class="move-block">'
            f'<div class="left">{img_html}</div>'
            f'<div class="right">'
            f'<h3>Move {i}</h3>'
            f'<p>{flags_html} <span class="muted">reward {r_str}</span></p>'
            f'<p><b>Parsed action:</b> <code>{_esc(action)}</code></p>'
            f'<details><summary>Raw LLM response</summary><pre>{_esc(raw)}</pre></details>'
            f'{think_block}'
            f'</div></div>'
        )
    moves_html = "\n".join(move_blocks) if move_blocks else (
        '<p class="muted">No agent turns recorded.</p>'
    )

    # Final-position block. Saved to disk as turn_<N+1>_NN.png — the obs the
    # env returned after the agent's last move. The agent never saw this
    # image (the loop breaks on done=True before any further API call), but
    # it's the position that resulted from the trajectory: delivered mate,
    # stalemate, or simply the board after max_plies were exhausted.
    final_idx = len(agent_turns) + 1
    final_paths = img_paths(final_idx)
    if final_paths:
        finish = ep.get("finish_reason", "?")
        sub = {
            "done": "Episode ended (mate, stalemate, or game-over rule).",
            "max_turns": f"Episode hit the max-turns cap ({len(agent_turns)} agent moves).",
        }.get(finish, f"Finish reason: {finish}.")
        final_imgs_html = "".join(
            f'<div class="img-cell"><img src="{_esc(p)}" alt="">'
            f'<div class="cap">{"Final position" if j == 0 else f"image #{j + 1}"}</div></div>'
            for j, p in enumerate(final_paths)
        )
        final_html = (
            '<h2>Final position</h2>'
            f'<p class="muted">{_esc(sub)}</p>'
            f'<div class="initial-block"><div class="img-row">{final_imgs_html}</div></div>'
        )
    else:
        final_html = ""

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{_esc(meta['puzzle_id'])} — {_esc(run)}</title>
<style>{CSS}</style></head>
<body>
<p><a href="index.html">← Episodes</a> · <a href="../index.html">All runs</a></p>
<h1>{_esc(meta['puzzle_id'])} <span class="muted">(rating {meta['rating']}, {_esc(meta['color'])})</span></h1>
<p>{result_html} · reward {ep.get('cumulative_reward', 0):+.2f} ·
{ep.get('num_turns', 0)} turns · <span class="muted">{_esc(ep.get('finish_reason', '?'))}</span></p>
<p class="muted">format-rate {agg['format_rate']:.0%} · legal-rate {agg['legal_rate']:.0%}
· solution-match {agg['match_rate']:.0%} over {agg['n']} agent turns</p>
{moves_html}
{final_html}
</body></html>
"""


# ---------- top-level build -------------------------------------------------
def build(root: Path) -> Path:
    viewer_dir = root / VIEWER_SUBDIR
    if viewer_dir.exists():
        # Wipe stale files but only inside the viewer subdir; rollout dirs are safe.
        shutil.rmtree(viewer_dir)
    viewer_dir.mkdir(parents=True, exist_ok=True)

    runs = _list_runs(root)

    # Index page.
    (viewer_dir / "index.html").write_text(_index_html(root, runs), encoding="utf-8")

    # Per-run pages and per-episode pages.
    for run, tag_dir, summary in runs:
        run_dir = viewer_dir / run
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "index.html").write_text(_run_html(run, summary), encoding="utf-8")
        for ep in summary.get("episodes") or []:
            rid = ep.get("rollout_id", "")
            metrics_path = tag_dir / rid / "metrics.json"
            metrics = _read_json(metrics_path) if metrics_path.exists() else None
            (run_dir / f"ep_{rid}.html").write_text(
                _episode_html(run, tag_dir, ep, metrics), encoding="utf-8"
            )

    return viewer_dir / "index.html"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(DEFAULT_ROOT),
                        help=f"Rollout root (default: {DEFAULT_ROOT})")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if not root.exists():
        print(f"Root does not exist: {root}", file=sys.stderr)
        sys.exit(1)
    out = build(root)
    print(f"Wrote viewer to {out}")
    print(f"Serve with: cd {root} && python -m http.server 8501")
    print(f"Then open: http://<host>:8501/{VIEWER_SUBDIR}/index.html")


if __name__ == "__main__":
    main()
