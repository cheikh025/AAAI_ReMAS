#!/usr/bin/env python3
"""Visualize an evolutionary search run as an interactive tree."""

import json
import sys
import webbrowser
from pathlib import Path

try:
    import plotly.graph_objects as go
except ImportError:
    print("plotly is required: pip install plotly")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_run(run_dir: Path) -> dict:
    members_dir = run_dir / "members"
    if not members_dir.exists():
        print(f"No members/ directory in {run_dir}")
        sys.exit(1)

    members = {}
    for member_dir in sorted(members_dir.iterdir()):
        if not member_dir.is_dir():
            continue

        member_json = member_dir / "member.json"
        if not member_json.exists():
            continue
        data = json.loads(member_json.read_text(encoding="utf-8"))

        topology_dsl = ""
        topology_json = member_dir / "topology.json"
        if topology_json.exists():
            topo = json.loads(topology_json.read_text(encoding="utf-8"))
            topology_dsl = topo.get("topology", "")

        scenario_details = {}
        for scenario_id, score_data in data.get("scenarios", {}).items():
            scenario_dir = member_dir / scenario_id
            node_roles = ""
            selection_json = scenario_dir / "selection.json"
            if selection_json.exists():
                sel = json.loads(selection_json.read_text(encoding="utf-8"))
                best = sel.get("selected_candidate", "c0")
                meta_json = scenario_dir / "candidates" / best / "meta.json"
                if meta_json.exists():
                    meta = json.loads(meta_json.read_text(encoding="utf-8"))
                    node_roles = meta.get("node_roles", "")
            scenario_details[scenario_id] = {
                "accuracy": score_data.get("accuracy", 0.0),
                "node_roles": node_roles,
            }

        members[member_dir.name] = {
            "id": member_dir.name,
            "generation": data.get("generation", 0),
            "parent_id": data.get("parent_id"),
            "created_by": data.get("created_by", ""),
            "fitness": data.get("fitness") or 0.0,
            "topology": topology_dsl,
            "scenarios": scenario_details,
        }

    return members


# ---------------------------------------------------------------------------
# Layout — top-down: depth on Y (children always 1 row below parent),
# tidy horizontal spread on X.
# ---------------------------------------------------------------------------

Y_GAP = 2.5
X_GAP = 2.2

def compute_positions(members: dict) -> dict:
    """Tidy-tree layout: each child sits under its parent's subtree slice,
    so edges from parent to children never cross other subtrees.

    Y uses tree depth (distance from root), not the member's generation
    field. That keeps the tree compact: a child created in gen 4 from a
    gen 2 parent still sits exactly one row below its parent, instead of
    being yanked down through two empty rows. Generation is still shown
    in the side-panel meta if you need it."""
    # Build parent -> children map; anything without a known parent is a root.
    children: dict[str, list[str]] = {}
    roots: list[str] = []
    for mid, m in members.items():
        pid = m["parent_id"]
        if pid and pid in members:
            children.setdefault(pid, []).append(mid)
        else:
            roots.append(mid)

    # Stable ordering within each sibling group: highest fitness leftmost,
    # tie-break on id so two runs of the script produce the same picture.
    for pid in children:
        children[pid].sort(key=lambda c: (-members[c]["fitness"], c))
    roots.sort(key=lambda r: (-members[r]["fitness"], r))

    # Depth-from-root via stack DFS. One parent per node => no cycles.
    depth: dict[str, int] = {}
    stack = [(r, 0) for r in roots]
    while stack:
        nid, d = stack.pop()
        depth[nid] = d
        for c in children.get(nid, []):
            stack.append((c, d + 1))

    # Post-order: width(leaf) = 1, width(internal) = sum of children widths.
    width: dict[str, float] = {}

    def calc_width(nid: str) -> float:
        kids = children.get(nid, [])
        if not kids:
            width[nid] = 1.0
        else:
            width[nid] = max(1.0, sum(calc_width(k) for k in kids))
        return width[nid]

    for r in roots:
        calc_width(r)

    # Pre-order: allocate each subtree a contiguous [x_start, x_start+width] slice.
    # A node sits at the midpoint of its direct children's centers (not the slice
    # midpoint — this is the Reingold-Tilford trick that keeps parents visually
    # above the bulk of their descendants when subtrees are unbalanced).
    logical_x: dict[str, float] = {}

    def place(nid: str, x_start: float) -> None:
        kids = children.get(nid, [])
        if not kids:
            logical_x[nid] = x_start + width[nid] / 2.0
            return
        cursor = x_start
        for k in kids:
            place(k, cursor)
            cursor += width[k]
        logical_x[nid] = (logical_x[kids[0]] + logical_x[kids[-1]]) / 2.0

    cursor = 0.0
    for r in roots:
        place(r, cursor)
        cursor += width[r]

    # Center the whole forest around x=0.
    if logical_x:
        lo, hi = min(logical_x.values()), max(logical_x.values())
        shift = (lo + hi) / 2.0
    else:
        shift = 0.0

    positions = {}
    for mid in members:
        x = (logical_x.get(mid, 0.0) - shift) * X_GAP
        y = -depth.get(mid, 0) * Y_GAP  # negative so depth 0 (roots) sits at the top
        positions[mid] = (x, y)

    return positions


# ---------------------------------------------------------------------------
# Plotly figure (lean — heavy lifting happens in the HTML side panel)
# ---------------------------------------------------------------------------

def build_figure(members: dict) -> go.Figure:
    positions = compute_positions(members)

    # Edges
    edge_x, edge_y = [], []
    for m in members.values():
        if m["parent_id"] and m["parent_id"] in positions:
            px, py = positions[m["parent_id"]]
            cx, cy = positions[m["id"]]
            edge_x += [px, cx, None]
            edge_y += [py, cy, None]

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        mode="lines",
        line=dict(width=1.5, color="#3a3a55"),
        hoverinfo="skip",
        showlegend=False,
    )

    # Nodes — color by fitness
    fitnesses = [m["fitness"] for m in members.values()]
    fmin = min(fitnesses) if fitnesses else 0.0
    fmax = max(fitnesses) if fitnesses else 1.0

    node_x, node_y, labels, customdata, hover_text, colors = [], [], [], [], [], []
    for mid, m in members.items():
        x, y = positions[mid]
        node_x.append(x)
        node_y.append(y)
        labels.append(f"{m['fitness']:.3f}")
        customdata.append(mid)
        hover_text.append(
            f"<b>{mid[:12]}</b><br>"
            f"fitness {m['fitness']:.4f}<br>"
            f"gen {m['generation']} · {m['created_by'] or '—'}"
        )
        colors.append(m["fitness"])

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        marker=dict(
            size=30,
            color=colors,
            colorscale=[[0.0, "#3a3a5e"], [0.5, "#4a7eff"], [1.0, "#2ecc71"]],
            cmin=fmin, cmax=fmax,
            line=dict(width=2, color="#0e0e1a"),
            showscale=False,
        ),
        text=labels,
        textposition="middle center",
        textfont=dict(size=9, color="white", family="SF Mono, Monaco, Consolas, monospace"),
        customdata=customdata,
        hovertext=hover_text,
        hoverinfo="text",
        hoverlabel=dict(
            bgcolor="#1f1f33",
            bordercolor="#4a4a6e",
            font=dict(size=12, color="white", family="SF Mono, monospace"),
        ),
        showlegend=False,
    )

    # Max depth from the positions we just computed — used only to place
    # the faint horizontal gridlines.
    max_depth = int(round(-min((y for _, y in positions.values()), default=0) / Y_GAP))

    fig = go.Figure(
        data=[edge_trace, node_trace],
        layout=go.Layout(
            showlegend=False,
            hovermode="closest",
            dragmode="pan",
            xaxis=dict(
                showgrid=False, zeroline=False, showticklabels=False,
                fixedrange=False,
            ),
            yaxis=dict(
                showgrid=True, gridcolor="#1f1f33", gridwidth=1,
                zeroline=False,
                tickmode="array",
                tickvals=[-i * Y_GAP for i in range(max_depth + 1)],
                showticklabels=False,
                fixedrange=False,
            ),
            plot_bgcolor="#0e0e1a",
            paper_bgcolor="#0e0e1a",
            font=dict(color="white"),
            margin=dict(l=20, r=20, t=20, b=20),
            autosize=True,
        ),
    )

    return fig


# ---------------------------------------------------------------------------
# Full-page HTML wrapper with side panel
# ---------------------------------------------------------------------------

PAGE_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Search Tree — __RUN_NAME__</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100%; overflow: hidden;
    background: #0e0e1a; color: #e8e8f0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }

  #container { display: flex; height: 100vh; width: 100vw; }

  #tree-wrap { flex: 1; min-width: 0; position: relative; }
  #tree { width: 100%; height: 100%; }

  #header {
    position: absolute; top: 18px; left: 28px; z-index: 10; pointer-events: none;
  }
  #header h1 {
    margin: 0; font-size: 20px; font-weight: 600;
    color: #e8e8f0; letter-spacing: 0.3px;
  }
  #header .sub { margin-top: 4px; font-size: 12px; color: #6a6a8a; }

  #hint {
    position: absolute; bottom: 18px; left: 28px; z-index: 10;
    font-size: 11px; color: #5a5a7a; pointer-events: none;
  }
  #hint kbd {
    background: #1f1f33; padding: 1px 6px; border-radius: 3px;
    border: 1px solid #2a2a44; font-family: inherit;
  }

  #panel {
    width: 460px; flex-shrink: 0;
    background: #14142a;
    border-left: 1px solid #2a2a44;
    overflow-y: auto; padding: 24px;
  }
  #panel.pinned { box-shadow: inset 3px 0 0 #2ecc71; }
  #panel::-webkit-scrollbar { width: 8px; }
  #panel::-webkit-scrollbar-track { background: #14142a; }
  #panel::-webkit-scrollbar-thumb { background: #2a2a44; border-radius: 4px; }

  .placeholder {
    color: #4a4a6a; text-align: center; margin-top: 60%; font-size: 13px;
  }

  .panel-header {
    border-bottom: 1px solid #2a2a44;
    padding-bottom: 16px; margin-bottom: 20px;
  }
  .panel-id {
    font-family: "SF Mono", Monaco, Consolas, monospace;
    font-size: 12px; color: #7a7a95; word-break: break-all;
  }
  .panel-fitness {
    font-size: 32px; font-weight: 600; color: #2ecc71;
    margin: 4px 0 0 0; font-variant-numeric: tabular-nums;
    letter-spacing: -0.5px;
  }
  .panel-meta {
    display: flex; flex-wrap: wrap; gap: 14px; margin-top: 12px;
    font-size: 12px; color: #b8b8d0;
  }
  .panel-meta .label { color: #5a5a7a; margin-right: 5px; text-transform: uppercase;
    font-size: 10px; letter-spacing: 0.5px; }

  .section { margin-bottom: 22px; }
  .section-title {
    font-size: 10px; font-weight: 600; text-transform: uppercase;
    letter-spacing: 1.2px; color: #5a5a7a; margin: 0 0 10px 0;
  }

  .topology {
    background: #0a0a14; border: 1px solid #2a2a44;
    border-radius: 6px; padding: 12px;
    font-family: "SF Mono", Monaco, Consolas, monospace;
    font-size: 12px; color: #b8c8e0;
    white-space: pre-wrap; word-break: break-word; line-height: 1.55;
  }

  .scenario {
    background: #1a1a2e; border: 1px solid #2a2a44;
    border-radius: 8px; padding: 14px; margin-bottom: 12px;
  }
  .scenario-head {
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 12px;
  }
  .scenario-name {
    font-family: "SF Mono", monospace; font-size: 12px;
    color: #d0d0e0; font-weight: 500;
  }
  .scenario-acc {
    font-size: 13px; font-weight: 600; font-variant-numeric: tabular-nums;
    padding: 3px 10px; border-radius: 4px;
    background: rgba(46, 204, 113, 0.15); color: #2ecc71;
  }

  .role {
    display: flex; gap: 10px; margin-bottom: 8px;
    padding: 10px 12px; background: #0e0e1a;
    border-radius: 6px; border-left: 3px solid #555;
  }
  .role:last-child { margin-bottom: 0; }
  .role .role-id {
    font-family: "SF Mono", monospace; font-size: 11px;
    font-weight: 700; color: #6a6a8a; flex-shrink: 0; width: 26px;
    padding-top: 1px;
  }
  .role .body { flex: 1; min-width: 0; }
  .role .head {
    display: flex; align-items: center; gap: 6px;
    margin-bottom: 5px; flex-wrap: wrap;
  }
  .role .name { font-size: 12px; font-weight: 600; color: #e8e8f0; }
  .role .type {
    font-size: 9px; padding: 1px 6px; border-radius: 3px;
    font-weight: 700; text-transform: uppercase; letter-spacing: 0.6px;
  }
  .role .output {
    font-family: "SF Mono", monospace; font-size: 10px;
    color: #888aa0; padding: 1px 6px;
    background: #1f1f33; border-radius: 3px;
  }
  .role .desc { font-size: 11.5px; color: #9a9ab0; line-height: 1.55; }

  /* Node type colors */
  .role.cot     { border-left-color: #4a9eff; }
  .role.cot     .type { background: rgba(74, 158, 255, 0.18); color: #6ab0ff; }
  .role.gate    { border-left-color: #f1c40f; }
  .role.gate    .type { background: rgba(241, 196, 15, 0.18); color: #f1c40f; }
  .role.custom  { border-left-color: #b07cc7; }
  .role.custom  .type { background: rgba(176, 124, 199, 0.18); color: #c89ee0; }
  .role.reduce  { border-left-color: #2ecc71; }
  .role.reduce  .type { background: rgba(46, 204, 113, 0.18); color: #2ecc71; }
  .role.route   { border-left-color: #ff7e5f; }
  .role.route   .type { background: rgba(255, 126, 95, 0.18); color: #ff9c82; }
  .role.default { border-left-color: #555; }
  .role.default .type { background: rgba(128, 128, 128, 0.18); color: #aaa; }

  @media (max-width: 900px) {
    #container { flex-direction: column; }
    #panel { width: 100%; height: 50vh; border-left: none; border-top: 1px solid #2a2a44; }
  }
</style>
</head>
<body>
<div id="container">
  <div id="tree-wrap">
    <div id="header">
      <h1>Search Tree</h1>
      <div class="sub">__RUN_NAME__ &middot; __MEMBER_COUNT__ members</div>
    </div>
    <div id="tree"></div>
    <div id="hint">
      <kbd>hover</kbd> inspect &nbsp;·&nbsp; <kbd>click</kbd> pin &nbsp;·&nbsp; <kbd>esc</kbd> unpin
    </div>
  </div>
  <div id="panel">
    <div class="placeholder">Hover a node to inspect</div>
  </div>
</div>

<script>
const figData = __FIG_JSON__;
const members = __MEMBERS_JSON__;

Plotly.newPlot('tree', figData.data, figData.layout, {
  responsive: true,
  displayModeBar: false,
  scrollZoom: true,
});

const treeDiv = document.getElementById('tree');
const panel = document.getElementById('panel');
let pinned = false;

treeDiv.on('plotly_hover', (ev) => {
  if (pinned) return;
  const mid = ev.points[0].customdata;
  if (mid && members[mid]) renderPanel(members[mid]);
});

treeDiv.on('plotly_click', (ev) => {
  const mid = ev.points[0].customdata;
  if (mid && members[mid]) {
    renderPanel(members[mid]);
    pinned = true;
    panel.classList.add('pinned');
  }
});

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    pinned = false;
    panel.classList.remove('pinned');
    panel.innerHTML = '<div class="placeholder">Hover a node to inspect</div>';
  }
});

window.addEventListener('resize', () => Plotly.Plots.resize(treeDiv));

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  })[c]);
}

// Match every "Nk: type — Name (output: foo) — Description" segment globally.
// The lookahead lets descriptions span newlines AND lets roles run together on one
// line (some node_roles strings come in without \n between roles). Each desc stops
// right before the next "Nk: type —" pattern or at end of string.
function parseRoles(text) {
  if (!text) return [];
  const re = /N(\d+):\s*([\w-]+)\s*[—–\-]\s*(.+?)\s*\(output:\s*([^)]+)\)\s*[—–\-]\s*(.+?)(?=\s+N\d+:\s*[\w-]+\s*[—–\-]|$)/gs;
  const roles = [];
  let m;
  while ((m = re.exec(text)) !== null) {
    roles.push({
      id: 'N' + m[1],
      type: m[2].toLowerCase(),
      name: m[3].trim(),
      output: m[4].trim(),
      desc: m[5].trim(),
    });
  }
  if (roles.length) return roles;
  // Fallback: render raw lines if nothing matched the structured shape.
  return text.split('\n').map(l => l.trim()).filter(Boolean).map(line => ({
    id: '', type: 'default', name: line, output: '', desc: ''
  }));
}

const KNOWN_TYPES = new Set(['cot', 'gate', 'custom', 'reduce', 'route']);

function renderRole(r) {
  const cls = KNOWN_TYPES.has(r.type) ? r.type : 'default';
  return `
    <div class="role ${cls}">
      <div class="role-id">${escapeHtml(r.id)}</div>
      <div class="body">
        <div class="head">
          <span class="name">${escapeHtml(r.name)}</span>
          <span class="type">${escapeHtml(r.type)}</span>
          ${r.output ? `<span class="output">→ ${escapeHtml(r.output)}</span>` : ''}
        </div>
        ${r.desc ? `<div class="desc">${escapeHtml(r.desc)}</div>` : ''}
      </div>
    </div>`;
}

function renderPanel(m) {
  const scenarios = Object.entries(m.scenarios || {}).sort();

  let html = `
    <div class="panel-header">
      <div class="panel-id">${escapeHtml(m.id)}</div>
      <div class="panel-fitness">${m.fitness.toFixed(4)}</div>
      <div class="panel-meta">
        <div><span class="label">gen</span>${m.generation}</div>
        <div><span class="label">via</span>${escapeHtml(m.created_by || '—')}</div>
        ${m.parent_id ? `<div><span class="label">parent</span>${escapeHtml(m.parent_id.slice(0,8))}</div>` : ''}
      </div>
    </div>`;

  if (m.topology) {
    html += `
      <div class="section">
        <div class="section-title">Topology</div>
        <div class="topology">${escapeHtml(m.topology)}</div>
      </div>`;
  }

  if (scenarios.length) {
    html += `<div class="section"><div class="section-title">Scenarios</div>`;
    for (const [sid, detail] of scenarios) {
      const roles = parseRoles(detail.node_roles);
      html += `
        <div class="scenario">
          <div class="scenario-head">
            <span class="scenario-name">${escapeHtml(sid)}</span>
            <span class="scenario-acc">${(detail.accuracy * 100).toFixed(1)}%</span>
          </div>
          ${roles.map(renderRole).join('')}
        </div>`;
    }
    html += `</div>`;
  }

  panel.innerHTML = html;
}
</script>
</body>
</html>
"""


def build_html_page(members: dict, fig: go.Figure, run_name: str) -> str:
    # Escape `</` inside JSON payloads so they can't prematurely close the <script> tag.
    fig_json = fig.to_json().replace("</", "<\\/")
    members_json = json.dumps(members).replace("</", "<\\/")

    return (
        PAGE_TEMPLATE
        .replace("__RUN_NAME__", run_name)
        .replace("__MEMBER_COUNT__", str(len(members)))
        .replace("__FIG_JSON__", fig_json)
        .replace("__MEMBERS_JSON__", members_json)
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) >= 2:
        folder = sys.argv[1]
    else:
        folder = input("Run folder path (e.g. artifacts/mmlu_pro): ").strip()

    run_dir = Path(folder).resolve()
    if not run_dir.exists():
        print(f"Folder not found: {run_dir}")
        sys.exit(1)

    print(f"Loading {run_dir} ...")
    members = load_run(run_dir)
    print(f"  {len(members)} members loaded")

    if not members:
        print("No members to render.")
        sys.exit(0)

    fig = build_figure(members)
    html = build_html_page(members, fig, run_dir.name)

    out = run_dir / "tree.html"
    out.write_text(html, encoding="utf-8")
    print(f"Saved -> {out}")
    webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()