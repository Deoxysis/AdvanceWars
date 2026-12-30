from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import aw_sim

_TERR_CHAR = [
    ".", "W", "M", "=", "~", "B", "S", "R", ",", "H", "C", "F", "A", "P", "T", "L", "X", "|"
]
_UNIT_CODE = [
    "In", "Mc", "Rc", "Tk", "Md", "Ne", "Mg", "AP", "Ar", "Rk", "AA", "Ms",
    "Ft", "Bm", "BC", "TC", "BS", "Cr", "Ln", "Sb", "BB", "Cv"
]
_REASON_NAME = [
    "Ongoing", "Rout", "HQ Capture", "Lab Loss", "Capture Limit",
    "Days Limit (Props)", "Days Limit (Draw)", "Resign", "Mutual Draw"
]


def snapshot_env(env: aw_sim.AdvanceWarsEnv, h: int, w: int, co0: int, co1: int, note: str = "") -> Dict[str, Any]:
    tiles = []
    units = []
    for y in range(h):
        row_t = []
        for x in range(w):
            t = env.tile_at(y, x)
            row_t.append([t["terrain"], t["owner"], t["capture"], int(t["silo_used"])])
            u = env.unit_at(y, x)
            if u["type"] >= 0:
                units.append({
                    "y": y,
                    "x": x,
                    "type": u["type"],
                    "code": _UNIT_CODE[u["type"]],
                    "owner": u["owner"],
                    "hp": (u["hp"] + 9) // 10,
                    "acted": u["acted"],
                    "sub": u["sub"],
                    "cargo": u["cargo"],
                })
        tiles.append(row_t)

    return {
        "h": h,
        "w": w,
        "day": env.day,
        "cur": env.current_player,
        "co": [aw_sim.co_name(co0), aw_sim.co_name(co1)],
        "funds": [env.funds(0), env.funds(1)],
        "game_over": env.game_over,
        "winner": env.winner,
        "reason": _REASON_NAME[env.reason],
        "note": note,
        "tiles": tiles,
        "units": units,
    }


def render_ascii(env: aw_sim.AdvanceWarsEnv, h: int, w: int, co0: int, co1: int) -> str:
    lines = [
        f"Day {env.day} | Turn: P{env.current_player} | "
        f"P0({aw_sim.co_name(co0)})={env.funds(0)}G | P1({aw_sim.co_name(co1)})={env.funds(1)}G"
    ]
    header = "    " + " ".join(f"{x:^4d}" for x in range(w))
    lines.append(header)
    for y in range(h):
        cells = []
        for x in range(w):
            u = env.unit_at(y, x)
            t = env.tile_at(y, x)
            if u["type"] >= 0:
                vhp = (u["hp"] + 9) // 10
                vhp_c = "0" if vhp == 10 else str(vhp)
                owner_tag = "R" if u["owner"] == 0 else "B"
                cells.append(f"{owner_tag}{_UNIT_CODE[u['type']]}{vhp_c}")
            else:
                tc = "x" if (t["terrain"] == 16 and t["silo_used"]) else _TERR_CHAR[t["terrain"]]
                oc = "0" if t["owner"] == 0 else ("1" if t["owner"] == 1 else ".")
                cells.append(f" {tc}{oc} ")
        lines.append(f"{y:2d}: " + " ".join(cells))
    if env.game_over:
        wstr = "DRAW" if env.winner == aw_sim.OWNER_NEUTRAL else f"P{env.winner}"
        lines.append(f"RESULT: {wstr} ({_REASON_NAME[env.reason]})")
    return "\n".join(lines)


class ReplayRecorder:
    def __init__(self, h: int, w: int, co0: int, co1: int):
        self.h = h
        self.w = w
        self.co0 = co0
        self.co1 = co1
        self.frames: List[Dict[str, Any]] = []

    def record(self, env: aw_sim.AdvanceWarsEnv, note: str = "") -> None:
        self.frames.append(snapshot_env(env, self.h, self.w, self.co0, self.co1, note))


def save_html_replay(frames: List[Dict[str, Any]], out_path: str | Path) -> Path:
    data_json = json.dumps(frames)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Advance Wars RL Replay</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #12161f; color: #e6edf3; margin: 16px; }}
  .hud {{ display: flex; gap: 14px; align-items: center; margin-bottom: 10px; flex-wrap: wrap; }}
  .badge {{ padding: 6px 12px; border-radius: 6px; background: #1e2636; font-weight: 600; font-size: 13px; }}
  .p0 {{ border-left: 4px solid #ef4444; }}
  .p1 {{ border-left: 4px solid #3b82f6; }}
  .controls {{ display: flex; gap: 8px; align-items: center; margin-bottom: 12px; }}
  button {{ background: #2b364d; color: #fff; border: none; padding: 6px 12px; border-radius: 5px; cursor: pointer; }}
  button:hover {{ background: #3b4b6b; }}
  #board-wrap {{ overflow: auto; max-width: 100%; }}
  #board {{ display: grid; gap: 1px; background: #0a0d12; padding: 4px; width: fit-content; border-radius: 6px; }}
  .tile {{ width: var(--tile, 38px); height: var(--tile, 38px); position: relative; font-size: 10px; display: flex; align-items: center; justify-content: center; user-select: none; }}
  .prop-tag {{ position: absolute; top: 1px; left: 2px; font-size: var(--ptag, 9px); font-weight: 700; opacity: 0.9; color: #111827; text-shadow: 0 0 2px rgba(255,255,255,0.65); }}
  .unit {{ width: var(--unit, 30px); height: var(--unit, 30px); border-radius: 5px; display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: var(--ufont, 11px); color: #fff; box-shadow: 0 1px 3px rgba(0,0,0,0.6); position: relative; box-sizing: border-box; }}
  .u0 {{ background: #dc2626; border: 2px solid #fca5a5; }}
  .u1 {{ background: #2563eb; border: 2px solid #93c5fd; }}
  .acted {{ filter: brightness(0.62); }}
  .sub {{ border-style: dashed; opacity: 0.85; }}
  .hp {{ position: absolute; bottom: -2px; right: 1px; font-size: var(--hpfont, 9px); background: rgba(0,0,0,0.78); padding: 0 2px; border-radius: 2px; line-height: 1.1; }}
  .cargo {{ position: absolute; top: -2px; right: 1px; font-size: 8px; background: #f59e0b; color: #111; padding: 0 2px; border-radius: 2px; line-height: 1.1; font-weight: 800; }}
</style>
</head>
<body>
<div class="hud" id="hud"></div>
<div class="controls">
  <button onclick="step(-1)">&larr; Prev</button>
  <button id="playBtn" onclick="togglePlay()">Play</button>
  <button onclick="step(1)">Next &rarr;</button>
  <input id="slider" type="range" min="0" max="0" value="0" oninput="go(parseInt(this.value))" style="width:260px" />
  <span id="frameInfo"></span>
</div>
<div id="board-wrap"><div id="board"></div></div>
<script>
const FRAMES = {data_json};
const T_COLOR = [
  "#7cb342","#2e7d32","#6d4c41","#9e9e9e","#4fc3f7","#bcaaa4","#1565c0","#0d47a1","#ffe082",
  "#fbc02d","#cfd8dc","#b0bec5","#90a4ae","#78909c","#ce93d8","#80cbc4","#ffab91","#37474f"
];
const T_LABEL = ["","W","M","","~","B","","R","","HQ","C","F","A","P","T","L","X","|"];
const OWN_RING = ["#ef4444","#3b82f6","#e2e8f0"];
let idx = 0, timer = null;
const slider = document.getElementById("slider");
slider.max = Math.max(0, FRAMES.length - 1);

function render() {{
  const f = FRAMES[idx];
  const winTxt = f.game_over ? (" | WINNER: " + (f.winner === 2 ? "DRAW" : "P"+f.winner) + " (" + f.reason + ")") : "";
  document.getElementById("hud").innerHTML =
    `<div class="badge">Day ${{f.day}} &bull; Turn P${{f.cur}} (${{f.h}}x${{f.w}})${{winTxt}}</div>` +
    `<div class="badge p0">P0 ${{f.co[0]}}: ${{f.funds[0]}}G</div>` +
    `<div class="badge p1">P1 ${{f.co[1]}}: ${{f.funds[1]}}G</div>` +
    (f.note ? `<div class="badge">${{f.note}}</div>` : "");
  document.getElementById("frameInfo").textContent = `${{idx + 1}} / ${{FRAMES.length}}`;
  slider.value = idx;

  // Responsive tile sizing so 8x8 looks crisp and 30x25..36x36 fit without cramped overflow
  const tilePx = (f.w > 26 || f.h > 24) ? 26 : ((f.w > 20 || f.h > 18) ? 30 : 38);
  const unitPx = Math.max(20, tilePx - 6);
  const uFont = tilePx <= 26 ? 9 : (tilePx <= 30 ? 10 : 11);
  const hpFont = tilePx <= 26 ? 8 : 9;

  const board = document.getElementById("board");
  board.style.setProperty("--tile", tilePx + "px");
  board.style.setProperty("--unit", unitPx + "px");
  board.style.setProperty("--ufont", uFont + "px");
  board.style.setProperty("--hpfont", hpFont + "px");
  board.style.setProperty("--ptag", (tilePx <= 26 ? 8 : 9) + "px");
  board.style.gridTemplateColumns = `repeat(${{f.w}}, ${{tilePx}}px)`;

  const umap = {{}};
  for (const u of f.units) umap[u.y * f.w + u.x] = u;

  let html = "";
  for (let y = 0; y < f.h; y++) {{
    for (let x = 0; x < f.w; x++) {{
      const [t, o, cap, su] = f.tiles[y][x];
      const isEmptySilo = (t === 16 && su === 1);
      const bg = isEmptySilo ? "#90a4ae" : (T_COLOR[t] || "#7cb342");
      const isProp = t >= 9 && t <= 15;
      const border = isProp ? `box-shadow: inset 0 0 0 3px ${{OWN_RING[o]}};` : "";
      const baseLbl = isEmptySilo ? "x" : T_LABEL[t];
      const lbl = baseLbl + (cap > 0 ? `(${{cap}})` : "");
      const u = umap[y * f.w + x];
      const uHtml = u
        ? `<div class="unit u${{u.owner}} ${{u.acted ? 'acted' : ''}} ${{u.sub ? 'sub' : ''}}" title="P${{u.owner}} ${{u.code}} ${{u.hp}}HP (${{y}},${{x}})">${{u.code}}<span class="hp">${{u.hp}}</span>${{u.cargo > 0 ? `<span class="cargo">L${{u.cargo}}</span>` : ""}}</div>`
        : "";
      html += `<div class="tile" style="background:${{bg}};${{border}}" title="(${{y}},${{x}})"><span class="prop-tag">${{lbl}}</span>${{uHtml}}</div>`;
    }}
  }}
  board.innerHTML = html;
}}
function go(i) {{ idx = Math.max(0, Math.min(FRAMES.length - 1, i)); render(); }}
function step(d) {{ go(idx + d); }}
function togglePlay() {{
  if (timer) {{ clearInterval(timer); timer = null; document.getElementById("playBtn").textContent = "Play"; }}
  else {{
    document.getElementById("playBtn").textContent = "Pause";
    timer = setInterval(() => {{ if (idx < FRAMES.length - 1) {{ idx++; render(); }} else togglePlay(); }}, 220);
  }}
}}
if (FRAMES.length > 0) render();
</script>
</body>
</html>"""
    p = Path(out_path)
    p.write_text(html, encoding="utf-8")
    return p
