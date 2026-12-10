#!/usr/bin/env python
"""docs/figures/architecture.svg: the shipped XSuM chain as one architecture figure for presentations (input, shared
encoder, heads sampled top to bottom, decoder; the style of Fig. 1 of arXiv:2611.26271). Content traces the shipped runs
m3_official / m2_official_m2vw / m4_official_m3w0; io_schematic.svg is the detailed version.

  python scripts/make_architecture_svg.py && rsvg-convert -f pdf -o reports/technote/architecture.pdf docs/figures/architecture.svg
"""
import re
from pathlib import Path

W, H = 1400, 880
FONT = "Liberation Sans, Helvetica, Arial, sans-serif"
FS, FS_H, FS_S = 14.5, 15.5, 12
LH = 20                      # line height
PAD, TOP = 12, 24            # box padding, first baseline
COL = {"in": "#2a7fc1", "enc": "#2aa58a", "cat": "#e0772b", "flow": "#f0b429", "out": "#555555"}

out = []
def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
SUB = 4
def runs(line):
    """**bold** -> bold tspan; `x` -> italic (variables); _{sub} -> subscript (dy shift, which librsvg honours)."""
    parts = re.split(r"(\*\*.+?\*\*|`.+?`|_\{.+?\})", line); s = ""; up = ""
    for p in parts:
        if not p: continue
        if p.startswith("_{"): s += f'<tspan dy="{SUB}" font-size="78%">{esc(p[2:-1])}</tspan>'; up = f' dy="-{SUB}"'; continue
        if p.startswith("**"): s += f'<tspan{up} font-weight="bold">{esc(p[2:-2])}</tspan>'
        elif p.startswith("`"): s += f'<tspan{up} font-style="italic">{esc(p[1:-1])}</tspan>'
        else: s += f'<tspan{up}>{esc(p)}</tspan>' if up else esc(p)
        up = ""
    return s
def box(x, y, w, lines, color, sw=2.0):
    h = TOP + LH * (len(lines) - 1) + PAD + 2
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="#fff" stroke="{color}" stroke-width="{sw}"/>')
    for i, l in enumerate(lines):
        out.append(f'<text x="{x + PAD}" y="{y + TOP + i * LH}" font-size="{FS_H if i == 0 else FS}">{runs(l)}</text>')
    return y + h
def label(x, y, s, size=FS_S, color="#333", anchor="start", weight="bold"):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{runs(s)}</text>')
def line(pts, dash=None, arrow=True, color="#333", sw=1.6):
    d = "M" + " L".join(f"{x},{y}" for x, y in pts)
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    mk = ' marker-end="url(#arr)"' if arrow else ""
    out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{extra}{mk}/>')

# ---- left column ------------------------------------------------------------------------------------------------
LX, LW = 40, 440
label(LX, 58, "INPUT")
y_in = 66
y_in_end = box(LX, y_in, LW, [
    "**Interaction**",
    "true vertex (`x`, `y`, `z`); distances to the cathode and the walls",
    "**Final-state particles** (any generator, post-FSI)",
    "species, three-momentum, kinetic energy; path lengths",
    "from the vertex to the cathode and the walls",
    "**80 summary features** (multiplicities, kinematics, totals)",
], COL["in"])
label(LX, y_in_end + 54, "ENCODER")
y_enc = y_in_end + 62
y_enc_end = box(LX, y_enc, LW, [
    "**Particle encoder**",
    "transformer, 4 layers, `d`=128, 4 heads, over the particle",
    "tokens and a context token carrying the 80 features",
    "⇒ event-level embedding `z` ∈ ℝ⁶⁴ (trained first, then frozen)",
    "every head below receives `z` and the 80 features",
], COL["enc"])
line([(LX + LW / 2, y_in_end), (LX + LW / 2, y_enc - 2)])

# ---- right column: heads -------------------------------------------------------------------------------------------
RX, RW = 610, 720
GAP = 34
heads = [
    ("cat", ["**Slice count head** (GBDT), categorical",
             "matched slices per neutrino `n`_{slc} ∈ {0, 1, 2+}; `n`_{slc} = 0 ⇒ no reconstructed record"]),
    ("cat", ["**Topology head** (MLP on `z`), categorical",
             "121 classes of (`n`_{pfp}, `n`_{prong}, `n`_{trk}, `n`_{proton}, `n`_{shower}); fixes which slice groups exist"]),
    ("cat", ["**Presence heads** (GBDTs), Bernoulli",
             "second track, two-track block, charge in 1–4 cm spheres, containment flags;",
             "point masses (vertex on a wall, back-to-back pair)"]),
    ("flow", ["**Slice flow** (conditional flow matching, ~50-d; MLP 6 × 1024, masked to the groups present)",
              "vertex residual (Δ`x`, Δ`y`, Δ`z`), ν score, cosmic scores; longest and second track: direction, length, PID, χ²;",
              "two-track block: `t`, opening angle, momenta, end points; wall flag + offset on lengths and end points"]),
    ("cat", ["**PFP count head** (MLP), categorical",
             "fitted PFPs `N`_{pfp} ∈ {0, …, 12}; sampled `N`_{pfp} fixes the number of PFP tokens"]),
    ("flow", ["**PFP set flow** (masked flow matching, `N`_{pfp} × 38)",
              "transformer, 4 layers, `d`=256, over the PFP tokens, conditioned on the slice values; per PFP: track score,",
              "start, direction, end, length, range and MCS momenta, χ² (μ, p, π, K), shower energy, dE/dx, …;",
              "per-axis wall flag + offset of the track end"]),
]
cond = ["`n`_{slc} ≥ 1", "topology", "topology, presence", "topology, slice values", "`N`_{pfp}, topology, slice values"]
label(RX - 14, 30, "HEADS ON THE SHARED ENCODER, sampled top to bottom ↓")
y = 66; ys = []
for kind, lines in heads:
    y1 = box(RX, y, RW, lines, COL[kind]); ys.append((y, y1)); y = y1 + GAP
# group panels (behind: insert before the boxes)
panels = []
for (a, b), name in (((ys[0][0], ys[3][1]), "SLICE GENERATOR  (one record per matched slice)"), ((ys[4][0], ys[5][1]), "PFP GENERATOR  (the PFP set of each slice)")):
    panels.append(f'<rect x="{RX - 14}" y="{a - 26}" width="{RW + 28}" height="{b - a + 38}" rx="10" fill="#f4f4f4" stroke="none"/>')
    panels.append(f'<text x="{RX + RW}" y="{a - 10}" font-size="{FS_S}" fill="#777" text-anchor="end" font-weight="bold">{esc(name)}</text>')
# conditioning arrows (dashed) between consecutive heads
cx = RX + 150
for i, c in enumerate(cond):
    a, b = ys[i][1], ys[i + 1][0]
    line([(cx, a), (cx, b - 2)], dash="4 3")
    label(cx + 8, (a + b) / 2 + 4, c, color="#555", weight="normal")

# ---- buses: encoder -> heads (solid), heads -> decoder (solid) ------------------------------------------------------
bx = (LX + LW + RX) / 2 - 20
y_mid = (y_enc + y_enc_end) / 2
line([(LX + LW, y_mid), (bx, y_mid)], arrow=False)
line([(bx, (ys[0][0] + ys[0][1]) / 2), (bx, (ys[-1][0] + ys[-1][1]) / 2)], arrow=False)
for a, b in ys:
    line([(bx, (a + b) / 2), (RX - 2, (a + b) / 2)])
rbx = RX + RW + 36
for a, b in ys:
    line([(RX + RW, (a + b) / 2), (rbx, (a + b) / 2)], arrow=False)

# ---- decoder -----------------------------------------------------------------------------------------------------
y_out = ys[-1][1] + 44
label(LX, y_out - 8, "OUTPUT")
y_out_end = box(LX, y_out, LW, [
    "**Decoder**",
    "inverse transforms, wall snapping, selection flags recomputed",
    "cafpyana dataframe format: slc and pfp generated,",
    "mcnu / mcprim / hdr / POT copied from the production",
], COL["out"])
y_dec = (y_out + y_out_end) / 2
line([(rbx, (ys[0][0] + ys[0][1]) / 2), (rbx, y_dec), (LX + LW + 2, y_dec)])
label(LX + 10, y_out_end + 34, "solid = data flow;   dashed = conditioning on quantities sampled by an earlier head", color="#555", weight="normal")

svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}" fill="#222" xml:space="preserve">',
       f'<rect width="{W}" height="{H}" fill="#fff"/>',
       '<defs><marker id="arr" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#333"/></marker></defs>',
       *panels, *out, "</svg>"]
Path("docs/figures/architecture.svg").write_text("\n".join(svg))
print("written docs/figures/architecture.svg", W, "x", H, "heads end at", ys[-1][1], "decoder at", y_out, "-", y_out_end)
