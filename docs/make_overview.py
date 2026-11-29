"""Overview figure (docs/img/overview.svg): the pipeline, the downstream checks and one timing. PNG: export the SVG at 2x.

    python docs/make_overview.py
"""
import html
import os

INK, MUTED, BLUE, ORANGE, GREEN, LINE = "#1f2933", "#5b6770", "#2a78d6", "#e08a2b", "#3a9a6b", "#8a94a0"
o = []


def rect(x, y, w, h, fill, stroke="none", r=0, sw=1):
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')


def dot(cx, cy, fill, r=4.5):
    o.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}"/>')


def text(x, y, t, size=11, color=MUTED, anchor="middle", bold=False):
    w = ' font-weight="bold"' if bold else ""
    o.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}"{w}>{html.escape(t)}</text>')


def arrow(x1, x2, y=105):
    o.append(f'<path d="M{x1} {y} L{x2 - 8} {y}" fill="none" stroke="{LINE}" stroke-width="1.5"/>')
    o.append(f'<path d="M{x2 - 9} {y - 5} L{x2} {y} L{x2 - 9} {y + 5} Z" fill="{LINE}" stroke="none"/>')


H = 480
rect(0, 0, 960, H, "#ffffff")
for cx, t in [(120, "Counts"), (360, "NMF restarts on the GPU"), (600, "Consensus"), (840, "Programs and usage")]:
    text(cx, 40, t, 13, INK, bold=True)
shades = ["#e6e9ee", "#8fb8ea", "#2a78d6", "#0b2e5c"]
for i, p in enumerate([0, 2, 0, 1, 1, 0, 3, 0, 0, 1, 0, 2, 2, 0, 1, 0, 0, 3, 0, 1]):
    rect(87 + (i % 4) * 17, 62 + (i // 4) * 17, 15, 15, shades[p], r=2)
text(120, 172, "cells × genes"); text(120, 187, "single-cell or spatial")
for i in range(5):
    rect(319 + 9 * i, 60 + 4 * i, 46, 70, BLUE if i == 4 else "#dbe8f8", BLUE, r=3)
text(360, 172, "30 restarts per k, run as one batch"); text(360, 187, "Apple MPS, NVIDIA CUDA or CPU")
for c, pts in [(BLUE, [(566, 78), (578, 72), (580, 88), (568, 92), (590, 80)]), (ORANGE, [(622, 90), (634, 84), (636, 100), (624, 104), (612, 100)]),
               (GREEN, [(590, 124), (602, 118), (604, 134), (592, 138), (580, 130)])]:
    for x, y in pts:
        dot(x, y, c)
dot(642, 134, "#c3c9d1"); dot(556, 120, "#c3c9d1")
text(600, 172, "restarts clustered, outliers dropped"); text(600, 187, "cNMF's own code")
for i, (c, w) in enumerate([(BLUE, 84), (ORANGE, 62), (GREEN, 44)]):
    rect(800, 68 + 24 * i, w, 13, c, r=3)
text(840, 172, "gene scores for each program"); text(840, 187, "usage of each program per cell")
arrow(196, 284); arrow(436, 524); arrow(676, 764)

o.append('<path d="M40 212 L920 212" fill="none" stroke="#e1e5ea" stroke-width="1"/>')
text(40, 238, "After the fit, across samples: which programs are shared, and which are private?", 12, INK, "start", bold=True)
boxes = [(40, BLUE, "Shared", "fit_per_sample, recurrence",
          ["NMF inside each sample", "programs that return in 3 or more samples", "tested against shuffled gene names"]),
         (340, ORANGE, "Private", "private_checks",
          ["returns with other random starts and in halves", "not depth, sex or quality genes", "used by enough cells"]),
         (640, GREEN, "Private and genomic", "gene_blocks, region_scores",
          ["top genes are neighbours on a chromosome", "whole region raised, cell by cell,", "in this sample only: candidate copy-number change"])]
for x, c, head, fn, lines in boxes:
    rect(x, 252, 280, 108, "#f4f6f8", r=6)
    dot(x + 16, 271, c, 5)
    text(x + 28, 275, head, 12, INK, "start", bold=True)
    text(x + 268, 275, fn, 9.5, MUTED, "end")
    for i, l in enumerate(lines):
        text(x + 16, 298 + 18 * i, l, 10.5, MUTED, "start")

o.append('<path d="M40 380 L920 380" fill="none" stroke="#e1e5ea" stroke-width="1"/>')
text(40, 406, "One k, 30 restarts, 63,013-cell tissue section (public 10x mouse brain), MacBook Pro (M3 Pro)", 12, INK, "start")
text(40, 432, "cNMF, 8 processes", 11, INK, "start"); rect(170, 421, 580, 14, "#b8bec7", r=3); text(758, 432, "21 min", 11, INK, "start")
text(40, 456, "cnmfgpu", 11, INK, "start"); rect(170, 445, 58, 14, BLUE, r=3); text(236, 456, "2.1 min", 11, INK, "start")
text(920, 456, "same programs as original cNMF", 11, MUTED, "end")

svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{H}" viewBox="0 0 960 {H}" font-family="Helvetica, Arial, sans-serif">\n' + "\n".join(o) + "\n</svg>\n"
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "img", "overview.svg"), "w").write(svg)
print("wrote overview.svg")
