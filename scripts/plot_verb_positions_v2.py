#!/usr/bin/env python3
"""Paper figure: held-out verbs placed along the v2 coordinate, three models (descriptive; the tests are GC).

Input: results/{m}/das_v2/graded_check/verbs.csv (run_graded_check.py: position of each held-out participle along v2
at the model's first rule site, "SUBJ AUX PART" frames, scaled per basis so the training I mean is 0 and T mean 1,
averaged over the 15 bases and 7 subjects) and the graded check's Pile counts (analyze_graded_check.counts: F = log10
count of the participle). x = position, y = log10 Pile count. T filled blue; I orange, plain filled and
prepositional-object hollow (the subtype is a secondary encoding, never colour alone).

Output: reports/figures/verb_positions_v2.{png,pdf}; reports/figures/verb_positions_v2.csv (the plotted table).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_graded_check import counts

T_COL, I_COL = "#2a78d6", "#eb6834"  # validated pair (dataviz validator: all checks pass, light)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
MODELS = (("pythia", "Pythia-1.4B, site 8"), ("gemma", "Gemma-3-1B, site 5"), ("olmo", "OLMo-2-1B, site 9"))
LABEL = {"pythia": ["slept", "lingered", "replied", "adhered", "wagged", "blurted", "dispossessed"]}


def main():
    C = counts()
    rows = []
    for m, _ in MODELS:
        V = pd.read_csv(f"results/{m}/das_v2/graded_check/verbs.csv").join(C[["F", "PS"]], on="part")
        rows.append(V.assign(model=m))
    D = pd.concat(rows, ignore_index=True)
    out = Path("reports/figures/verb_positions_v2")
    out.parent.mkdir(parents=True, exist_ok=True)
    D[["model", "part", "lemma", "pair_id", "cls", "subtype", "z_v2", "z_umd", "F", "PS"]].to_csv(
        out.with_suffix(".csv"), index=False)
    D = D[D.F.notna()]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), dpi=200, sharey=True)
    lo, hi = D.F.min(), D.F.max()
    pad = 0.06 * (hi - lo)
    xlo, xhi = D.z_v2.min() - 0.08, D.z_v2.max() + 0.08
    for ax, (m, title) in zip(axes, MODELS):
        d = D[D.model == m]
        for sel, col, face, name, z in (
                (d.cls == "T", T_COL, T_COL, "transitive", 2),
                (d.subtype == "plain", I_COL, I_COL, "intransitive", 3),
                (d.subtype == "prep_object", I_COL, "white", "intransitive, prepositional object", 3)):
            x = d[sel]
            ax.scatter(x.z_v2, x.F, s=11, facecolor=face, edgecolor=col, linewidth=0.8, alpha=0.75 if z == 2 else 0.9,
                       zorder=z, label=f"{name} (n={len(x)})")
        for v in (0, 1):
            ax.axvline(v, color=MUTED, lw=0.7, ls=(0, (3, 3)), zorder=1)
        ax.set_ylim(lo - pad, hi + 2.4 * pad)
        ax.set_xlim(xlo, xhi)
        for v, t in ((0, "train I mean"), (1, "train T mean")):
            ax.text(v, hi + 1.2 * pad, t, ha="center", va="bottom", fontsize=5.8, color=MUTED)
        for _, r in d[d.part.isin(LABEL.get(m, []))].iterrows():
            left = r.z_v2 > 0.95
            ax.annotate(r.part, (r.z_v2, r.F), xytext=(-3 if left else 3, 2), textcoords="offset points",
                        fontsize=5.5, color=INK, ha="right" if left else "left", zorder=4)
        ax.set_title(title, fontsize=7.5, color=INK, pad=3)
        ax.set_xlabel("position along v2 (training I = 0, T = 1)", fontsize=6.8, color=INK)
        ax.tick_params(labelsize=6.2, colors=MUTED)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(MUTED)
    axes[0].set_ylabel("participle count in the Pile (log10)", fontsize=6.8, color=INK)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.3, frameon=False, loc="lower center", ncol=3, handletextpad=0.2, columnspacing=1.2,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out.with_suffix(".png"))
    fig.savefig(out.with_suffix(".pdf"))
    print(out.with_suffix(".png"), len(D), "verbs with counts")


if __name__ == "__main__":
    main()
