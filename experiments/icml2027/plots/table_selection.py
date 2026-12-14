"""Emit supplementary results using the precomputed layout summaries."""

import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
SOURCES = (
    ("darcy_dit", "Darcy DiT"),
    ("darcy_mlp", "Darcy MLP"),
    ("burgers_mlp", "Burgers MLP"),
)


def line(values):
    print(" & ".join(values) + r" \\")


print(r"""\begin{center}
\small
\begin{tabular}{lrrrrrr}
\toprule
Source & Far hits & MSE hits & ES hits & Mean excess & Max excess & Best lengths (counts)\\
\midrule""")
for name, label in SOURCES:
    row = json.loads((ROOT / f"{name}.json").read_text())
    winners = ", ".join(
        f"{k} ({row['best'].count(k)})" for k in sorted(set(row["best"]), key=int)
    )
    line(
        [
            label,
            *[str(row[k]["hits"]) + "/12" for k in ("far", "mse", "raw_es")],
            *[f"{row[k] * 100:.2f}" + r"\%" for k in ("mean_regret", "max_regret")],
            winners,
        ]
    )
print(r"""\bottomrule
\end{tabular}
\end{center}""")
print(r"""\begin{center}
\small
\begin{tabular}{lrrrrrr}
\toprule
Source & Arm & Near & Far & Total MSE & Raw ES & Selected minus arm, 95\% CI \\
\midrule""")
for i, (name, label) in enumerate(SOURCES):
    if i:
        print(r"\midrule")
    d = json.loads((ROOT / f"{name}.json").read_text())
    for j, (arm, row) in enumerate(d["overall"].items()):
        effect, lo, hi = [v * 1e4 for v in d["paired_mse"][arm]]
        contrast = (
            "---" if arm == "1" else "$" + f"{effect:+.3f}$ $[{lo:+.3f},{hi:+.3f}]$"
        )
        line(
            [
                label if not j else "",
                arm,
                *[f"{row[k] * 1e4:.3f}" for k in ("near_mse", "far_mse", "mse")],
                f"{row['es']:.5f}",
                contrast,
            ]
        )
print(r"""\bottomrule
\end{tabular}
\end{center}""")
