"""Typeset the measured outcomes. Reads summaries and never calls a model."""

import json
from pathlib import Path
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap, BoundaryNorm

ROOT = Path(__file__).resolve().parent
INK = "#142C40"
MID = "#475E70"
RULE = "#CBD9DD"
TEAL = "#00736C"
RUST = "#AC441B"
BLUE = "#36599E"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "xtick.color": MID,
        "ytick.color": MID,
        "axes.labelcolor": MID,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
    }
)


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def txt(f, x, y, text, size=10, c=INK, b=False, align="left"):
    return f.text(
        x,
        y,
        text,
        ha=align,
        va="center",
        fontsize=size,
        color=c,
        fontweight="bold" if b else "normal",
    )


def line(f, y):
    f.add_artist(
        Line2D([0.055, 0.945], [y, y], color=RULE, lw=0.8, transform=f.transFigure)
    )


def page(i, topic, title, subtitle):
    fig = plt.figure(figsize=(11.7, 8.27))
    txt(
        fig,
        0.055,
        0.949,
        "CNF FOR GENERATIVE MODELS     /     " + topic.upper(),
        10,
        TEAL,
        True,
    )
    txt(fig, 0.945, 0.949, f"EXPERIMENTS     {i:02}  /  03", 9, MID, True, "right")
    txt(fig, 0.055, 0.884, title, 22, INK, True)
    txt(fig, 0.055, 0.835, subtitle, 10.5, MID)
    line(fig, 0.802)
    line(fig, 0.065)
    txt(
        fig,
        0.055,
        0.035,
        "Repeated test fields   •   20 samples per field   •   Smaller MSE and energy scores are better",
        9,
        MID,
    )
    txt(fig, 0.945, 0.035, "12 DEC 2026", 9, MID, True, "right")
    return fig


def table(f, y, step, cols, head, rows, emph=(), sz=10):
    for i, row in enumerate([head] + rows):
        for j, (x, s) in enumerate(zip(cols, row)):
            txt(
                f,
                x,
                y,
                s,
                sz if i else sz - 1,
                TEAL if i - 1 in emph else (MID if not i else INK),
                not i or i - 1 in emph,
                "right" if j else "left",
            )
        if i == 0:
            line(f, y - step * 0.49)
        y -= step


def fit_page(res):
    fig = page(
        1,
        "Training seeds",
        "Which design choices survive retraining?",
        "Burgers uses 500 full fields. Darcy uses the unobserved part of 1,000 fields. All rows use stepwise QR with 50 evaluations.",
    )
    chart = fig.add_axes([0.305, 0.521, 0.625, 0.204])
    points = []
    rows = []
    names = ["Burgers   ·   MLP", "Burgers   ·   small DiT", "Darcy   ·   DiT"]
    for i, kind in enumerate(["mlp", "sdit", "darcy"]):
        panel = res[kind]
        a, b, metric, unit = (
            ("hybrid", "soft", "mse", 1e4)
            if i == 2
            else ("neural_stepwise_qr", "spline_stepwise_qr", "full_mse", 100)
        )
        diff = panel["contrasts"][a + "_minus_" + b][metric]
        points.extend(diff["pct_by_seed"])
        yy = 2 - i
        for k, c in enumerate([RUST, BLUE, TEAL]):
            chart.scatter(
                diff["pct_by_seed"][k],
                yy + (1 - k) * 0.18,
                s=49,
                color=c,
                marker=["o", "s", "^"][k],
                zorder=5,
                label=f"Seed {211 + k}" if i == 0 else None,
            )
        chart.plot(
            [min(diff["pct_by_seed"]), max(diff["pct_by_seed"])],
            [yy, yy],
            lw=1.5,
            color=RULE,
        )
        ma, mb = [panel["means"][m][metric]["mean"] * unit for m in [a, b]]
        ci = diff["bonferroni"]
        rows.append(
            [
                names[i],
                f"{ma:.4f}",
                f"{mb:.4f}",
                f"{diff['percent']:+.2f}%",
                f"{diff['new_only_percent']:+.2f}%",
                f"[{ci[0] * unit:+.4f}, {ci[1] * unit:+.4f}]",
            ]
        )
        txt(fig, 0.055, 0.521 + 0.204 * (yy + 0.5) / 3, names[i], 11, INK, True)
        txt(
            fig,
            0.055,
            0.521 + 0.204 * (yy + 0.5) / 3 - 0.024,
            "Hybrid vs soft loss" if i == 2 else "Sobolev vs spline",
            9,
            MID,
        )
    chart.set_ylim(-0.5, 2.5)
    chart.set_xlim(min(points + [0]) - 1.1, max(points + [0]) + 1.1)
    chart.axvline(0, color=INK, lw=0.9)
    chart.set_yticks([])
    chart.grid(axis="x", color=RULE, lw=0.7)
    chart.tick_params(length=0)
    chart.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(100, decimals=0))
    chart.legend(
        loc="upper left", bbox_to_anchor=(0, 1.28), frameon=False, ncols=3, fontsize=9
    )
    txt(fig, 0.055, 0.766, "Relative change in MSE", 11, TEAL, True)
    table(
        fig,
        0.445,
        0.044,
        [0.055, 0.34, 0.435, 0.555, 0.693, 0.945],
        [
            "Comparison",
            "First",
            "Second",
            "Change",
            "212–213 only",
            "Adjusted interval for Δ",
        ],
        rows,
    )
    txt(
        fig,
        0.055,
        0.277,
        "For Burgers, means are percentages and differences are in percentage points. For Darcy, both use units of 10⁻⁴.",
        9,
        MID,
    )
    txt(
        fig,
        0.055,
        0.246,
        "Intervals resample paired fields after averaging over fits. Bonferroni adjustment covers the three primary contrasts.",
        9,
        MID,
    )
    txt(
        fig,
        0.055,
        0.214,
        "Seeds 212 and 213 match initial weights within architecture. The archived 211 fits lack this guarantee. Seed uncertainty is separate.",
        9,
        MID,
    )
    line(fig, 0.182)
    v = read("table3")
    txt(fig, 0.055, 0.145, "Darcy MLP generators", 11, TEAL, True)
    txt(fig, 0.055, 0.103, "Relative ES × 100, seed 211", 9, MID)
    for x, (arm, alias) in zip(
        [0.4, 0.6, 0.8],
        [("fourier_289", "Fourier"), ("pod_289", "POD"), ("mlp_289_pca", "MLP-PCA")],
    ):
        txt(fig, x, 0.145, alias, 10, MID, True)
        txt(fig, x, 0.104, f"{100 * v[arm]['rel_es']:.3f}", 13, INK, True)
    return fig


def spread_page(res):
    fig = page(
        2,
        "Burgers ensembles",
        "Changing spread at a fixed prediction mean",
        "Each fit uses one scale chosen on 1,000 training fields. Scores use the same 1,000 test fields and 50-step MLP draws as Appendix H.1.",
    )
    data = res["h1"]["means"]
    arms = ["stepwise_qr", "terminal_qr", "eci_m1", "expanded", "scaled", "centered"]
    names = [
        "Stepwise QR",
        "Terminal QR",
        "ECI-M1",
        "Rescaled FM",
        "Scaled Gaussian",
        "FM mean + Gaussian",
    ]
    colors = [BLUE, MID, MID, TEAL, RUST, INK]
    for j, (k, title, mul) in enumerate(
        [("es", "Raw energy score", 1), ("mse", "Relative MSE (%)", 100)]
    ):
        ax = fig.add_axes([0.255 + j * 0.365, 0.498, 0.302, 0.233])
        txt(fig, 0.255 + j * 0.365, 0.758, title, 11, INK, True)
        for i, (a, c) in enumerate(zip(arms, colors)):
            x = mul * data[a][k]["mean"]
            xs = mul * np.array(data[a][k]["per_seed"])
            ax.plot([xs.min(), xs.max()], [5 - i] * 2, color=c, lw=2.5)
            ax.scatter(
                xs, [5 - i] * 3, color=c, s=22, alpha=0.45, edgecolor="none", zorder=3
            )
            ax.scatter(x, 5 - i, color=c, s=53, edgecolor="white", lw=0.7, zorder=4)
            if j == 0:
                txt(
                    fig,
                    0.055,
                    0.498 + 0.233 * (5.5 - i) / 6,
                    names[i],
                    10,
                    c,
                    i in (0, 3),
                )
        ax.set_ylim(-0.5, 5.5)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
        ax.tick_params(length=0)
        ax.grid(axis="x", color=RULE, lw=0.7)
        ax.margins(x=0.09)
    rows = []
    for a, label in zip(arms, names):
        r = data[a]
        nums = [
            100 * r["mse"]["mean"],
            r["truth_distance"]["mean"],
            r["pair_distance"]["mean"] / 2,
            r["es"]["mean"],
            100 * r["rel_es"]["mean"],
        ]
        rows.append([label] + [f"{x:.3f}" for x in nums])
    table(
        fig,
        0.420,
        0.036,
        [0.055, 0.35, 0.492, 0.637, 0.769, 0.945],
        [
            "Ensemble",
            "MSE (%)",
            "Truth distance",
            "Half pair",
            "Raw ES",
            "Relative ES × 100",
        ],
        rows,
        (0, 3),
    )
    scalars = ", ".join(f"{v['expanded']:.2f}×" for v in res["scales"])
    txt(
        fig,
        0.055,
        0.156,
        "Dots mark averages and lines span the three fits. Stepwise FM deviations were multiplied by "
        + scalars
        + " in seed order.",
        9,
        MID,
    )
    txt(
        fig,
        0.055,
        0.125,
        "The last row adds centered Gaussian fluctuations to the same stepwise FM mean. The standalone Gaussian has its own projected mean.",
        9,
        MID,
    )
    txt(
        fig,
        0.055,
        0.094,
        "Raw ES equals truth distance minus half the mean pairwise distance. Relative ES divides by each field’s unobserved target norm.",
        9,
        MID,
    )
    return fig


def cv_page():
    fig = page(
        3,
        "Additional observations",
        "Selecting a kernel length for a known layout",
        "The generator sees the original sites only. Each layout adds 25 observations for the correction. Each task uses one frozen generator.",
    )
    colors = ["#edf4f5", "#cee9e3", "#8dcdc2", "#3e9c92", "#0b6d69", "#103c49"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm([0, 0.05, 0.1, 0.25, 0.5, 1, 100], len(colors))
    tab = []
    for i, (k, title) in enumerate(
        [("darcy", "Darcy DiT"), ("burgers", "Burgers MLP")]
    ):
        cal = read(k + "_choices")["rules"]["dense"]
        result = read(k + "_cv")
        lengths = [1, 2, 4, 8, 16, 64]
        with np.load(ROOT / (k + "_cv.npz")) as data:
            means = data["test"].mean(0)
        excess = 100 * (means / means.min(1, keepdims=True) - 1)
        x = 0.075 + 0.47 * i
        txt(fig, x, 0.758, title, 12, INK, True)
        ax = fig.add_axes([x, 0.512, 0.4, 0.195])
        ax.imshow(
            excess.T, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest"
        )
        ax.set_yticks(np.arange(6), lengths)
        ax.set_xticks(
            np.arange(12),
            [f"L{j + 1}" for j in range(6)] + [f"G{j + 1}" for j in range(6)],
        )
        ax.tick_params(length=0, labelsize=8)
        ax.axvline(5.5, color="white", lw=2)
        for j, a in enumerate(result["oracle_lengths"]):
            ax.add_patch(
                Rectangle(
                    (j - 0.405, lengths.index(a) - 0.40),
                    0.81,
                    0.8,
                    fill=False,
                    ec=INK,
                    lw=1.1,
                )
            )
            ax.scatter(
                j, lengths.index(cal[j]), s=20, color=RUST, linewidths=0, zorder=4
            )
        for j, key in enumerate(
            ["geometry", "pooled", "dense", "sparse", "individual"]
        ):
            r = result["methods"][key]
            if not i:
                tab.append(
                    [
                        [
                            "Geometry",
                            "One length per task",
                            "Training fields by layout",
                            "Training sites, five folds",
                            "Test sites, five folds",
                        ][j]
                    ]
                )
            tab[j] += [
                str(r["hits"]) + "/12",
                f"{r['mean_excess']:.3f}%",
                f"{r['max_excess']:.3f}%",
            ]
    txt(fig, 0.055, 0.447, "Excess MSE", 9, INK, True)
    for j, (c, s) in enumerate(
        zip(colors, ["<0.05%", "0.05%+", "0.1%+", "0.25%+", "0.5%+", "1%+"])
    ):
        x = 0.175 + j * 0.081
        fig.add_artist(
            Rectangle((x, 0.437), 0.013, 0.019, facecolor=c, transform=fig.transFigure)
        )
        txt(fig, x + 0.017, 0.447, s, 8, MID)
    txt(fig, 0.674, 0.447, "●  Training choice", 9, RUST, True)
    txt(fig, 0.817, 0.447, "□  Test optimum", 9, INK, True)
    table(
        fig,
        0.386,
        0.037,
        [0.055, 0.39, 0.488, 0.572, 0.735, 0.839, 0.945],
        [
            "Selection rule",
            "Darcy hits",
            "Avg. gap",
            "Max. gap",
            "Burgers hits",
            "Avg. gap",
            "Max. gap",
        ],
        tab,
        (2,),
    )
    txt(
        fig,
        0.055,
        0.151,
        "Rows of each map are Matérn lengths. Columns L1–L6 are local layouts and G1–G6 are global layouts. Test optima are descriptive.",
        9,
        MID,
    )
    txt(
        fig,
        0.055,
        0.119,
        "Gaps are relative to the best fixed length per layout. A hit means matching or beating that score. Only the last rule can vary by field.",
        9,
        MID,
    )
    txt(
        fig,
        0.055,
        0.089,
        "Full training fields allow offline calibration at known locations. Five-fold rules see only the 25 added measurements and original sites.",
        9,
        MID,
    )
    return fig


def main():
    res = read("results")
    with PdfPages(ROOT / "evidence.pdf") as pdf:
        for page in [fit_page(res), spread_page(res), cv_page()]:
            pdf.savefig(page)
            plt.close(page)


if __name__ == "__main__":
    main()
