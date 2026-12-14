"""Render per-seed results from the frozen analysis summary."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = {
    "neural_stepwise_qr": "Sobolev 逐步 QR",
    "neural_terminal_qr": "Sobolev 末步 QR",
    "neural_eci_m1": "Sobolev ECI-M1",
    "spline_stepwise_qr": "样条逐步 QR",
    "soft": "Soft",
    "hybrid": "Hybrid",
    "archived_hybrid": "Hybrid 历史权重",
    "stepwise_qr": "逐步 QR",
    "terminal_qr": "末步 QR",
    "eci_m1": "ECI-M1",
    "scaled": "校准高斯",
    "expanded": "逐步 QR 放大偏差",
    "centered": "FM 均值加高斯",
}


def row(*values):
    return "| " + " | ".join(map(str, values)) + " |"


def header(*values):
    return [row(*values), row("---", *["---:"] * (len(values) - 1))]


def main():
    stats = json.loads((ROOT / "results.json").read_text())
    lines = [
        "# 第五阶段逐种子结果",
        "",
        "三次训练对应相同的测试场。各行按场取平均，再给出种子间的均值与样本标准差。正文应区别测试场抽样波动与训练波动。",
        "",
    ]
    for kind, task in [
        ("mlp", "Burgers MLP"),
        ("sdit", "Burgers 小 DiT"),
        ("darcy", "Darcy DiT"),
        ("h1", "Burgers H.1 MLP"),
    ]:
        y = stats[kind]
        metric, mul, unit = (
            ("full_mse", 100, "全场相对 MSE，%")
            if kind in ("sdit", "mlp")
            else ("mse", 1e4, "未观测相对 MSE，10⁻⁴")
            if kind == "darcy"
            else ("mse", 100, "未观测相对 MSE，%")
        )
        lines += [
            "## " + task,
            "",
            f"{unit}。{y['n']} 个场，每场 20 个输出。原始 ES 与相对 ES 均在未观测点计算。",
            "",
        ]
        lines += header(
            "方法", "211", "212", "213", "均值", "标准差", "原始 ES", "相对 ES"
        )
        for arm, s in y["means"].items():
            m = s[metric]
            lines.append(
                row(
                    LABELS[arm],
                    *[f"{v * mul:.5f}" for v in m["per_seed"] + [m["mean"], m["sd"]]],
                    f"{s['es']['mean']:.6f}",
                    f"{s['rel_es']['mean']:.6f}",
                )
            )
        lines += [
            "",
            "各差值均为前项减后项。区间以场为配对单位。带星号的三个主比较使用 98.33% 区间，其他为 95%。相对变化以第二项的平均值为分母。",
            "",
        ]
        lines += header(
            "方法之差", "指标", "211", "212", "213", "均值", "区间", "相对变化"
        )
        for comp, block in y["contrasts"].items():
            a, b = comp.split("_minus_")
            for key, scale, label in [
                (metric, mul, "MSE"),
                ("es", 1, "原始 ES"),
                ("rel_es", 1, "相对 ES"),
            ]:
                item = block[key]
                ci = item.get("bonferroni", item["ci"])
                if "bonferroni" in item:
                    label += "*"
                lines.append(
                    row(
                        LABELS[a] + " − " + LABELS[b],
                        label,
                        *[
                            f"{v * scale:+.6f}"
                            for v in item["per_seed"] + [item["diff"]]
                        ],
                        f"[{ci[0] * scale:+.6f}, {ci[1] * scale:+.6f}]",
                        f"{item['percent']:+.3f}%",
                    )
                )
        lines.append("")
    lines += ["## H.1 三组训练侧尺度", ""]
    lines += header("种子", "独立高斯", "FM 偏差", "同均值高斯")
    for v in stats["scales"]:
        lines.append(
            row(v["seed"], *[f"{v[k]:.6f}" for k in ["scaled", "expanded", "centered"]])
        )
    lines += [
        "",
        "## H.1 原始 ES 在各半测试集上的结果",
        "",
        "所有区间均以同一子集内对应场为单位。",
        "",
    ]
    lines += header("对照", "前 500 场差值", "95% 区间", "后 500 场差值", "95% 区间")
    for comp in stats["h1"]["contrasts"]:
        a, b = comp.split("_minus_")
        values = []
        for key in ("h1_first", "h1_second"):
            s = stats[key]["contrasts"][comp]["es"]
            values.extend(
                [f"{s['diff']:+.4f}", f"[{s['ci'][0]:+.4f}, {s['ci'][1]:+.4f}]"]
            )
        lines.append(row(LABELS[a] + " − " + LABELS[b], *values))
    lines += [
        "",
        "## 观测残差",
        "",
        "下表列所有求解和交付输出中最差的单个观测误差。Burgers 取双精度解码场，Darcy 另检查转换为单精度系数后的交付值。",
        "",
    ]
    lines += header("试验", "求解或双精度解码", "交付值", "交付失败数")
    for k, title in [
        ("mlp", "Burgers MLP"),
        ("sdit", "Burgers 小 DiT"),
        ("darcy", "Darcy DiT"),
        ("h1", "H.1 与放大对照"),
    ]:
        rows = list(stats[k]["means"].values())
        lines.append(
            row(
                title,
                f"{max(s.get('solve_max', s['worst']) for s in rows):.3e}",
                f"{max(s['worst'] for s in rows):.3e}",
                sum(s["failures"] for s in rows),
            )
        )
    (ROOT / "tables.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
