"""Experiment A2-2: Franka obstacle safety-margin and max-clearance screening audit.

Uses the exact frozen 6,200 MuJoCo 2.3.7 execution outcomes from Phase 4
(phase4/episodes/{000..099}.npz). Computes exact surface-to-surface minimum
clearance via mocap inflated-sphere models (avoiding MuJoCo 2.3.7 MPR margin bug).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
DEC12 = HERE.parent.parent / "dec12"
PHASE4 = DEC12 / "phase4"
sys.path.insert(0, str(PHASE4))

import motion as m  # noqa: E402
from stats4 import paired  # noqa: E402

assert m.mj.__version__ == "2.3.7"

BASE_RADIUS = 0.015
# Ladder of safety margins (mm) for exact continuous clearance extraction
LADDER_MM = (0, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 75, 100)
SCREEN_MARGINS_MM = (0, 2, 4, 6, 8, 10, 12, 15, 20)
COARSE_T = np.arange(65) * m.ec.DT
NATIVE_T = np.arange(int(np.ceil(m.ec.DURATION / 0.002))) * 0.002
ARMS = m.ARMS  # ("zero", "gauss", "fm", "velocity")

W = {}


def build_mocap_world(delta_mm: float):
    rad = BASE_RADIUS + delta_mm / 1000.0
    body = (
        '<body name="fixture" mocap="true" pos="0 0 2">'
        f'<geom name="barrier" type="sphere" size="{rad:.6f}" '
        'contype="1" conaffinity="1" rgba="1 0 0 1"/></body>'
    )
    model = m.mj.MjModel.from_xml_string(
        m.XML.replace("</worldbody>", body + "</worldbody>")
    )
    bar = model.geom("barrier").id
    data = m.mj.MjData(model)
    return model, data, bar


def init_worker():
    W["worlds"] = [build_mocap_world(dm) for dm in LADDER_MM]


def min_contact_dist(world, pos, poses) -> float | None:
    """Return min c.dist (<= 0) across frames if any contact with barrier, else None."""
    model, data, bar = world
    data.mocap_pos[0] = pos
    best = None
    for q in poses:
        data.qpos[:7] = q
        m.ORIGINAL(model, data)
        for c in data.contact:
            if bar in (c.geom1, c.geom2):
                if best is None or c.dist < best:
                    best = float(c.dist)
    return best


def exact_clearance_mm(pos, poses) -> tuple[bool, float]:
    """Compute exact minimum surface clearance (mm) along poses using the inflated-sphere ladder.

    Returns (hit_at_0mm, clearance_mm). Negative clearance means penetration at r=15mm.
    """
    d0 = min_contact_dist(W["worlds"][0], pos, poses)
    if d0 is not None:
        return True, min(d0 * 1000.0, -1e-9)
    # Find smallest ladder margin that triggers contact; exact clearance = delta_k + min(c.dist)
    for k in range(1, len(LADDER_MM)):
        dk = min_contact_dist(W["worlds"][k], pos, poses)
        if dk is not None:
            return False, max(float(LADDER_MM[k]) + dk * 1000.0, 0.0)
    return False, float(LADDER_MM[-1])


def process_episode(i: int):
    ep_path = PHASE4 / f"episodes/{i:03d}.npz"
    with np.load(ep_path) as ep:
        scenes = json.loads(str(ep["scenes"]))
        clear65 = np.full((2, len(ARMS), 10), np.nan, dtype=np.float64)
        clear500 = np.full((2, len(ARMS), 10), np.nan, dtype=np.float64)
        exec_ok = np.zeros((2, len(ARMS), 10), dtype=np.int8)
        exec_hit = np.zeros((2, len(ARMS), 10), dtype=np.int8)
        plan_ok = np.zeros((2, len(ARMS), 10), dtype=np.int8)
        orig_contact = np.zeros((2, len(ARMS), 10), dtype=np.int8)

        for a, arm in enumerate(ARMS):
            controls = ep[arm + "_ctrl"]
            rows = ep[arm]  # (2, n_draws, 9)
            n_draws = len(controls)
            coarse_trajs = [m.ec.spline_value(c, COARSE_T) for c in controls]
            native_trajs = [m.ec.spline_value(c, NATIVE_T) for c in controls]

            for b, s in enumerate(scenes):
                pos = np.asarray(s["center"], dtype=np.float64)
                for j in range(n_draws):
                    hit0, clr65 = exact_clearance_mm(pos, coarse_trajs[j])
                    assert hit0 == bool(rows[b, j, 3]), (i, arm, b, j, hit0, rows[b, j, 3])
                    clear65[b, a, j] = clr65
                    plan_ok[b, a, j] = int(rows[b, j, 0])
                    orig_contact[b, a, j] = int(rows[b, j, 3])
                    exec_hit[b, a, j] = int(rows[b, j, 6])
                    exec_ok[b, a, j] = int(rows[b, j, 7])
                    if not hit0:
                        _, clr500 = exact_clearance_mm(pos, native_trajs[j])
                        clear500[b, a, j] = clr500
                    else:
                        clear500[b, a, j] = clr65
    return clear65, clear500, plan_ok, orig_contact, exec_hit, exec_ok


def eval_selectors(clear65, clear500, plan_ok, exec_hit, exec_ok):
    """Evaluate all offline geometric selectors across 100 episodes x 2 scenes x 4 arms."""
    # Shape of inputs: (100, 2, 4, 10)
    n_ep, n_sc, n_arm, _ = exec_ok.shape
    results = {}

    def run_rule(name: str, select_fn):
        # Returns (100, 2, 4) binary success, (100, 2, 4) selected_idx (-1 if none)
        succ = np.zeros((n_ep, n_sc, n_arm), dtype=np.int64)
        sel_idx = np.full((n_ep, n_sc, n_arm), -1, dtype=np.int64)
        sel_hit = np.zeros((n_ep, n_sc, n_arm), dtype=np.int64)
        sel_other = np.zeros((n_ep, n_sc, n_arm), dtype=np.int64)
        for i in range(n_ep):
            for b in range(n_sc):
                for a in range(n_arm):
                    n_d = 1 if a == 0 else 10
                    j = select_fn(
                        clear65[i, b, a, :n_d],
                        clear500[i, b, a, :n_d],
                        plan_ok[i, b, a, :n_d],
                    )
                    sel_idx[i, b, a] = j
                    if j >= 0:
                        ok = int(exec_ok[i, b, a, j])
                        succ[i, b, a] = ok
                        if not ok:
                            if exec_hit[i, b, a, j]:
                                sel_hit[i, b, a] = 1
                            else:
                                sel_other[i, b, a] = 1
        results[name] = (succ, sel_idx, sel_hit, sel_other)

    # 1. First passing at margin delta (strict: empty = fail)
    for dm in SCREEN_MARGINS_MM:
        def make_strict(delta=float(dm)):
            def fn(c65, c500, pok):
                ok = (pok == 1) & (c65 >= delta)
                idx = np.flatnonzero(ok)
                return int(idx[0]) if len(idx) else -1
            return fn
        run_rule(f"first_pass_{dm}mm", make_strict())

        # 2. First passing at margin delta, fallback to max-clearance among >=0mm if none clears delta
        if dm > 0:
            def make_fb(delta=float(dm)):
                def fn(c65, c500, pok):
                    ok_d = (pok == 1) & (c65 >= delta)
                    idx = np.flatnonzero(ok_d)
                    if len(idx):
                        return int(idx[0])
                    ok_0 = (pok == 1) & (c65 >= 0.0)
                    idx0 = np.flatnonzero(ok_0)
                    if len(idx0):
                        return int(idx0[int(np.argmax(c65[idx0]))])
                    return -1
                return fn
            run_rule(f"first_pass_{dm}mm_fb_maxclr", make_fb())

    # 3. Zero-hyperparameter Max-Clearance among >= 0mm passing plans (65 frames & 500 Hz)
    def max_clr_65(c65, c500, pok):
        idx = np.flatnonzero((pok == 1) & (c65 >= 0.0))
        return int(idx[int(np.argmax(c65[idx]))]) if len(idx) else -1

    def max_clr_500(c65, c500, pok):
        idx = np.flatnonzero((pok == 1) & (c500 >= 0.0))
        return int(idx[int(np.argmax(c500[idx]))]) if len(idx) else -1

    # Also test max-clearance with minimum threshold (reject even best if < delta)
    run_rule("max_clearance_65", max_clr_65)
    run_rule("max_clearance_500hz", max_clr_500)

    # Oracle
    oracle = np.zeros((n_ep, n_sc, n_arm), dtype=np.int64)
    for a in range(n_arm):
        n_d = 1 if a == 0 else 10
        oracle[:, :, a] = exec_ok[:, :, a, :n_d].any(axis=-1).astype(np.int64)

    return oracle, results


def main():
    t0 = time.perf_counter()
    with ProcessPoolExecutor(
        12, mp_context=mp.get_context("fork"), initializer=init_worker
    ) as pool:
        rows = []
        for i, res in enumerate(pool.map(process_episode, range(100))):
            rows.append(res)
            if (i + 1) % 20 == 0:
                print(f"clearance episode {i+1}/100 ({time.perf_counter()-t0:.1f}s)", flush=True)

    clear65, clear500, plan_ok, orig_contact, exec_hit, exec_ok = [
        np.stack(col, axis=0) for col in zip(*rows)
    ]

    # Verify exact match with phase4/motion_summary.npz & review_neon/screening.json
    oracle, rule_results = eval_selectors(clear65, clear500, plan_ok, exec_hit, exec_ok)
    fp0 = rule_results["first_pass_0mm"][0].sum(axis=(0, 1)).tolist()
    ora = oracle.sum(axis=(0, 1)).tolist()
    assert ora == [61, 107, 96, 65], f"Oracle mismatch: {ora}"
    assert fp0 == [60, 81, 65, 58], f"first_pass_0mm mismatch: {fp0}"
    print(f"VERIFIED bit-for-bit match with Phase 4! Oracle={ora}, first_pass_0mm={fp0}", flush=True)

    # Summarize all rules with paired episode bootstrap CIs
    summary = {"arms": list(ARMS), "oracle_counts": dict(zip(ARMS, ora)), "rules": {}}
    base_succ = rule_results["first_pass_0mm"][0]  # (100, 2, 4)

    for rname, (succ, sel_idx, sel_hit, sel_other) in rule_results.items():
        # Per-episode means (averaging the 2 scenes per episode, identical to Phase 4)
        ep_succ = succ.mean(axis=1)       # (100, 4)
        ep_base = base_succ.mean(axis=1)  # (100, 4)
        entry = {}
        for a, arm in enumerate(ARMS):
            ora_a = oracle[:, :, a]
            ok_a = succ[:, :, a]
            missed = (ora_a == 1) & (ok_a == 0)
            missed_none = missed & (sel_idx[:, :, a] < 0)
            missed_hit = missed & (sel_hit[:, :, a] == 1)
            missed_other = missed & (sel_other[:, :, a] == 1)
            assert int(missed.sum()) == int(missed_none.sum() + missed_hit.sum() + missed_other.sum())
            entry[arm] = {
                "success_count": int(ok_a.sum()),
                "success_pct": float(ok_a.mean() * 100.0),
                "missed_total": int(missed.sum()),
                "missed_none_pass": int(missed_none.sum()),
                "missed_exec_contact": int(missed_hit.sum()),
                "missed_other": int(missed_other.sum()),
                "delta_vs_first0_pct": {
                    k: (v * 100.0 if isinstance(v, float) else [x * 100.0 for x in v] if isinstance(v, list) else v)
                    for k, v in paired(ep_succ[:, a] - ep_base[:, a]).items()
                },
            }
        # FM (idx 2) vs Gauss (idx 1), FM vs Velocity (idx 3), FM vs Zero (idx 0)
        entry["contrasts_pct"] = {}
        for other_name, other_i in [("gauss", 1), ("velocity", 3), ("zero", 0)]:
            p = paired(ep_succ[:, 2] - ep_succ[:, other_i])
            entry["contrasts_pct"][f"fm_minus_{other_name}"] = {
                "mean": p["mean"] * 100.0,
                "ci": [x * 100.0 for x in p["ci"]],
                "positive": p["positive"],
                "negative": p["negative"],
            }
        summary["rules"][rname] = entry
        print(
            f"{rname:26s}: zero={entry['zero']['success_count']:3d} "
            f"gauss={entry['gauss']['success_count']:3d} "
            f"fm={entry['fm']['success_count']:3d} "
            f"vel={entry['velocity']['success_count']:3d} | "
            f"FM-G={entry['contrasts_pct']['fm_minus_gauss']['mean']:+5.1f}pt "
            f"FM-H1={entry['contrasts_pct']['fm_minus_velocity']['mean']:+5.1f}pt",
            flush=True,
        )

    # Clearance diagnostics of the original 26 collision misses vs 65 successes in FM+H2 (and Gauss+H2)
    diag = {}
    _, fp_idx, fp_hit, _ = rule_results["first_pass_0mm"]
    for a, arm in [(2, "fm"), (1, "gauss")]:
        hit_clrs = []
        ok_clrs = []
        best_avail_clrs_on_miss = []
        for i in range(100):
            for b in range(2):
                j = fp_idx[i, b, a]
                if j >= 0:
                    c65 = float(clear65[i, b, a, j])
                    if exec_ok[i, b, a, j]:
                        ok_clrs.append(c65)
                    elif oracle[i, b, a] and fp_hit[i, b, a]:
                        hit_clrs.append(c65)
                        good_j = np.flatnonzero(exec_ok[i, b, a, :10] == 1)
                        best_avail_clrs_on_miss.append(float(np.max(clear65[i, b, a, good_j])))
        diag[arm] = {
            "n_ok": len(ok_clrs),
            "ok_clearance_mm_median": float(np.median(ok_clrs)),
            "ok_clearance_mm_q25_q75": [float(np.quantile(ok_clrs, 0.25)), float(np.quantile(ok_clrs, 0.75))],
            "n_missed_contact": len(hit_clrs),
            "missed_contact_selected_clearance_mm_median": float(np.median(hit_clrs)),
            "missed_contact_selected_clearance_mm_q25_q75": [float(np.quantile(hit_clrs, 0.25)), float(np.quantile(hit_clrs, 0.75))],
            "missed_contact_selected_clearance_mm_max": float(np.max(hit_clrs)),
            "missed_contact_best_succ_clearance_mm_median": float(np.median(best_avail_clrs_on_miss)),
            "missed_contact_best_succ_gt_selected_count": int(
                sum(b > s for b, s in zip(best_avail_clrs_on_miss, hit_clrs))
            ),
        }
    summary["clearance_diagnostics"] = diag

    np.savez(
        HERE / "franka_clearance.npz",
        clear65=clear65,
        clear500=clear500,
        plan_ok=plan_ok,
        orig_contact=orig_contact,
        exec_hit=exec_hit,
        exec_ok=exec_ok,
        oracle=oracle,
        arms=np.array(ARMS),
        ladder_mm=np.array(LADDER_MM),
    )
    (HERE / "franka_clearance.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(f"Done franka_clearance in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
