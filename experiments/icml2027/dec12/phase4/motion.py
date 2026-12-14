"""Franka full-arm obstacle stress test. Preserve all attempted plans."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import subprocess
from time import perf_counter
import multiprocessing as mp

import numpy as np
from motstats import aggregate, ARMS

HERE = Path(__file__).resolve().parent
from franka_paths import FULL as S, HERE as FRANKA_CODE, scene_xml
import mujoco as mj  # noqa: E402
import eval_common as ec  # noqa: E402
import project_smooth as h2  # noqa: E402
import evaluation as ev  # noqa: E402

assert mj.__version__ == "2.3.7"
assert all(Path(mod.__file__).resolve().parent == FRANKA_CODE for mod in (ec, h2, ev))
ORIGINAL = mj.mj_forward
XML = scene_xml()
G = {}


def make_world(pos=None):
    if pos is None:
        body = '<body name="fixture" mocap="true" pos="0 0 2">'
    else:
        body = '<body name="fixture" pos="' + " ".join(map(str, pos)) + '">'
    body += '<geom name="barrier" type="sphere" size=".015" contype="1" conaffinity="1" rgba="1 0 0 1"/></body>'
    model = mj.MjModel.from_xml_string(
        XML.replace("</worldbody>", body + "</worldbody>")
    )
    assert model.nu == 7 and model.opt.timestep == 0.002
    return (
        model,
        model.geom("barrier").id,
        model.site("ee_site").id,
        model.body("panda_link4").id,
    )


def init():
    with np.load("proposals.npz") as source:
        G["prior"] = {k: source[k] for k in source.files}
    G["data"] = ec.load_pose_dataset(S / "data/pose_dataset_eval.npz", False)
    G["solver"] = [h2.BoundedSmoothSolver(), h2.BoundedSmoothSolver(derivative_order=1)]
    G["scene"] = ec.load_scene()
    G["probe"] = make_world()


def blocked(d, barrier):
    for contact in d.contact:
        if barrier in (contact.geom1, contact.geom2):
            return True
    return False


def layouts(i, clip, q, p, r):
    model, barrier, site, _ = G["probe"]
    hand = {
        g
        for g, b in enumerate(model.geom_bodyid)
        if model.body(int(b)).name.startswith(
            (
                "panda_hand",
                "panda_leftfinger",
                "panda_rightfinger",
                "finger_joint1_tip",
                "finger_joint2_tip",
            )
        )
    }
    assert len(hand) >= 8 and model.nmocap == 1
    d = mj.MjData(model)
    d.qpos[:7] = q
    ORIGINAL(model, d)
    p0 = d.site_xpos[site].copy()
    r0 = d.site_xmat[site].reshape(3, 3).copy()
    nodes = np.vstack([p0, p])
    segments = np.diff(nodes, axis=0)
    longest = int(np.linalg.norm(segments, axis=1).argmax())
    axis = segments[longest] / np.linalg.norm(segments[longest])
    rng = np.random.default_rng(4211000 + clip)
    scenes = []
    for scene in range(2):
        for j in range(5000):
            mid = nodes[longest] + rng.uniform(0.35, 0.65) * segments[longest]
            v = rng.normal(size=3)
            v -= axis * (axis @ v)
            pos = mid + v / np.linalg.norm(v) * rng.uniform(0, 0.05 * (1 + j // 100))
            if pos[2] < 0.016 or np.linalg.norm(nodes - pos, axis=1).min() < 0.025:
                continue
            d.mocap_pos[0] = pos
            ORIGINAL(model, d)
            if blocked(d, barrier):
                continue
            # Move the sphere into each anchor's local gripper frame, expressed
            # in the initial pose. Check only rigid hand/finger geometry here.
            for pt, rt in zip(p, r):
                d.mocap_pos[0] = p0 + r0 @ rt.T @ (pos - pt)
                ORIGINAL(model, d)
                if any(
                    (barrier == c.geom1 and c.geom2 in hand)
                    or (barrier == c.geom2 and c.geom1 in hand)
                    for c in d.contact
                ):
                    break
            else:
                scenes.append(
                    dict(
                        clip=clip,
                        scene=scene,
                        center=pos.tolist(),
                        attempt=j + 1,
                        longest=longest,
                    )
                )
                break
        else:
            raise ValueError((i, "no admissible geometry"))
    return scenes


def simulate(world, record, plan):
    model, bar, site, link = world
    tick = hits = 0

    def observe(m, d):
        nonlocal tick, hits
        ORIGINAL(m, d)
        if m is model:
            tick += 1
            hits += int(blocked(d, bar))

    # The source rollout calls mj_forward at initialization and every tick,
    # including the final state. One episode per worker process.
    mj.mj_forward = observe
    try:
        res = ev.physics_clip(plan, 0, record, model, site, link)
    finally:
        mj.mj_forward = ORIGINAL
    assert tick >= 2135 and res["available"] and not res["trajectory_mismatch"], (
        tick,
        res,
    )
    return res["exec_ok"], bool(hits), tick


def episode(i):
    out = Path(f"episodes/{i:03d}.npz")
    if out.exists():
        return i
    pr = G["prior"]
    clip = int(pr["clips"][i])
    data = {
        k: G["data"][k][clip : clip + 1]
        for k in ("q_test", "p_test", "R_test", "episode_test")
    }
    q = data["q_test"][0, 0]
    p = data["p_test"][0, ec.POS]
    r = data["R_test"][0, ec.POS]
    assert pr["episodes"][i] == data["episode_test"][0]
    scenes = layouts(i, clip, q, p, r)
    worlds = [make_world(s["center"]) for s in scenes]
    for model, bar, site, link in worlds:
        d = mj.MjData(model)
        d.qpos[:7] = q
        ORIGINAL(model, d)
        assert not blocked(d, bar)
    result = dict(
        ep=pr["episodes"][i],
        clip=clip,
        scenes=json.dumps(scenes),
        gen=pr["seconds"][i, [0, 1, 2, 2]],
    )
    for arm in np.random.default_rng(i + 4211).permutation(ARMS):
        is_v = arm == "velocity"
        solver = G["solver"][int(is_v)]
        priors = pr["fm" if is_v else arm][i]
        rows = np.zeros((2, len(priors), 9))
        paths = np.zeros((len(priors), 60, 3))
        controls = []
        for j, proposal in enumerate(priors):
            t = perf_counter()
            ans = solver.solve(proposal, q, p, r, 15.202306579 if is_v else 0.1)
            traj = ans["q_out"]
            pos, rot, _ = ec.fk_full(traj, *G["scene"])
            ok = bool(
                ans["ok"]
                and np.linalg.norm(pos[ec.POS] - p, axis=1).max() <= 1e-6
                and ec.rotation_error(rot[ec.POS], r).max() <= 1e-6
                and not ev.joint_limit_violations(
                    traj, ec.physical_joint_limits(G["scene"][0])
                )
            )
            elapsed = perf_counter() - t
            rows[:, j, :3] = [ok, ans["fallback_used"], elapsed]
            controls.append(ans["c_out"])
            if not ok:
                continue
            paths[j] = pos[ev.EVAL_MASK]
            plan = dict(controls=ans["c_out"][None, None], q=traj[None, None])
            for b, w in enumerate(worlds):
                t = perf_counter()
                d = mj.MjData(w[0])
                contact = False
                for frame in traj:
                    d.qpos[:7] = frame
                    ORIGINAL(w[0], d)
                    if blocked(d, w[1]):
                        contact = True
                        break
                screen = perf_counter() - t
                passed, hit, ticks = simulate(w, data, plan)
                rows[b, j, 3:] = [
                    contact,
                    screen,
                    passed,
                    hit,
                    passed and not hit,
                    ticks,
                ]
        result[arm] = rows
        result[arm + "_ctrl"] = np.stack(controls)
        result[arm + "_dist"] = np.sqrt(
            np.square(paths[:, None] - paths[None, :]).sum(-1).mean(-1)
        )
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, **result)
    tmp.replace(out)
    return i


if __name__ == "__main__":
    Path("episodes").mkdir(exist_ok=True)
    print("MuJoCo", mj.__version__, flush=True)
    if not Path("proposals.npz").exists():
        subprocess.run([sys.executable, "-u", "proposals.py"], check=True)
    with ProcessPoolExecutor(
        16, mp_context=mp.get_context("fork"), initializer=init
    ) as ex:
        for i in ex.map(episode, range(100)):
            if i % 10 == 0:
                print("episode", i, flush=True)
    aggregate()
