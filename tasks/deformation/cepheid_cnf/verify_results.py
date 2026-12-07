"""Acceptance gate verifier for handle deformation evaluation outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path


def _sha256_raw(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_text_lf(path: Path) -> str:
    """Line-ending-normalized SHA-256 for text files."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify_run(run_dir: Path) -> list[str]:
    errors: list[str] = []
    manifest_path = run_dir / "manifest.json"
    results_path = run_dir / "results.json"
    if not manifest_path.is_file() or not results_path.is_file():
        return [f"Missing manifest.json or results.json in {run_dir}"]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if _sha256_text_lf(results_path) != manifest.get("results_sha256"):
        errors.append("results.json SHA-256 mismatch against manifest.json")

    cache_dir = run_dir / "tier1_samples"
    npz_hashes = manifest.get("tier1_npz_hashes", {})
    expected_npzs = {p.name for p in cache_dir.glob("*.npz")}
    if len(npz_hashes) != 3 or set(npz_hashes.keys()) != expected_npzs:
        errors.append(
            f"tier1_npz_hashes completeness failed: manifest={sorted(npz_hashes.keys())}, "
            f"disk={sorted(expected_npzs)}"
        )
    for name, expected in npz_hashes.items():
        p = cache_dir / name
        if not p.is_file():
            errors.append(f"Missing Tier-1 NPZ: {name}")
        elif _sha256_raw(p) != expected:
            errors.append(f"SHA-256 mismatch for Tier-1 NPZ: {name}")

    mod_dir = Path(__file__).resolve().parent
    code_hashes = manifest.get("code_hashes", {})
    expected_py = {p.name for p in mod_dir.glob("*.py")}
    if len(code_hashes) < 8 or set(code_hashes.keys()) != expected_py:
        errors.append(
            f"code_hashes completeness failed: manifest={sorted(code_hashes.keys())}, "
            f"disk={sorted(expected_py)}"
        )
    for name, expected in code_hashes.items():
        p = mod_dir / name
        if not p.is_file():
            errors.append(f"Missing code file listed in manifest: {name}")
        elif _sha256_text_lf(p) != expected:
            errors.append(f"SHA-256 mismatch for code file: {name}")

    data = json.loads(results_path.read_text(encoding="utf-8"))
    conds = data.get("conditions", [])
    if len(conds) != 16:
        errors.append(f"Expected 16 Regime 1 conditions (8 identities x 2), got {len(conds)}")

    cnf_arms = ("CNF-Gauss", "CNF-Mat52", "CNF-Biharm")
    for c in conds:
        ident = c["identity"]
        amp = c["amplitude_label"]
        for arm in cnf_arms:
            m = c["regime1"]["arms"][arm]
            if m["handle_max_err"] > 1e-5:
                errors.append(
                    f"{ident}/{amp}/{arm} handle_max_err={m['handle_max_err']:.3e} > 1e-5"
                )
            if m["handle_pass_count"] != m["n_samples"]:
                errors.append(f"{ident}/{amp}/{arm} pass={m['handle_pass_count']}/{m['n_samples']}")
            if m["degen_total"] != 0:
                errors.append(f"{ident}/{amp}/{arm} has {m['degen_total']} degenerate faces")
            if m["valid_pair_count"] <= 0 or m["valid_pair_rmse_med"] <= 1e-5:
                errors.append(
                    f"{ident}/{amp}/{arm} lacks valid diversity "
                    f"(pairs={m['valid_pair_count']}, rmse={m['valid_pair_rmse_med']:.3e})"
                )

    r2_list = data.get("regime2_tier1_large", [])
    if len(r2_list) != 3:
        errors.append(f"Expected 3 Regime 2 Tier-1 conditions, got {len(r2_list)}")
    for r2 in r2_list:
        ident = r2["identity"]
        r2a = r2["regime2a_interactive_edit"]
        required_r2a = (
            "Raw(15h)",
            "Clamp-Final(20h)",
            "CNF-Gauss(20h)",
            "CNF-Mat52(20h)",
            "CNF-Biharm(20h)",
            "Rerun-Clamp-Path(20h)",
        )
        for arm in required_r2a:
            if arm not in r2a:
                errors.append(f"Regime 2a {ident} missing required arm: {arm}")
            else:
                et = r2a[arm].get("edit_time_sec")
                if (
                    isinstance(et, bool)
                    or not isinstance(et, (int, float))
                    or not math.isfinite(et)
                    or et < 0.0
                ):
                    errors.append(f"Regime 2a {ident}/{arm} invalid edit_time_sec={et!r}")
        if "Rerun-Clamp-Path(20h)" in r2a:
            rr = r2a["Rerun-Clamp-Path(20h)"]
            rt = rr.get("rerun_time_sec")
            valid_rt = (
                not isinstance(rt, bool)
                and isinstance(rt, (int, float))
                and math.isfinite(rt)
                and rt > 0.0
            )
            if rr["handle_max_err"] > 1e-5 or not valid_rt:
                errors.append(f"Regime 2a {ident} invalid Rerun-Clamp-Path(20h) entry")
        b20 = r2a["CNF-Biharm(20h)"]
        if b20["handle_max_err"] > 1e-5:
            errors.append(
                f"Regime 2a {ident} CNF-Biharm(20h) handle_max_err={b20['handle_max_err']}"
            )
        bary_e = r2["regime2b_continuous_barycentric"]["cnf_biharm_max_err"]
        if bary_e > 1e-10:
            errors.append(f"Regime 2b {ident} barycentric err={bary_e:.3e} > 1e-10")
        jac_v = r2["regime2b_local_jacobian"]["cnf_matern52_val_max_err"]
        jac_d = r2["regime2b_local_jacobian"]["cnf_matern52_jac_max_err"]
        if jac_v > 1e-10 or jac_d > 1e-10:
            errors.append(f"Regime 2b {ident} jacobian err=({jac_v:.3e}, {jac_d:.3e}) > 1e-10")

    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Handle Deformation final matrix outputs.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs/final_matrix",
    )
    args = parser.parse_args()
    errors = verify_run(args.run_dir)
    if errors:
        print("VERIFICATION FAILED:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)
    print(
        f"VERIFICATION PASSED: {args.run_dir} (16 Regime-1 + 3 Regime-2 conditions, all gates OK)"
    )


if __name__ == "__main__":
    main()
