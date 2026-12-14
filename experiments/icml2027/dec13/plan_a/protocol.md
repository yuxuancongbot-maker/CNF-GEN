# Plan A Diagnostic Protocol (No Retraining)

Date: 2026-12-13
Directory: `cyx/runs/dec13/plan_a/`
Principle: Zero model retraining; strict reuse of frozen checkpoints, bases, proposals, and Phase 4/5 records; full end-to-end execution via OpenCode (`<= 1` GPU + CPU).

## Experiment A1: Burgers Physics Residual, Spread Attribution, and Unbiased ES (`burgers_audit.py`)

- **Models & Data**: Frozen Sobolev MLP checkpoints and bases for all 3 seeds (`211, 212, 213`), 1,000 test fields (`9000..9999`), 20 draws/field, initial noise seed offset `872000`, 50 Euler steps (identical to Phase 5 `h1` / `spread`).
- **Arms evaluated**:
  1. `noproj`: 50-step Euler FM without projection (quantifies raw generator spread before any projection).
  2. `terminal_qr`: 50-step Euler FM + single endpoint FP64 QR projection.
  3. `stepwise_qr`: 50-step Euler FM + per-step FP64 QR projection (51 solves).
  4. `eci_m1`: 50-step ECI-M1 (51 solves).
  5. `fm_mean`: Ensemble mean of `stepwise_qr` (`alpha = 0`).
  6. `rescaled_stepwise_biased`: `m + alpha_b * (x_i - m)` using frozen Phase 5 biased-ES training scale `alpha_b` (`8000..8999`).
  7. `rescaled_stepwise_unbiased`: `m + alpha_u * (x_i - m)` using unbiased U-statistic ES training scale `alpha_u` (`8000..8999`, `S/(S-1)` pair factor).
  8. `scaled_gaussian_biased` / `scaled_gaussian_unbiased`: Standalone projected training mean + nullspace Gaussian (`beta_b`, `beta_u`).
  9. `fm_mean_gaussian_biased` / `fm_mean_gaussian_unbiased`: `stepwise_qr` sample mean + centered nullspace Gaussian (`gamma_b`, `gamma_u`).
  10. **Alpha sweep on `stepwise_qr`**: `alpha in {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, alpha_b, alpha_u}` to trace the full `(Unobserved MSE, Unbiased/Biased ES, Canonical PDE Residual)` trade-off curve.
  11. **Ground truth reference**: Canonical PDEBench finite-difference residual on `y[9000..9999]`.
- **Metrics (FP64)**:
  - Unobserved Relative MSE, Mean MSE, Variance, Truth distance, Half-pair distance (biased & unbiased), Raw ES (biased & unbiased), Relative ES (biased & unbiased), Max absolute anchor residual & failure count (`> 1e-6`, except `noproj`).
  - **Canonical PDEBench Burgers squared residual**: `mean((u_t + d_x(u^2/2) - (nu/pi) u_xx)^2)` on interior time `t in [1, 199]`, `dt = 0.01`, periodic centered `dx = 1/1024`, `nu = 0.01` (both full interior and off-anchor interior), plus legacy Burgers squared residual.
- **Verification checks**:
  - Cross-check `stepwise_qr`, `terminal_qr`, `eci_m1`, `rescaled_stepwise_biased`, `scaled_gaussian_biased`, `fm_mean_gaussian_biased` against `phase5/{seed}/h1.npz` and `spread.npz` (`rtol=1e-7`).
  - Zero anchor failures (`<= 1e-6`) across all constrained arms.

## Experiment A2-1: Franka H1 vs H2 Pareto Frontier Sweep (`franka_pareto.py`)

- **Data & Simulator**: Saved raw FM proposals (`raw_fm_seed211.npz`, 331 test clips x 10 draws = 3,310 plans; 100 fixed physics episodes x 10 draws = 1,000 MuJoCo 2.3.7 rollouts per arm).
- **Spectral analysis**: Eigenvalue spectra of `D1^T Q D1` and `D2^T Q D2` on the 23 free spline controls, verifying how trace matching amplifies low-frequency `H1` penalties.
- **Sweep grid (seed 211)**:
  - `euclidean` (`lam = 0`, verified against `euclidean_seed211.npz`: `153/1000`)
  - `H2` (acceleration): `lam2 in {0.005, 0.01, 0.03, 0.10, 0.30, 1.00}` (`0.10` verified against `smooth_seed211.npz`: `882/1000`)
  - `H1` (velocity): `lam1 in {0.10, 0.30, 0.60, 1.00, 2.00, 4.00, 8.00, 15.202306579, 30.0}` (`0.10` verified `435/1000`, `15.2023` verified `891/1000`)
- **Multi-seed confirmation**: Pick the smallest `lam1*` whose seed-211 execution rate reaches within 2 percentage points of `H2(0.10)` (or highest execution rate if none does), and evaluate `H1(lam1*)` vs `H2(0.10)` on seeds `212` and `213`.
- **Metrics**: Plan feasibility (`ok/3310`, fallbacks), non-anchor RMSE (rad), MuJoCo 2.3.7 execution success (`/1000` and 1st-draw `/100`), torque saturation rate, all-draw EE & elbow RMS spread (mm), passing-draw EE & elbow RMS spread (mm), and jointly-successful paired EE & elbow RMS spread vs `H2(0.10)` with 95% paired episode bootstrap CIs (10,000 resamples, seed 2027).

## Experiment A2-2: Franka Obstacle Safety-Margin & Max-Clearance Screening (`franka_clearance.py`)

- **Data**: Exact frozen 6,200 MuJoCo 2.3.7 execution outcomes from `phase4/episodes/{000..099}.npz` (200 synthetic obstacle scenes, 4 arms: `zero`, `gauss`, `fm`, `velocity`).
- **Exact clearance computation**: Prebuilt MuJoCo 2.3.7 `mocap="true"` inflated-sphere models (`r = 0.015 + delta`) across ladder `delta in {0, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 75, 100} mm` (avoiding MuJoCo 2.3.7's `margin` MPR bug). Compute exact continuous minimum surface clearance (mm) at 65 planned frames for every plan and at 500 Hz command times for every 0 mm passing plan.
- **Verification check**: Assert 100% bit-for-bit reproduction of `phase4`'s original `0 mm` collision flags across all 6,200 plan-scene pairs and exact reproduction of `first_pass_0mm` successes (`60, 81, 65, 58` / 200).
- **Selectors evaluated (purely offline on planned geometry)**:
  - `first_pass_delta` (strict empty=fail, and with `max_clearance` fallback) for `delta in {0, 2, 4, 6, 8, 10, 12, 15, 20} mm`.
  - `max_clearance_65`: Among plans passing 0 mm at 65 frames, select the candidate with maximum minimum planned clearance (zero tunable margin hyperparameter).
  - `max_clearance_500hz`: Same using 500 Hz planned minimum clearance.
  - Clearance diagnostics of execution-contact misses vs successes + paired 95% episode bootstrap CIs.
