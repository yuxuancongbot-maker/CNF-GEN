#!/usr/bin/env python3
import json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = '/home/gcp-vm-new/workspace/cvpr2027/.tools/hardflow-d3il-20261201/.venv/bin/python'
PRED = ROOT / 'predictions'
RES = ROOT / 'results'
LOG = ROOT / 'logs'
PRED.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
LOG.mkdir(exist_ok=True)

ENV = os.environ.copy()
ENV['OMP_NUM_THREADS'] = '1'
ENV['MKL_NUM_THREADS'] = '1'
ENV['OPENBLAS_NUM_THREADS'] = '1'
ENV['NUMEXPR_NUM_THREADS'] = '1'

WORKERS = 6
LAMBDA_READY = LOG / 'lambda_metric_ready.txt'
LAMBDA_JSON = RES / 'lambda_selection.json'
ORCH_LOG = LOG / 'orchestrator.log'
PID_FILE = LOG / 'orchestrator.pid'


def log(msg):
    ts = time.strftime('%Y-%m-%d %H:%M:%S')
    line = f'[{ts}] {msg}'
    print(line, flush=True)
    with ORCH_LOG.open('a', encoding='utf-8') as f:
        f.write(line + '\n')


def run_cmd(args, log_name, timeout=None):
    lp = LOG / log_name
    with lp.open('a', encoding='utf-8') as f:
        f.write(f'\n\n=== RUN {time.strftime("%F %T")} ===\n')
        f.write('CMD: ' + ' '.join(args) + '\n')
        f.flush()
        p = subprocess.run(args, cwd=str(ROOT), env=ENV, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
    return p.returncode


def file_ready(p: Path, stable_s=3):
    if not p.exists():
        return False
    try:
        s1 = p.stat().st_size
        time.sleep(stable_s)
        s2 = p.stat().st_size
        return s1 == s2 and s1 > 0
    except Exception:
        return False


def wait_for(p: Path, poll=30):
    log(f'waiting for {p}')
    while not file_ready(p):
        time.sleep(poll)
    log(f'ready {p} size={p.stat().st_size}')


def have(path):
    return Path(path).exists()


def selected_lambda():
    if not LAMBDA_JSON.exists():
        return None
    try:
        d = json.loads(LAMBDA_JSON.read_text())
        return float(d['selected_lambda'])
    except Exception:
        return None


def archive_stale_lambda_if_needed():
    """If lambda_metric_ready arrives after an existing lambda_selection.json, archive it."""
    if not LAMBDA_READY.exists() or not LAMBDA_JSON.exists():
        return False
    try:
        ready_m = LAMBDA_READY.stat().st_mtime
        lam_m = LAMBDA_JSON.stat().st_mtime
        if lam_m < ready_m:
            ts = time.strftime('%Y%m%d_%H%M%S')
            dst = RES / f'lambda_selection.provisional_before_ready_{ts}.json'
            shutil.move(str(LAMBDA_JSON), str(dst))
            log(f'archived stale provisional lambda {LAMBDA_JSON} -> {dst} (ready newer)')
            return True
    except Exception as e:
        log(f'archive_stale_lambda_if_needed error: {e}')
    return False


def ensure_lambda():
    archive_stale_lambda_if_needed()
    if LAMBDA_JSON.exists():
        log(f'lambda_selection exists: {selected_lambda()}')
        return True
    if not LAMBDA_READY.exists():
        log(f'waiting for lambda_metric_ready marker: {LAMBDA_READY}')
        return False
    raw_val = PRED / 'raw_val_seed211.npz'
    if not file_ready(raw_val):
        log(f'lambda ready marker present but raw_val not ready: {raw_val}')
        return False
    log('running lambda selection (90x10 validation across 4 candidates, 90 physical each)')
    rc = run_cmd([
        PY, 'project_smooth.py', 'select-lambda',
        '--raw-val', str(raw_val),
        '--out', str(LAMBDA_JSON),
        '--workers', str(WORKERS),
        '--log', str(LOG / 'lambda_selection.log'),
    ], 'lambda_selection.run.log')
    if rc != 0:
        log(f'lambda selection failed rc={rc}')
        return False
    log(f'lambda selection done: {selected_lambda()}')
    return LAMBDA_JSON.exists()


def project(raw, split, lam, out, method, seed, prior_mode='raw', log_name=None):
    out = Path(out)
    if have(out):
        log(f'skip exists {out}')
        return True
    raw = Path(raw)
    if not file_ready(raw):
        return False
    cmd = [
        PY, 'project_smooth.py', 'project',
        '--raw', str(raw),
        '--split', split,
        '--lam', str(lam),
        '--out', str(out),
        '--method', method,
        '--seed', str(seed),
        '--workers', str(WORKERS),
        '--prior-mode', prior_mode,
        '--log', str(LOG / (log_name or f'{method}.log')),
    ]
    log(f'project {method} lam={lam} prior={prior_mode} raw={raw.name} -> {out.name}')
    rc = run_cmd(cmd, log_name or f'{method}.run.log')
    if rc != 0:
        log(f'project {method} failed rc={rc}')
        return False
    log(f'project {method} done')
    return have(out)


def check_no_duplicate_orchestrator():
    my_pid = os.getpid()
    if PID_FILE.exists():
        try:
            old = int(PID_FILE.read_text().strip())
            if old != my_pid and Path(f'/proc/{old}/cmdline').exists():
                cmd = Path(f'/proc/{old}/cmdline').read_text(errors='ignore')
                if 'run_orchestrator.py' in cmd:
                    log(f'ERROR: another orchestrator appears alive pid={old}; refusing to start duplicate')
                    return False
        except Exception:
            pass
    PID_FILE.write_text(str(my_pid))
    return True


def project_pcfm_if_ready():
    # PCFM final output must be lam=0.0 Euclidean bounded, NOT selected H2.
    # Can be projected independently without waiting for lambda.
    raw = PRED / 'raw_pcfm_seed211.npz'
    out = PRED / 'pcfm_seed211.npz'
    if out.exists():
        return True
    if file_ready(raw):
        return project(raw, 'test', 0.0, out, 'pcfm_seed211', 211, prior_mode='euclidean', log_name='pcfm_seed211.run.log')
    return False


def main():
    if not check_no_duplicate_orchestrator():
        sys.exit(2)
    log('orchestrator start (fixed)')
    log(f'pid={os.getpid()} py={PY} workers={WORKERS} threads=1')

    # Quick sanity check - safe, does not depend on lambda metric fix.
    rc = run_cmd([PY, 'project_smooth.py', 'verify-2pi', '--out', str(RES / 'verify_2pi.json'), '--log', str(LOG / 'verify_2pi.log')], 'verify_2pi.run.log')
    log(f'verify_2pi rc={rc}')

    wait_for(PRED / 'raw_val_seed211.npz')
    lam = None

    while True:
        try:
            # PCFM can be projected independently of lambda selection.
            project_pcfm_if_ready()

            if lam is None:
                ensure_lambda()
                lam = selected_lambda()
                if lam is not None:
                    log(f'selected lambda={lam}')

            if lam is not None:
                raw211 = PRED / 'raw_fm_seed211.npz'
                if file_ready(raw211):
                    # Priority: smooth_seed211 immediately after lambda, before Euclidean and then smooth seeds212/213.
                    project(raw211, 'test', lam, PRED / 'smooth_seed211.npz', 'smooth_seed211', 211, prior_mode='raw', log_name='smooth_seed211.run.log')
                    project(raw211, 'test', 0.0, PRED / 'euclidean_seed211.npz', 'euclidean_seed211', 211, prior_mode='euclidean', log_name='euclidean_seed211.run.log')
                    # zero_q0: deterministic via one candidate per condition only if transparently replicate with distinct draw=1 metadata, otherwise as existing.
                    # project_smooth.py currently projects all draws; we keep as existing and record behavior in logs.
                    project(raw211, 'test', lam, PRED / 'zero_prior_seed211.npz', 'zero_prior_seed211', 211, prior_mode='zero_q0', log_name='zero_prior_seed211.run.log')

                for s in (212, 213):
                    raw = PRED / f'raw_fm_seed{s}.npz'
                    if file_ready(raw):
                        project(raw, 'test', lam, PRED / f'smooth_seed{s}.npz', f'smooth_seed{s}', s, prior_mode='raw', log_name=f'smooth_seed{s}.run.log')

                # IFT/pre arrive later; handle when present.
                for name, out_name in [('raw_ift_seed211.npz', 'ift_seed211.npz'), ('raw_pre_seed211.npz', 'pre_seed211.npz')]:
                    raw = PRED / name
                    if file_ready(raw):
                        method = out_name.replace('.npz', '')
                        project(raw, 'test', lam, PRED / out_name, method, 211, prior_mode='raw', log_name=f'{method}.run.log')

            core = [LAMBDA_JSON, PRED / 'euclidean_seed211.npz', PRED / 'zero_prior_seed211.npz', PRED / 'smooth_seed211.npz', PRED / 'smooth_seed212.npz', PRED / 'smooth_seed213.npz']
            all_targets = core + [PRED / 'pcfm_seed211.npz', PRED / 'ift_seed211.npz', PRED / 'pre_seed211.npz']
            if all(p.exists() for p in all_targets):
                log('all known solver targets complete; exiting')
                break
            if all(p.exists() for p in core):
                log('core outputs complete; watching for optional inputs (pcfm/ift/pre)')
        except Exception as e:
            log('loop error: ' + str(e))
            log(traceback.format_exc())
        time.sleep(30)


if __name__ == '__main__':
    main()
