"""Isolated EV workflow. Existing experiment inputs are read-only."""
import csv
import hashlib
import importlib.util
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DIAG = EXP / 'transformer_ppo_runs/diagnostics'
sys.path.insert(0, str(EXP / 'sensitivity_phase2_v1'))
from phase2_common import read, write, freeze, require, digest, canonical, verify, csv_write, seal, completed

OBJECTIVES = ('cost', 'emission', 'makespan')
SL = 'ICM_SHARED_SUPERVISED'

def stamp():
    return datetime.now(timezone.utc).isoformat()

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

def status(root, stage, **extra):
    value = dict(protocol='ev-shared-sl-v1', stage=stage, completed=False,
                 pid=os.getpid(), updated_utc=stamp())
    value.update(extra)
    write(root / 'STATUS.json', value)
    print('[EV]', json.dumps(value, ensure_ascii=False), flush=True)

def plan_for(root):
    p = read(root / 'PLAN.json')
    require(p['protocol_name'] == 'ev-shared-sl-v1', 'Wrong EV output directory')
    require(canonical({k: v for k, v in p.items() if k != 'sha256'}) == p['sha256'], 'EV plan changed')
    verify(p['files'])
    return p

def pin(path, files):
    path = Path(path).resolve()
    require(path.is_file(), 'Missing source: ' + str(path))
    files[str(path)] = digest(path)
    return path

def hv_value(np, function, points, bounds):
    """Use frozen main-study bounds unchanged, including out-of-bounds points."""
    x = np.asarray(points, dtype=float).reshape(-1, 3)
    require(np.isfinite(x).all(), 'Non-finite HV input')
    lo, hi = np.asarray(bounds['minimum']), np.asarray(bounds['maximum'])
    z = (x - lo) / np.where(hi > lo, hi - lo, 1.)
    ref = np.asarray(bounds['reference'], dtype=float)
    require(np.array_equal(ref, [1.1] * 3) and bounds['divisor'] == 1.331, 'Main HV convention changed')
    # Rectangles with a coordinate >= the reference have zero volume. Do not clip.
    return dict(hv=float(function(z.tolist(), ref.tolist()) / bounds['divisor']) if len(z) else 0.,
                below_lower_bound=int(np.any(z < 0, axis=1).sum()),
                above_upper_bound=int(np.any(z > 1, axis=1).sum()),
                outside_reference=int(np.any(z >= ref, axis=1).sum()))
