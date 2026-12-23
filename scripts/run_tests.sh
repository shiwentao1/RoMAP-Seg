#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ROMAP_PYTHON:-/hd_4t/lj/swt/envs/dpersona/bin/python}"

echo "=== [1/3] Syntax check (py_compile) ==="
"$PY" -m py_compile "$ROOT_DIR"/romap_seg/*.py "$ROOT_DIR"/experiments/*.py "$ROOT_DIR"/tests/*.py
echo "py_compile OK."

echo "=== [2/3] Unit & parity tests ==="
"$PY" "$ROOT_DIR/tests/test_personalizer.py"

echo "=== [3/3] Dry-import all experiment scripts ==="
"$PY" - "$ROOT_DIR" << 'PYEOF'
import importlib.util, os, sys
root = sys.argv[1]
sys.path.insert(0, root)
exp_dir = os.path.join(root, "experiments")
expected_rep_dir = os.path.realpath(os.path.join(root, "reports"))
files = sorted(f for f in os.listdir(exp_dir) if f.endswith(".py"))
assert len(files) >= 9, f"Expected >= 9 experiment scripts, got {len(files)}: {files}"
for fname in files:
    fpath = os.path.join(exp_dir, fname)
    spec = importlib.util.spec_from_file_location(fname[:-3], fpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out_rep = getattr(mod, "OUT_REPORT", None)
    assert out_rep is not None, f"{fname} missing OUT_REPORT"
    assert os.path.realpath(os.path.dirname(out_rep)) == expected_rep_dir, (
        f"{fname} OUT_REPORT points outside reports/: {out_rep}"
    )
    print(f"  [OK] {fname} -> reports/{os.path.basename(out_rep)}")
print(f"ALL {len(files)} EXPERIMENT SCRIPTS DRY-IMPORTED CLEANLY")
PYEOF
