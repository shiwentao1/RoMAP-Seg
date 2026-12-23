"""Unified path resolution and runtime environment setup for RoMAP-Seg."""

import os
import sys

ROMAP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT_DIR = os.path.join(ROMAP_ROOT, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)


def _resolve_legacy_code_dir():
    env_dir = os.environ.get("ROMAP_LEGACY_CODE_DIR", "").strip()
    if env_dir:
        return env_dir
    parent = os.path.dirname(ROMAP_ROOT)
    candidates = [
        # Lab server layout: /hd_4t/lj/swt/RoMAP-Seg + /hd_4t/lj/swt/D-Persona/D-Persona/code
        os.path.join(parent, "D-Persona", "D-Persona", "code"),
        # Local Windows layout: <workspace>/RoMAP-Seg + <workspace>/D-Persona/code
        os.path.join(parent, "D-Persona", "code"),
    ]
    for path in candidates:
        if os.path.isdir(path):
            return path
    return candidates[0]


LEGACY_DPERSONA_CODE_DIR = _resolve_legacy_code_dir()
DATA_DIR = os.path.join(ROMAP_ROOT, "dataset")
CKPT_DIR = os.path.join(ROMAP_ROOT, "checkpoints")

_SERVER_CACHE = "/hd_4t/lj/swt/cache"
if os.path.isdir(_SERVER_CACHE):
    os.environ.setdefault("TORCH_HOME", os.path.join(_SERVER_CACHE, "torch"))
    os.environ.setdefault("TMPDIR", os.path.join(_SERVER_CACHE, "tmp"))
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(_SERVER_CACHE, "mpl"))


def setup_runtime(chdir_legacy=True):
    """Configure sys.path and cache env vars so RoMAP-Seg runs cleanly from any cwd.

    When `chdir_legacy=True`, switches working directory to the read-only legacy
    backbone code directory so relative YAML/checkpoint paths (`configs/*.yaml`,
    `../models/...`) resolve identically without duplicating checkpoints.
    """
    os.makedirs(REPORT_DIR, exist_ok=True)
    for path in (LEGACY_DPERSONA_CODE_DIR, ROMAP_ROOT):
        if path and os.path.isdir(path) and path not in sys.path:
            sys.path.insert(0, path)
    if chdir_legacy and os.path.isdir(LEGACY_DPERSONA_CODE_DIR):
        os.chdir(LEGACY_DPERSONA_CODE_DIR)
