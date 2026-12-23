"""Strict patient-disjoint 3D/2D dataset loader for NPC-170 (MMIS-2024 Task 1)."""

import glob
import os
import random
import re
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .paths import DATA_DIR, ROMAP_ROOT


def resolve_npc170_dir():
    """Locate the extracted NPC-170 directory containing `training/` and `validation/`."""
    env_dir = os.environ.get("NPC170_DATA_DIR", "").strip()
    parent = os.path.dirname(ROMAP_ROOT)
    candidates = [
        env_dir,
        os.path.join(DATA_DIR, "npc170"),
        os.path.join(parent, "D-Persona", "dataset", "npc170"),
        "/hd_4t/lj/swt/D-Persona/dataset/npc170",
    ]
    for path in candidates:
        if path and os.path.isdir(os.path.join(path, "training")) and os.path.isdir(
            os.path.join(path, "validation")
        ):
            return path
    raise FileNotFoundError(
        "Could not locate NPC-170 dataset directory with training/ and validation/."
    )


def _natural_key(path):
    base = os.path.basename(path)
    m = re.search(r"(\d+)", base)
    return (int(m.group(1)) if m else -1, base)


def load_npc170_volumes(file_list, img_size=128):
    """Load 3D NPC-170 `.h5` volumes into CPU memory and resize slices to `img_size x img_size`.

    Images (`['t1', 't1c', 't2']`) use bilinear interpolation; binary masks (`label_a1..a4`)
    use nearest-neighbor interpolation. Physical voxel spacing is scaled accordingly for
    true millimeter 3D HD95 and NSD@2mm metrics.
    """
    import h5py

    volumes = []
    for fp in file_list:
        pid = os.path.splitext(os.path.basename(fp))[0]
        with h5py.File(fp, "r") as f:
            t1 = f["t1"][:].astype(np.float32)
            t1c = f["t1c"][:].astype(np.float32)
            t2 = f["t2"][:].astype(np.float32)
            ms = np.stack(
                [f[f"label_a{r}"][:].astype(np.float32) for r in range(1, 5)], axis=1
            )  # (D, 4, H, W)
            sp = f["voxel_spacing"][:].astype(np.float64)  # (sz, sy, sx)

        img = np.stack([t1, t1c, t2], axis=1)  # (D, 3, H, W)
        _, _, H, W = img.shape
        img_t = torch.from_numpy(img)
        msk_t = torch.from_numpy((ms > 0.5).astype(np.float32))

        if H != img_size or W != img_size:
            img_t = F.interpolate(
                img_t, size=(img_size, img_size), mode="bilinear", align_corners=False
            )
            msk_t = F.interpolate(msk_t, size=(img_size, img_size), mode="nearest")

        sz, sy, sx = float(sp[0]), float(sp[1]), float(sp[2])
        spacing_r = (sz, sy * H / float(img_size), sx * W / float(img_size))
        volumes.append(
            {
                "pid": pid,
                "imgs": img_t.contiguous(),
                "masks": msk_t.contiguous(),
                "spacing": spacing_r,
            }
        )
    return volumes


def get_npc170_splits(npc_dir=None, seed=1337, n_val=15, img_size=128):
    """Return strictly patient-disjoint `(subtrain_vols, val_vols, test_vols)`.

    Splits official `training/` (100 3D patients) into `85` subtrain + `15` val patients
    deterministically, keeping official `validation/` (20 3D patients) as a strictly blind
    3D test set.
    """
    if npc_dir is None:
        npc_dir = resolve_npc170_dir()
    train_files = sorted(glob.glob(os.path.join(npc_dir, "training", "*.h5")), key=_natural_key)
    test_files = sorted(glob.glob(os.path.join(npc_dir, "validation", "*.h5")), key=_natural_key)
    assert len(train_files) == 100, f"Expected 100 training patients, found {len(train_files)}"
    assert len(test_files) == 20, f"Expected 20 validation/test patients, found {len(test_files)}"

    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(train_files))
    val_idx = sorted(perm[:n_val].tolist())
    sub_idx = sorted(perm[n_val:].tolist())

    sub_files = [train_files[i] for i in sub_idx]
    val_files = [train_files[i] for i in val_idx]

    sub_vols = load_npc170_volumes(sub_files, img_size=img_size)
    val_vols = load_npc170_volumes(val_files, img_size=img_size)
    tst_vols = load_npc170_volumes(test_files, img_size=img_size)

    sub_pids = {v["pid"] for v in sub_vols}
    val_pids = {v["pid"] for v in val_vols}
    assert len(sub_pids & val_pids) == 0, "Patient leakage between subtrain and val!"
    assert len(sub_pids) + len(val_pids) == 100
    return sub_vols, val_vols, tst_vols


def get_npc170_4fold_splits(npc_dir=None, seed=1337, n_val=15, img_size=128):
    """Build 4-fold patient-disjoint splits over all 120 unique NPC-170 3D patients.

    Each fold yields `(train_vols[75], val_sup_vols[15], test_vols[30])` with guaranteed
    zero pairwise patient overlap across all three subsets, and the 4 test folds partition
    all 120 unique patients (`100` from `training/` + `20` from `validation/`).
    """
    if npc_dir is None:
        npc_dir = resolve_npc170_dir()
    train_files = sorted(glob.glob(os.path.join(npc_dir, "training", "*.h5")), key=_natural_key)
    val_files = sorted(glob.glob(os.path.join(npc_dir, "validation", "*.h5")), key=_natural_key)
    assert len(train_files) == 100, f"Expected 100 training patients, found {len(train_files)}"
    assert len(val_files) == 20, f"Expected 20 validation patients, found {len(val_files)}"

    tr_vols = load_npc170_volumes(train_files, img_size=img_size)
    for v in tr_vols:
        v["pid"] = "tr_" + v["pid"]
    va_vols = load_npc170_volumes(val_files, img_size=img_size)
    for v in va_vols:
        v["pid"] = "va_" + v["pid"]

    all_vols = tr_vols + va_vols
    assert len({v["pid"] for v in all_vols}) == 120

    rng = np.random.RandomState(seed)
    perm = rng.permutation(120).tolist()
    test_chunks = [sorted(perm[f * 30 : (f + 1) * 30]) for f in range(4)]

    splits = []
    for f in range(4):
        tst_set = set(test_chunks[f])
        rem = [i for i in range(120) if i not in tst_set]
        rng_f = np.random.RandomState(seed + 100 + f)
        rem_perm = rng_f.permutation(rem).tolist()
        val_idx = sorted(rem_perm[:n_val])
        trn_idx = sorted(rem_perm[n_val:])

        trn_v = [all_vols[i] for i in trn_idx]
        val_v = [all_vols[i] for i in val_idx]
        tst_v = [all_vols[i] for i in test_chunks[f]]

        pt, pv, ps = ({v["pid"] for v in grp} for grp in (trn_v, val_v, tst_v))
        assert len(pt & pv) == 0 and len(pt & ps) == 0 and len(pv & ps) == 0
        assert len(pt) == 75 and len(pv) == n_val and len(ps) == 30
        splits.append((trn_v, val_v, tst_v))
    return splits


class NPC170SliceTrainDataset(Dataset):
    """2D slice dataset built from patient-disjoint 3D NPC-170 training volumes."""

    def __init__(self, volumes, seen_raters=(0, 1, 2), augment=True):
        self.volumes = volumes
        self.seen_raters = tuple(seen_raters)
        self.augment = augment
        self.index = []
        for vi, vol in enumerate(volumes):
            D = vol["imgs"].shape[0]
            for zi in range(D):
                self.index.append((vi, zi))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        vi, zi = self.index[idx]
        vol = self.volumes[vi]
        img = vol["imgs"][zi].clone()  # (3, H, W)
        msk = vol["masks"][zi, list(self.seen_raters)].clone()  # (R, H, W)

        if self.augment:
            if random.random() > 0.5:
                k = random.randint(0, 3)
                if k > 0:
                    img = torch.rot90(img, k, dims=(-2, -1))
                    msk = torch.rot90(msk, k, dims=(-2, -1))
                axis = -1 if random.random() > 0.5 else -2
                img = torch.flip(img, dims=(axis,))
                msk = torch.flip(msk, dims=(axis,))
            if random.random() > 0.5:
                noise = torch.clamp(0.1 * torch.randn_like(img), -0.2, 0.2)
                img = img + noise

        return img, msk, vol["pid"]
