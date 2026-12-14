#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
APR-DSPR Frozen Conditional Residual Gate Audit | NEW350
=========================================================

Purpose
-------
The preceding frozen residual-predictability audit found only moderate
single-source predictability, but the combined inference-visible descriptor
reached PairRank ~= 0.66. This audit asks the next, stricter question:

    Is that moderate multi-cue signal already strong enough to produce a
    POSITIVE DEPLOYABLE Boundary-ARI gain when GT is completely absent from
    gate selection and execution?

This is NOT another Full60 model and does NOT update the APR-DSPR mother.

Protocol
--------
Mother:
    locked APR-DSPR Geometry-primary best checkpoint, 0.805376 @ Ep53.
    All mother parameters frozen.

Split:
    fixed Train280 / Val70.
    Train280 is deterministically split with the exact historical OPCU rule:
        keyed = sha256(f"{seed}|{image_id}")
        Fit224 = first 80%
        Cal56  = remaining 20%
    Fit / Cal / Val are all evaluated on unaugmented images because this is a
    frozen deployment-gate audit, not formal mother training.

Two conditional gates:
    FN gate is evaluated ONLY where current hard Boundary == 0.
    FP gate is evaluated ONLY where current hard Boundary == 1.

Thus the gate never predicts "Draw versus Erase". Current prediction state
already determines which conditional question is being asked:

    FN gate: P(this current-background pixel is a small causal false negative)
    FP gate: P(this current-boundary pixel is a small causal false positive)

Gate inputs are inference-visible only:
    normalized RGB
    current probability/state maps
    frozen BRC relation/position maps
    frozen Geometry maps
    frozen high-resolution feature before the existing BRC boundary head

Training target (Fit224 only):
    positive = pixel belonging to a post-closing-effective current raw error
               component with 4CC size <= 2
    negative = same-image, same-current-hard-state correct look-alike,
               matched using current-prediction statistics only

The mother is never trained. GT is never an input feature.

Calibration (Cal56 only):
    Dense gate scores are produced for the complete production population:
      FN: every current-background pixel
      FP: every current-boundary pixel

    For each branch, choose ONE absolute score threshold by:
      precision >= 0.90
      selected count >= 128
      among feasible thresholds, maximize true-positive coverage

    No ARI is used for threshold selection.
    No Top-K, no action budget, no NMS.

Val70:
    Thresholds are frozen.
    Selection/execution uses NO GT.
    Selected FN pixels are pushed just above the formal 0.45 threshold.
    Selected FP pixels are pushed just below the formal 0.45 threshold.
    Fixed logit margin = 0.20.

Report:
    Base / FN-only / FP-only / Union Boundary ARI
    Macro/Micro Dice
    exact per-image ARI gain bootstrap CI
    raw Changed / Fix / Harm / PixelNetFix
    gate action density
    audited-target precision/recall (evaluation-only, never used for selection)

Predeclared routing:
    PROMOTE conditional-decision route only if:
        Union dARI >= +0.005
        bootstrap95 lower bound > 0
        raw Fix > Harm

    Smaller positive gain is treated as insufficient for a new architecture.
    Non-positive gain closes the current frozen conditional-gate formulation.

This program intentionally does not turn the gate into a production model.
Its only job is to determine whether the 0.66 multi-cue predictability has
real deployable ARI value.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.util
import inspect
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Subset
from tqdm import tqdm


VERSION = "APR-DSPR-FROZEN-CONDITIONAL-RESIDUAL-GATE-V1-FIX2-20260921"

EXPECTED_APR_SHA = "547511e0c4bb457e21b17291a06a270f05e6d2c91b251d94add0edc7c4ea6406"
EXPECTED_GP_SHA = "6d88ccb1f7de56454a5bb6a5b2ed755345e33ad032300ab6e6b12fa1232fdce7"
EXPECTED_PARENT_SHA = "3164023a5c220ed4bfaef3dfdc839bdcd4d1f93252ba3e438b39ec8919a676f5"
EXPECTED_BASE_SHA = "00e86d7f1723cdef2ccfc61016c8ff36af17ace6d7592bbf95ba19189591f323"

EXPECTED_APR_VERSION = "GEOMETRY-PRIMARY-APR-DSPR-FULL60-NEW350-FINAL-20260920"
EXPECTED_APR_BEST = 0.805376
EXPECTED_APR_BEST_EPOCH = 53

TRAIN_SHA = "a2d910eea8c3266e4859080acd6b6d671d14ccd3291334ab73ac06e8ac827b55"
VAL_SHA = "7017664533f13588ab00c5600a3ab712daf7ea8f7ccff8554b66902cc582ed8b"

THRESHOLD = 0.45
MAX_COMPONENT_SIZE = 2
FIXED_LOGIT_MARGIN = 0.20

CAL_PRECISION = 0.90
CAL_MIN_SELECTED = 128

PROMOTE_ARI_GAIN = 0.005

BRC_MAX_CHANNELS = 64
GEOMETRY_MAX_CHANNELS = 32
HIGHRES_MAX_CHANNELS = 32

FIT_POSITIVE_PIXEL_CAP_PER_DIRECTION_PER_IMAGE = 128
FIT_SCREEN_MULTIPLIER = 4
MATCH_CANDIDATE_POOL = 4096

GATE_HIDDEN = 48
GATE_MIX = 24
GATE_EPOCHS = 18
GATE_BATCH = 1024
GATE_LR = 1.0e-3
GATE_WD = 1.0e-4

FOUR_CONNECTED = np.asarray(
    [[0, 1, 0],
     [1, 1, 1],
     [0, 1, 0]],
    dtype=np.uint8,
)


# =============================================================================
# Generic utilities
# =============================================================================

def seed_all(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ids_sha(ids: Sequence[str]) -> str:
    return hashlib.sha256(
        "\n".join(map(str, ids)).encode("utf-8")
    ).hexdigest()


def stable_split(
    ids: Sequence[str],
    seed: int,
    fit_fraction: float = 0.80,
) -> Tuple[List[str], List[str]]:
    """
    Exact historical OPCU Fit/Probe split rule.
    """
    keyed = sorted(
        (
            hashlib.sha256(
                f"{int(seed)}|{str(x)}".encode("utf-8")
            ).hexdigest(),
            str(x),
        )
        for x in ids
    )
    n = int(round(len(keyed) * float(fit_fraction)))
    n = min(max(n, 1), len(keyed) - 1)
    fit = [x for _, x in keyed[:n]]
    cal = [x for _, x in keyed[n:]]
    if set(fit) & set(cal):
        raise RuntimeError("Fit/Cal overlap")
    if sorted(fit + cal) != sorted(map(str, ids)):
        raise RuntimeError("Fit/Cal partition failure")
    return fit, cal




def load_checkpoint(path: str | Path) -> Mapping[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def extract_state_dict(payload: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
    for key in ("model", "model_state_dict", "state_dict"):
        x = payload.get(key)
        if isinstance(x, Mapping) and x and all(
            torch.is_tensor(v) for v in x.values()
        ):
            d = dict(x)
            if all(str(k).startswith("module.") for k in d):
                d = {str(k)[7:]: v for k, v in d.items()}
            return d
    if payload and all(torch.is_tensor(v) for v in payload.values()):
        d = dict(payload)
        if all(str(k).startswith("module.") for k in d):
            d = {str(k)[7:]: v for k, v in d.items()}
        return d
    raise RuntimeError("Cannot locate checkpoint model state")


def checkpoint_matches(ckpt: Mapping[str, Any]) -> bool:
    return (
        str(ckpt.get("version", "")) == EXPECTED_APR_VERSION
        and abs(float(ckpt.get("best", -99.0)) - EXPECTED_APR_BEST) <= 5e-4
        and int(ckpt.get("best_epoch", -1)) == EXPECTED_APR_BEST_EPOCH
    )


def verify_sources(args, apr) -> None:
    checks = (
        (args.apr_source, EXPECTED_APR_SHA, "APR-DSPR"),
        (args.gp_source, EXPECTED_GP_SHA, "Geometry-primary"),
        (args.parent_source, EXPECTED_PARENT_SHA, "Parent"),
        (args.base_source, EXPECTED_BASE_SHA, "Exact-BRC base"),
    )
    for path, expected, label in checks:
        got = sha256_file(path)
        if got != expected:
            raise RuntimeError(
                f"{label} SHA mismatch\n"
                f"path={path}\nactual={got}\nexpected={expected}"
            )
    if str(getattr(apr, "VERSION", "")) != EXPECTED_APR_VERSION:
        raise RuntimeError(
            f"APR VERSION mismatch: {getattr(apr, 'VERSION', None)}"
        )


def write_json(path: Path, obj: Any) -> None:
    path.write_text(
        json.dumps(obj, indent=2, allow_nan=True, default=str),
        encoding="utf-8",
    )


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fields: List[str] = []
    for r in rows:
        for k, v in r.items():
            if k not in fields and not isinstance(
                v, (dict, list, tuple, np.ndarray)
            ):
                fields.append(k)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore",
        )
        w.writeheader()
        w.writerows(rows)


# =============================================================================
# Dataset helpers: use the same full unaugmented dataset behind Val70
# =============================================================================

def unwrap_dataset(ds):
    while isinstance(ds, Subset):
        ds = ds.dataset
    return ds


def dataset_ids(ds) -> List[str]:
    for attr in ("names", "ids"):
        if hasattr(ds, attr):
            vals = list(getattr(ds, attr))
            return [str(x) for x in vals]
    raise RuntimeError(
        "Cannot locate full dataset ID list; expected .names or .ids"
    )


def subset_by_ids(full_ds, wanted: Sequence[str]) -> Subset:
    names = dataset_ids(full_ds)
    lookup = {str(x): i for i, x in enumerate(names)}
    missing = [str(x) for x in wanted if str(x) not in lookup]
    if missing:
        raise RuntimeError(
            "IDs missing from unaugmented dataset: " + repr(missing[:8])
        )
    return Subset(
        full_ds,
        [lookup[str(x)] for x in wanted],
    )


def verify_subset_order(subset, expected_ids: Sequence[str]) -> None:
    checks = list(range(min(3, len(expected_ids))))
    if len(expected_ids) > 3:
        checks += [len(expected_ids) - 1]
    for i in checks:
        item = subset[i]
        sid = str(item["id"])
        if sid != str(expected_ids[i]):
            raise RuntimeError(
                f"Subset order mismatch at {i}: {sid} != {expected_ids[i]}"
            )


# =============================================================================
# Exact evaluator helpers
# =============================================================================

def formal_close(base, raw: np.ndarray) -> np.ndarray:
    return np.asarray(
        base.project_closing(np.asarray(raw, dtype=bool)),
        dtype=bool,
    )


def raw_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    p = np.asarray(pred, bool)
    g = np.asarray(gt, bool)
    den = int(p.sum() + g.sum())
    return 1.0 if den == 0 else float(
        2 * int((p & g).sum()) / den
    )


def bootstrap_mean_ci(
    xs: Sequence[float],
    *,
    seed: int,
    n_boot: int,
) -> Tuple[float, float, float]:
    x = np.asarray(xs, dtype=np.float64)
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(
        0, x.size, size=(int(n_boot), x.size)
    )
    b = x[idx].mean(axis=1)
    return (
        float(x.mean()),
        float(np.quantile(b, 0.025)),
        float(np.quantile(b, 0.975)),
    )


# =============================================================================
# Feature taps
# =============================================================================

def flatten_named_tensors(
    obj: Any,
    prefix: str = "",
) -> List[Tuple[str, torch.Tensor]]:
    out: List[Tuple[str, torch.Tensor]] = []
    if torch.is_tensor(obj):
        out.append((prefix or "tensor", obj))
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            out.extend(
                flatten_named_tensors(
                    v,
                    f"{prefix}.{k}" if prefix else str(k),
                )
            )
    elif isinstance(obj, (tuple, list)):
        for i, v in enumerate(obj):
            out.extend(
                flatten_named_tensors(
                    v,
                    f"{prefix}.{i}" if prefix else str(i),
                )
            )
    return out


class FeatureTap:
    def __init__(self, model: nn.Module):
        self.model = model
        self.handles = []
        self.highres_input = None
        self.geometry_output = None
        self.brc_outputs: List[Tuple[str, Any]] = []
        self.boundary_head_name = ""
        self.selected_brc_modules: List[str] = []
        self._register()

    def reset(self) -> None:
        self.highres_input = None
        self.geometry_output = None
        self.brc_outputs = []

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []

    def _register(self) -> None:
        # High-resolution feature immediately before existing BRC Boundary head.
        target = None
        if (
            hasattr(self.model, "brc")
            and hasattr(self.model.brc, "boundary_head")
        ):
            target = self.model.brc.boundary_head
            self.boundary_head_name = "brc.boundary_head"
        else:
            for name, m in self.model.named_modules():
                if name.lower().endswith("boundary_head"):
                    target = m
                    self.boundary_head_name = name
                    break

        if target is None:
            raise RuntimeError(
                "Cannot locate existing BRC boundary_head for HIGHRES tap"
            )

        def pre_hook(_m, inp):
            if inp and torch.is_tensor(inp[0]):
                self.highres_input = inp[0].detach()

        self.handles.append(
            target.register_forward_pre_hook(pre_hook)
        )

        if not hasattr(self.model, "geometry"):
            raise RuntimeError(
                "Locked Geometry-primary model has no .geometry module"
            )

        def geo_hook(_m, _inp, out):
            self.geometry_output = out

        self.handles.append(
            self.model.geometry.register_forward_hook(geo_hook)
        )

        # Semantic BRC relation/position modules only.
        if not hasattr(self.model, "brc"):
            raise RuntimeError("Locked model has no .brc")

        for name, m in self.model.brc.named_modules():
            if not name:
                continue
            label = (
                name + " " + m.__class__.__name__
            ).lower()

            if (
                ("relation" in label or "position" in label)
                and "assimilation" not in label
                and "boundary_head" not in label
            ):
                # Skip trivial leaf conv/norm/activation submodules to avoid
                # collecting the same semantic block many times.
                child_count = sum(1 for _ in m.children())
                if (
                    child_count == 0
                    and isinstance(
                        m,
                        (
                            nn.Conv2d,
                            nn.BatchNorm2d,
                            nn.GroupNorm,
                            nn.ReLU,
                            nn.GELU,
                            nn.SiLU,
                        ),
                    )
                ):
                    continue

                self.selected_brc_modules.append(name)

                def make_hook(nm):
                    def hook(_m, _inp, out):
                        self.brc_outputs.append((nm, out))
                    return hook

                self.handles.append(
                    m.register_forward_hook(make_hook(name))
                )


def pack_spatial_tensors(
    named: Sequence[Tuple[str, torch.Tensor]],
    *,
    batch: int,
    H: int,
    W: int,
    max_channels: int,
) -> Tuple[Optional[torch.Tensor], List[str]]:
    parts = []
    names = []
    remain = int(max_channels)

    # deterministic ordering
    for name, t in sorted(named, key=lambda x: x[0]):
        if remain <= 0:
            break
        if not torch.is_tensor(t) or t.ndim != 4:
            continue
        if int(t.shape[0]) != int(batch):
            continue
        tt = t.detach().float()
        if tuple(tt.shape[-2:]) != (H, W):
            tt = F.interpolate(
                tt,
                size=(H, W),
                mode="bilinear",
                align_corners=False,
            )
        c = min(int(tt.shape[1]), remain)
        if c <= 0:
            continue
        parts.append(tt[:, :c])
        names.extend(
            [f"{name}:c{i}" for i in range(c)]
        )
        remain -= c

    if not parts:
        return None, []
    return torch.cat(parts, dim=1), names


def state_tensor(
    logits: torch.Tensor,
) -> Tuple[torch.Tensor, List[str]]:
    p = torch.sigmoid(logits.detach().float())
    hard = (p >= THRESHOLD).float()
    margin = torch.abs(p - THRESHOLD)
    uncertainty = 4.0 * p * (1.0 - p)

    p3 = F.avg_pool2d(p, 3, stride=1, padding=1)
    p7 = F.avg_pool2d(p, 7, stride=1, padding=3)
    p2_3 = F.avg_pool2d(p * p, 3, stride=1, padding=1)
    p2_7 = F.avg_pool2d(p * p, 7, stride=1, padding=3)
    s3 = torch.sqrt(torch.clamp(p2_3 - p3 * p3, min=0.0))
    s7 = torch.sqrt(torch.clamp(p2_7 - p7 * p7, min=0.0))

    d5 = F.avg_pool2d(hard, 5, stride=1, padding=2)
    d9 = F.avg_pool2d(hard, 9, stride=1, padding=4)

    x = torch.cat(
        [
            p,
            margin,
            uncertainty,
            hard,
            p3,
            p7,
            s3,
            s7,
            d5,
            d9,
        ],
        dim=1,
    )
    names = [
        "state:p",
        "state:abs_margin",
        "state:uncertainty",
        "state:hard",
        "state:pmean3",
        "state:pmean7",
        "state:pstd3",
        "state:pstd7",
        "state:harddens5",
        "state:harddens9",
    ]
    return x, names


def build_gate_stack(
    image: torch.Tensor,
    out: Mapping[str, Any],
    tap: FeatureTap,
) -> Tuple[torch.Tensor, List[str]]:
    logits = out["seg_logits"].float()
    B, _, H, W = logits.shape

    st, st_names = state_tensor(logits)

    high = tap.highres_input
    if high is None or not torch.is_tensor(high):
        raise RuntimeError("HIGHRES hook captured nothing")
    high = high.detach().float()
    if tuple(high.shape[-2:]) != (H, W):
        high = F.interpolate(
            high,
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )
    high = high[:, : min(HIGHRES_MAX_CHANNELS, high.shape[1])]
    high_names = [
        f"{tap.boundary_head_name}.input:c{i}"
        for i in range(high.shape[1])
    ]

    geo_named: List[Tuple[str, torch.Tensor]] = []
    if tap.geometry_output is not None:
        geo_named.extend(
            flatten_named_tensors(
                tap.geometry_output,
                "geometry_hook",
            )
        )
    for n, t in flatten_named_tensors(out, "out"):
        ln = n.lower()
        if any(
            k in ln
            for k in (
                "geometry",
                "direction",
                "distance",
                "near",
                "flux",
                "normal",
            )
        ):
            geo_named.append((n, t))

    geo, geo_names = pack_spatial_tensors(
        geo_named,
        batch=B,
        H=H,
        W=W,
        max_channels=GEOMETRY_MAX_CHANNELS,
    )
    if geo is None:
        raise RuntimeError("GEOMETRY inference-visible maps unavailable")

    brc_named: List[Tuple[str, torch.Tensor]] = []
    for nm, x in tap.brc_outputs:
        brc_named.extend(
            flatten_named_tensors(
                x,
                f"brc_hook.{nm}",
            )
        )
    for n, t in flatten_named_tensors(out, "out"):
        ln = n.lower()
        if any(
            k in ln
            for k in ("relation", "position", "same", "cross")
        ):
            brc_named.append((n, t))

    brc, brc_names = pack_spatial_tensors(
        brc_named,
        batch=B,
        H=H,
        W=W,
        max_channels=BRC_MAX_CHANNELS,
    )
    if brc is None:
        raise RuntimeError("BRC_STRUCT inference-visible maps unavailable")

    # image is exactly the normalized input seen by the frozen mother.
    rgb = image.detach().float()
    if tuple(rgb.shape[-2:]) != (H, W):
        rgb = F.interpolate(
            rgb,
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )
    rgb_names = [f"rgb:c{i}" for i in range(rgb.shape[1])]

    stack = torch.cat(
        [rgb, st, brc, geo, high],
        dim=1,
    ).detach()

    names = (
        rgb_names
        + st_names
        + brc_names
        + geo_names
        + high_names
    )

    if int(stack.shape[1]) != len(names):
        raise RuntimeError("Feature-stack schema mismatch")
    if not bool(torch.isfinite(stack).all()):
        raise RuntimeError("Non-finite inference-visible feature stack")

    return stack, names


# =============================================================================
# Causal <=2px target masks
# =============================================================================

def local_postclosing_effective(
    base,
    raw: np.ndarray,
    base_closed: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    correction_value: bool,
) -> bool:
    H, W = raw.shape
    ymin, ymax = int(ys.min()), int(ys.max())
    xmin, xmax = int(xs.min()), int(xs.max())

    # 3x3 closing dependency radius is 2; crop+4 lets us compare crop+2
    # without artificial crop-boundary effects.
    py0, py1 = max(0, ymin - 4), min(H, ymax + 5)
    px0, px1 = max(0, xmin - 4), min(W, xmax + 5)

    patch = raw[py0:py1, px0:px1].copy()
    patch[ys - py0, xs - px0] = bool(correction_value)
    cpatch = formal_close(base, patch)

    cy0, cy1 = max(0, ymin - 2), min(H, ymax + 3)
    cx0, cx1 = max(0, xmin - 2), min(W, xmax + 3)

    return bool(
        np.any(
            cpatch[
                cy0 - py0 : cy1 - py0,
                cx0 - px0 : cx1 - px0,
            ]
            != base_closed[cy0:cy1, cx0:cx1]
        )
    )


def effective_small_error_masks(
    *,
    base,
    raw: np.ndarray,
    gt: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    fit_cap_pixels_per_direction: int = 0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """
    Returns full-resolution masks:
        fn_positive: post-closing-effective FN component pixels, size<=2
        fp_positive: post-closing-effective FP component pixels, size<=2

    If fit_cap_pixels_per_direction > 0, screening is bounded for Fit224
    collection only. Cal56 and Val70 use full exhaustive <=2 screening.
    """
    raw = np.asarray(raw, bool)
    gt = np.asarray(gt, bool)
    base_closed = formal_close(base, raw)

    fn_pos = np.zeros_like(raw, bool)
    fp_pos = np.zeros_like(raw, bool)

    stats = {
        "raw_FN_components_le2": 0,
        "raw_FP_components_le2": 0,
        "screened_FN_components": 0,
        "screened_FP_components": 0,
        "effective_FN_components": 0,
        "effective_FP_components": 0,
        "effective_FN_pixels": 0,
        "effective_FP_pixels": 0,
    }

    for direction, err, value, outmask in (
        ("FN", (~raw) & gt, True, fn_pos),
        ("FP", raw & (~gt), False, fp_pos),
    ):
        labels, n = ndi.label(
            err,
            structure=FOUR_CONNECTED,
        )
        counts = np.bincount(
            labels.ravel(),
            minlength=int(n) + 1,
        )
        objects = ndi.find_objects(labels)

        ids = [
            cid
            for cid in range(1, int(n) + 1)
            if 1 <= int(counts[cid]) <= MAX_COMPONENT_SIZE
        ]
        stats[f"raw_{direction}_components_le2"] = len(ids)

        if fit_cap_pixels_per_direction > 0:
            if rng is None:
                raise RuntimeError("Fit bounded screening requires RNG")
            rng.shuffle(ids)
            # Enough candidates to survive closing-effect filtering.
            component_cap = max(
                32,
                int(fit_cap_pixels_per_direction)
                * FIT_SCREEN_MULTIPLIER,
            )
            ids = ids[:component_cap]

        selected_pixels = 0
        for cid in ids:
            sl = objects[cid - 1]
            if sl is None:
                continue
            local = labels[sl] == cid
            ly, lx = np.nonzero(local)
            ys = ly + int(sl[0].start)
            xs = lx + int(sl[1].start)

            stats[f"screened_{direction}_components"] += 1

            if not local_postclosing_effective(
                base,
                raw,
                base_closed,
                ys,
                xs,
                value,
            ):
                continue

            outmask[ys, xs] = True
            stats[f"effective_{direction}_components"] += 1
            stats[f"effective_{direction}_pixels"] += int(len(ys))
            selected_pixels += int(len(ys))

            if (
                fit_cap_pixels_per_direction > 0
                and selected_pixels >= int(fit_cap_pixels_per_direction)
            ):
                break

        if fit_cap_pixels_per_direction > 0:
            # Exact pixel cap. If the last size-2 component exceeded cap by one,
            # deterministically drop the farthest lexicographic pixel only for
            # patch-training balance. This does not affect Cal/Val target masks.
            yy, xx = np.nonzero(outmask)
            if len(yy) > int(fit_cap_pixels_per_direction):
                order = np.lexsort((xx, yy))
                keep = order[: int(fit_cap_pixels_per_direction)]
                outmask[:] = False
                outmask[yy[keep], xx[keep]] = True

    return fn_pos, fp_pos, stats


# =============================================================================
# Same-state matched negatives for Fit224
# =============================================================================

def state_match_fields(
    prob: np.ndarray,
    raw: np.ndarray,
) -> Dict[str, np.ndarray]:
    p = np.asarray(prob, np.float32)
    r = np.asarray(raw, np.float32)

    p3 = ndi.uniform_filter(p, size=3, mode="nearest")
    p7 = ndi.uniform_filter(p, size=7, mode="nearest")
    p2_3 = ndi.uniform_filter(p * p, size=3, mode="nearest")
    p2_7 = ndi.uniform_filter(p * p, size=7, mode="nearest")
    s3 = np.sqrt(np.maximum(0.0, p2_3 - p3 * p3))
    s7 = np.sqrt(np.maximum(0.0, p2_7 - p7 * p7))
    d5 = ndi.uniform_filter(r, size=5, mode="nearest")
    d9 = ndi.uniform_filter(r, size=9, mode="nearest")

    dist_bg = ndi.distance_transform_edt(~raw)
    dist_fg = ndi.distance_transform_edt(raw)
    state_dist = np.where(raw, dist_fg, dist_bg).astype(np.float32)

    return {
        "p": p,
        "margin": np.abs(p - THRESHOLD).astype(np.float32),
        "p3": p3.astype(np.float32),
        "p7": p7.astype(np.float32),
        "s3": s3.astype(np.float32),
        "s7": s7.astype(np.float32),
        "d5": d5.astype(np.float32),
        "d9": d9.astype(np.float32),
        "dist": state_dist,
    }


def state_match_vectors(
    fields: Mapping[str, np.ndarray],
    yy: np.ndarray,
    xx: np.ndarray,
) -> np.ndarray:
    return np.stack(
        [
            fields["p"][yy, xx],
            fields["margin"][yy, xx],
            fields["p3"][yy, xx],
            fields["p7"][yy, xx],
            fields["s3"][yy, xx],
            fields["s7"][yy, xx],
            fields["d5"][yy, xx],
            fields["d9"][yy, xx],
            np.minimum(fields["dist"][yy, xx], 16.0) / 16.0,
        ],
        axis=1,
    ).astype(np.float32)


def match_fit_points(
    *,
    prob: np.ndarray,
    raw: np.ndarray,
    gt: np.ndarray,
    fn_pos: np.ndarray,
    fp_pos: np.ndarray,
    rng: np.random.Generator,
) -> List[Dict[str, int]]:
    fields = state_match_fields(prob, raw)
    rows: List[Dict[str, int]] = []

    for branch, pos_mask in (
        (0, fn_pos),  # FN
        (1, fp_pos),  # FP
    ):
        py, px = np.nonzero(pos_mask)
        if py.size == 0:
            continue

        if branch == 0:
            neg_mask = (~raw) & (~gt)
        else:
            neg_mask = raw & gt

        ny, nx = np.nonzero(neg_mask)
        if ny.size == 0:
            continue

        if ny.size > MATCH_CANDIDATE_POOL:
            sel = rng.choice(
                ny.size,
                size=MATCH_CANDIDATE_POOL,
                replace=False,
            )
            ny, nx = ny[sel], nx[sel]

        if py.size > ny.size:
            keep = rng.choice(
                py.size,
                size=ny.size,
                replace=False,
            )
            py, px = py[keep], px[keep]

        pool = state_match_vectors(fields, ny, nx)
        med = np.median(pool, axis=0)
        mad = np.median(
            np.abs(pool - med[None, :]),
            axis=0,
        )
        scale = np.maximum(mad * 1.4826, 1e-3)

        order = np.arange(py.size)
        rng.shuffle(order)
        used = np.zeros(ny.size, bool)

        tmp = []
        for oi in order:
            y, x = int(py[oi]), int(px[oi])
            pv = state_match_vectors(
                fields,
                np.asarray([y]),
                np.asarray([x]),
            )[0]

            z = (pool - pv[None, :]) / scale[None, :]
            z[:, 0] *= 2.5
            z[:, 1] *= 2.0
            dist = np.sum(z * z, axis=1)
            dist[used] = np.inf

            j = int(np.argmin(dist))
            if not np.isfinite(dist[j]):
                break
            used[j] = True

            tmp.append(
                {
                    "branch": int(branch),
                    "pos_y": y,
                    "pos_x": x,
                    "neg_y": int(ny[j]),
                    "neg_x": int(nx[j]),
                }
            )

        rows.extend(tmp)

    return rows


# =============================================================================
# Patch extraction and gate
# =============================================================================

def extract_3x3_patches(
    stack_chw: torch.Tensor,
    yy: Sequence[int],
    xx: Sequence[int],
) -> torch.Tensor:
    """
    stack_chw is [C,H,W] on GPU or CPU.
    Returns [N,C,3,3], edge-replicated, without materializing full unfold.
    """
    if stack_chw.ndim != 3:
        raise RuntimeError("Expected [C,H,W]")
    C, H, W = stack_chw.shape
    y = torch.as_tensor(
        yy,
        device=stack_chw.device,
        dtype=torch.long,
    )
    x = torch.as_tensor(
        xx,
        device=stack_chw.device,
        dtype=torch.long,
    )

    parts = []
    for dy in (-1, 0, 1):
        row = []
        yc = torch.clamp(y + dy, 0, H - 1)
        for dx in (-1, 0, 1):
            xc = torch.clamp(x + dx, 0, W - 1)
            row.append(stack_chw[:, yc, xc].transpose(0, 1))
        parts.append(torch.stack(row, dim=2))
    # parts: 3 of [N,C,3] -> [N,C,3,3]
    return torch.stack(parts, dim=2)


class ConditionalPatchGate(nn.Module):
    """
    Two conditional outputs:
        channel 0 = FN gate
        channel 1 = FP gate

    Training on sampled 3x3 patches is EXACTLY equivalent to dense application
    at interior pixels because forward_dense uses the same 1x1 -> depthwise3x3
    -> 1x1 weights.
    """
    def __init__(self, in_ch: int):
        super().__init__()
        self.proj = nn.Conv2d(
            int(in_ch),
            GATE_HIDDEN,
            kernel_size=1,
            bias=True,
        )
        self.local = nn.Conv2d(
            GATE_HIDDEN,
            GATE_HIDDEN,
            kernel_size=3,
            padding=0,
            groups=GATE_HIDDEN,
            bias=True,
        )
        self.mix = nn.Conv2d(
            GATE_HIDDEN,
            GATE_MIX,
            kernel_size=1,
            bias=True,
        )
        self.out = nn.Conv2d(
            GATE_MIX,
            2,
            kernel_size=1,
            bias=True,
        )

    def _tail(self, x):
        x = F.gelu(x)
        x = self.local(x)
        x = F.gelu(x)
        x = self.mix(x)
        x = F.gelu(x)
        return self.out(x)

    def forward_patches(self, x):
        # [N,C,3,3] -> [N,2]
        y = self._tail(self.proj(x))
        if tuple(y.shape[-2:]) != (1, 1):
            raise RuntimeError(
                f"Patch-gate output spatial shape drift: {tuple(y.shape)}"
            )
        return y[:, :, 0, 0]

    def forward_dense(self, x):
        # Replicate pad to match extract_3x3_patches at image edges.
        y = F.gelu(self.proj(x))
        y = F.pad(y, (1, 1, 1, 1), mode="replicate")
        y = self.local(y)
        y = F.gelu(y)
        y = self.mix(y)
        y = F.gelu(y)
        return self.out(y)


def fit_normalizer(
    patches: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # patches CPU [N,C,3,3]
    x = patches.float()
    mu = x.mean(dim=(0, 2, 3))
    sd = x.std(dim=(0, 2, 3), unbiased=False)
    sd = torch.where(sd < 1e-4, torch.ones_like(sd), sd)
    return mu, sd


def normalize_patches(
    x: torch.Tensor,
    mu: torch.Tensor,
    sd: torch.Tensor,
) -> torch.Tensor:
    return (
        x.float()
        - mu[None, :, None, None]
    ) / sd[None, :, None, None]


def normalize_dense(
    x: torch.Tensor,
    mu: torch.Tensor,
    sd: torch.Tensor,
) -> torch.Tensor:
    return (
        x.float()
        - mu[None, :, None, None]
    ) / sd[None, :, None, None]


def train_gate(
    patches: torch.Tensor,
    labels: torch.Tensor,
    branches: torch.Tensor,
    *,
    device,
    seed: int,
) -> Tuple[ConditionalPatchGate, torch.Tensor, torch.Tensor, List[Dict[str, float]]]:
    if len(patches) == 0:
        raise RuntimeError("No Fit224 gate patches")
    if not (
        len(patches) == len(labels) == len(branches)
    ):
        raise RuntimeError("Gate fit row mismatch")

    mu, sd = fit_normalizer(patches)

    seed_all(seed)
    model = ConditionalPatchGate(
        int(patches.shape[1])
    ).to(device)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=GATE_LR,
        weight_decay=GATE_WD,
    )

    gen = torch.Generator()
    gen.manual_seed(int(seed) + 991)

    history = []

    for ep in range(1, GATE_EPOCHS + 1):
        order = torch.randperm(
            len(patches),
            generator=gen,
        )
        model.train()

        total = 0.0
        correct = 0
        seen = 0

        for s in range(0, len(order), GATE_BATCH):
            idx = order[s:s + GATE_BATCH]
            xb = normalize_patches(
                patches[idx],
                mu,
                sd,
            ).to(device, non_blocking=True)
            yb = labels[idx].float().to(
                device, non_blocking=True
            )
            bb = branches[idx].long().to(
                device, non_blocking=True
            )

            opt.zero_grad(set_to_none=True)
            zz = model.forward_patches(xb)
            z = zz.gather(
                1,
                bb[:, None],
            )[:, 0]

            loss = F.binary_cross_entropy_with_logits(
                z,
                yb,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                5.0,
            )
            opt.step()

            total += float(loss.detach().cpu()) * len(idx)
            pred = (z.detach() >= 0).long()
            correct += int(
                (pred == yb.long()).sum().cpu()
            )
            seen += len(idx)

        row = {
            "epoch": ep,
            "loss": total / max(1, seen),
            "balanced_fit_acc": correct / max(1, seen),
        }
        history.append(row)

        if (
            ep == 1
            or ep % 3 == 0
            or ep == GATE_EPOCHS
        ):
            print(
                f"[GATE FIT] Ep{ep:02d}/{GATE_EPOCHS} "
                f"L={row['loss']:.4f} "
                f"Acc={row['balanced_fit_acc']:.4f}",
                flush=True,
            )

    return (
        model.eval(),
        mu,
        sd,
        history,
    )


# =============================================================================
# Calibration
# =============================================================================

def select_precision_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    precision_min: float,
    min_selected: int,
) -> Dict[str, Any]:
    scores = np.asarray(scores, np.float64)
    labels = np.asarray(labels, np.uint8)

    if scores.size != labels.size or scores.size == 0:
        return {
            "active": False,
            "threshold": float("inf"),
            "selected": 0,
            "tp": 0,
            "precision": float("nan"),
            "recall": 0.0,
            "reason": "EMPTY_POPULATION",
        }

    order = np.argsort(-scores, kind="mergesort")
    s = scores[order]
    y = labels[order].astype(np.int64)
    ctp = np.cumsum(y)

    # Only evaluate exact score-group ends so >=threshold semantics include ties.
    group_end = np.r_[
        np.flatnonzero(s[1:] != s[:-1]),
        len(s) - 1,
    ]
    selected = group_end + 1
    tp = ctp[group_end]
    precision = tp / np.maximum(selected, 1)
    total_pos = max(1, int(labels.sum()))
    recall = tp / total_pos

    valid = (
        (selected >= int(min_selected))
        & (precision >= float(precision_min))
    )

    if not np.any(valid):
        return {
            "active": False,
            "threshold": float("inf"),
            "selected": 0,
            "tp": 0,
            "precision": float("nan"),
            "recall": 0.0,
            "population": int(len(scores)),
            "positives": int(labels.sum()),
            "reason": (
                f"NO_THRESHOLD_WITH_PRECISION>={precision_min:.2f}"
                f"_AND_SELECTED>={min_selected}"
            ),
        }

    vi = np.flatnonzero(valid)

    # Maximize positive coverage (TP), then selected count, then stricter threshold.
    keys = [
        (
            int(tp[i]),
            int(selected[i]),
            float(s[group_end[i]]),
            int(i),
        )
        for i in vi
    ]
    _, _, _, best_i = max(keys)
    ge = int(group_end[best_i])
    thr = float(s[ge])

    chosen = scores >= thr
    actual_sel = int(chosen.sum())
    actual_tp = int(labels[chosen].sum())
    actual_precision = (
        actual_tp / actual_sel
        if actual_sel > 0
        else float("nan")
    )
    actual_recall = actual_tp / max(1, int(labels.sum()))

    if actual_sel < min_selected or actual_precision + 1e-12 < precision_min:
        raise RuntimeError(
            "Calibration tie-handling invariant failed"
        )

    return {
        "active": True,
        "threshold": thr,
        "selected": actual_sel,
        "tp": actual_tp,
        "precision": actual_precision,
        "recall": actual_recall,
        "population": int(len(scores)),
        "positives": int(labels.sum()),
        "reason": "PASS",
    }


# =============================================================================
# Gate deployment — explicitly NO GT arguments
# =============================================================================

def apply_gate_actions(
    base_logits: torch.Tensor,
    fn_score: torch.Tensor,
    fp_score: torch.Tensor,
    *,
    fn_threshold: float,
    fp_threshold: float,
    logit_margin: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Production-only action function. NO GT in signature.

    Current hard state determines branch:
        background -> FN gate only
        boundary   -> FP gate only

    No TopK, no NMS, no action budget.
    """
    z = base_logits.detach().float().clone()
    p = torch.sigmoid(z)
    raw = p >= THRESHOLD

    fn_sel = (
        (~raw)
        & torch.isfinite(fn_score)
        & (fn_score >= float(fn_threshold))
    )
    fp_sel = (
        raw
        & torch.isfinite(fp_score)
        & (fp_score >= float(fp_threshold))
    )

    z_thr = math.log(
        THRESHOLD / (1.0 - THRESHOLD)
    )
    if bool(fn_sel.any()):
        z = torch.where(
            fn_sel,
            torch.maximum(
                z,
                torch.full_like(
                    z,
                    z_thr + float(logit_margin),
                ),
            ),
            z,
        )
    if bool(fp_sel.any()):
        z = torch.where(
            fp_sel,
            torch.minimum(
                z,
                torch.full_like(
                    z,
                    z_thr - float(logit_margin),
                ),
            ),
            z,
        )

    return z, fn_sel, fp_sel


# =============================================================================
# Fit collection
# =============================================================================

@torch.no_grad()
def collect_fit_patches(
    *,
    loader,
    model,
    tap,
    base,
    device,
    args,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any], List[str]]:
    patches: List[torch.Tensor] = []
    labels: List[int] = []
    branches: List[int] = []
    rows: List[Dict[str, Any]] = []

    schema: Optional[List[str]] = None
    total_pairs = 0

    amp = device.type == "cuda"

    for batch in tqdm(
        loader,
        desc="Fit224 collect patches",
        dynamic_ncols=True,
    ):
        x = batch["image"].to(
            device,
            non_blocking=True,
        )

        tap.reset()
        with torch.autocast(
            device_type=device.type,
            enabled=amp,
        ):
            out = model(
                x,
                mask=None,
                supervision=None,
                assimilation_scale=1.0,
            )

        stack, names = build_gate_stack(
            x,
            out,
            tap,
        )

        if schema is None:
            schema = list(names)
        elif schema != list(names):
            raise RuntimeError(
                "Inference feature-stack schema drift in Fit224"
            )

        prob = torch.sigmoid(
            out["seg_logits"].float()
        ).cpu().numpy()[:, 0]
        raw = prob >= THRESHOLD
        gt = batch["mask"].cpu().numpy()[:, 0] >= 0.5

        for bi, sid0 in enumerate(batch["id"]):
            sid = str(sid0)
            rng = np.random.default_rng(
                int(args.seed)
                + int.from_bytes(
                    hashlib.sha256(
                        ("FIT|" + sid).encode()
                    ).digest()[:4],
                    "little",
                )
            )

            fn_pos, fp_pos, st = effective_small_error_masks(
                base=base,
                raw=raw[bi],
                gt=gt[bi],
                rng=rng,
                fit_cap_pixels_per_direction=
                    FIT_POSITIVE_PIXEL_CAP_PER_DIRECTION_PER_IMAGE,
            )

            matched = match_fit_points(
                prob=prob[bi],
                raw=raw[bi],
                gt=gt[bi],
                fn_pos=fn_pos,
                fp_pos=fp_pos,
                rng=rng,
            )

            if not matched:
                rows.append(
                    {
                        "id": sid,
                        **st,
                        "pairs": 0,
                    }
                )
                continue

            yy = []
            xx = []
            yy_neg = []
            xx_neg = []
            bb = []
            for m in matched:
                yy.append(m["pos_y"])
                xx.append(m["pos_x"])
                yy_neg.append(m["neg_y"])
                xx_neg.append(m["neg_x"])
                bb.append(m["branch"])

            s = stack[bi].detach()

            pp = extract_3x3_patches(
                s,
                yy,
                xx,
            ).cpu().to(torch.float16)
            pn = extract_3x3_patches(
                s,
                yy_neg,
                xx_neg,
            ).cpu().to(torch.float16)

            # Keep paired positive/negative adjacent only conceptually; training
            # shuffles globally.
            for j, branch in enumerate(bb):
                patches.append(pp[j])
                labels.append(1)
                branches.append(int(branch))

                patches.append(pn[j])
                labels.append(0)
                branches.append(int(branch))

            total_pairs += len(matched)

            rows.append(
                {
                    "id": sid,
                    **st,
                    "pairs": len(matched),
                    "FN_pairs": sum(
                        1 for m in matched
                        if int(m["branch"]) == 0
                    ),
                    "FP_pairs": sum(
                        1 for m in matched
                        if int(m["branch"]) == 1
                    ),
                }
            )

    if not patches:
        raise RuntimeError("Fit224 produced no gate training patches")

    X = torch.stack(patches, dim=0)
    y = torch.tensor(labels, dtype=torch.long)
    b = torch.tensor(branches, dtype=torch.long)

    if len(X) != 2 * total_pairs:
        raise RuntimeError("Fit paired-row invariant failed")

    summary = {
        "images": len(rows),
        "pairs": total_pairs,
        "examples": int(len(X)),
        "FN_examples": int((b == 0).sum()),
        "FP_examples": int((b == 1).sum()),
        "positive_examples": int(y.sum()),
        "negative_examples": int((y == 0).sum()),
        "feature_channels": int(X.shape[1]),
        "rows": rows,
    }
    return X, y, b, summary, list(schema or [])


# =============================================================================
# Dense scoring for Cal/Val
# =============================================================================

@torch.no_grad()
def dense_scores(
    gate,
    stack: torch.Tensor,
    mu: torch.Tensor,
    sd: torch.Tensor,
    *,
    device,
) -> torch.Tensor:
    mu_d = mu.to(
        device=device,
        dtype=torch.float32,
    )
    sd_d = sd.to(
        device=device,
        dtype=torch.float32,
    )
    x = normalize_dense(
        stack,
        mu_d,
        sd_d,
    )
    with torch.autocast(
        device_type=device.type,
        enabled=(device.type == "cuda"),
    ):
        z = gate.forward_dense(x)
    return torch.sigmoid(z.float())


@torch.no_grad()
def collect_calibration(
    *,
    loader,
    model,
    tap,
    gate,
    mu,
    sd,
    base,
    device,
    args,
    expected_schema: Sequence[str],
) -> Tuple[Dict[str, Dict[str, np.ndarray]], List[Dict[str, Any]]]:
    scores = {
        "FN": {"score": [], "label": []},
        "FP": {"score": [], "label": []},
    }
    rows = []
    amp = device.type == "cuda"

    for batch in tqdm(
        loader,
        desc="Cal56 dense calibration",
        dynamic_ncols=True,
    ):
        x = batch["image"].to(device, non_blocking=True)
        tap.reset()
        with torch.autocast(
            device_type=device.type,
            enabled=amp,
        ):
            out = model(
                x,
                mask=None,
                supervision=None,
                assimilation_scale=1.0,
            )

        stack, names = build_gate_stack(
            x, out, tap
        )
        if list(names) != list(expected_schema):
            raise RuntimeError("Cal56 feature schema drift")

        gs = dense_scores(
            gate,
            stack,
            mu,
            sd,
            device=device,
        ).cpu().numpy()

        p = torch.sigmoid(
            out["seg_logits"].float()
        ).cpu().numpy()[:, 0]
        raw = p >= THRESHOLD
        gt = batch["mask"].cpu().numpy()[:, 0] >= 0.5

        for bi, sid0 in enumerate(batch["id"]):
            sid = str(sid0)
            fn_pos, fp_pos, st = effective_small_error_masks(
                base=base,
                raw=raw[bi],
                gt=gt[bi],
                rng=None,
                fit_cap_pixels_per_direction=0,
            )

            fn_pop = ~raw[bi]
            fp_pop = raw[bi]

            scores["FN"]["score"].append(
                gs[bi, 0][fn_pop].astype(np.float32)
            )
            scores["FN"]["label"].append(
                fn_pos[fn_pop].astype(np.uint8)
            )
            scores["FP"]["score"].append(
                gs[bi, 1][fp_pop].astype(np.float32)
            )
            scores["FP"]["label"].append(
                fp_pos[fp_pop].astype(np.uint8)
            )

            rows.append(
                {
                    "id": sid,
                    **st,
                    "FN_population": int(fn_pop.sum()),
                    "FP_population": int(fp_pop.sum()),
                    "FN_positive_pixels": int(fn_pos.sum()),
                    "FP_positive_pixels": int(fp_pos.sum()),
                }
            )

    out = {}
    for k in ("FN", "FP"):
        out[k] = {
            "score": np.concatenate(
                scores[k]["score"],
                axis=0,
            ),
            "label": np.concatenate(
                scores[k]["label"],
                axis=0,
            ),
        }
    return out, rows


# =============================================================================
# Val70 deployable execution
# =============================================================================

@torch.no_grad()
def evaluate_val(
    *,
    loader,
    model,
    tap,
    gate,
    mu,
    sd,
    base,
    parent,
    gt_cache,
    device,
    thresholds,
    args,
    expected_schema,
) -> Dict[str, Any]:
    amp = device.type == "cuda"

    arms = {
        "Base": [],
        "FNOnly": [],
        "FPOnly": [],
        "Union": [],
    }

    rows = []

    totals = {
        "gt": 0,
        "Base_pred": 0,
        "Base_inter": 0,
        "FNOnly_pred": 0,
        "FNOnly_inter": 0,
        "FPOnly_pred": 0,
        "FPOnly_inter": 0,
        "Union_pred": 0,
        "Union_inter": 0,
    }

    gate_diag = {
        "FN": defaultdict(float),
        "FP": defaultdict(float),
    }

    for batch in tqdm(
        loader,
        desc="Val70 deployable gate",
        dynamic_ncols=True,
    ):
        x = batch["image"].to(device, non_blocking=True)

        tap.reset()
        with torch.autocast(
            device_type=device.type,
            enabled=amp,
        ):
            out = model(
                x,
                mask=None,
                supervision=None,
                assimilation_scale=1.0,
            )

        stack, names = build_gate_stack(
            x, out, tap
        )
        if list(names) != list(expected_schema):
            raise RuntimeError("Val70 feature schema drift")

        gscore = dense_scores(
            gate,
            stack,
            mu,
            sd,
            device=device,
        )

        z0 = out["seg_logits"].float()
        p0 = torch.sigmoid(z0)
        raw0_t = p0 >= THRESHOLD

        # PRODUCTION SELECTION: no GT passed here.
        z_union, fn_sel_t, fp_sel_t = apply_gate_actions(
            z0,
            gscore[:, 0:1],
            gscore[:, 1:2],
            fn_threshold=float(thresholds["FN"]["threshold"]),
            fp_threshold=float(thresholds["FP"]["threshold"]),
            logit_margin=FIXED_LOGIT_MARGIN,
        )

        # Matched arms use the same frozen branch thresholds.
        inf = float("inf")
        z_fn, _, _ = apply_gate_actions(
            z0,
            gscore[:, 0:1],
            gscore[:, 1:2],
            fn_threshold=float(thresholds["FN"]["threshold"]),
            fp_threshold=inf,
            logit_margin=FIXED_LOGIT_MARGIN,
        )
        z_fp, _, _ = apply_gate_actions(
            z0,
            gscore[:, 0:1],
            gscore[:, 1:2],
            fn_threshold=inf,
            fp_threshold=float(thresholds["FP"]["threshold"]),
            logit_margin=FIXED_LOGIT_MARGIN,
        )

        pred = {
            "Base": raw0_t.cpu().numpy()[:, 0],
            "FNOnly": (
                torch.sigmoid(z_fn) >= THRESHOLD
            ).cpu().numpy()[:, 0],
            "FPOnly": (
                torch.sigmoid(z_fp) >= THRESHOLD
            ).cpu().numpy()[:, 0],
            "Union": (
                torch.sigmoid(z_union) >= THRESHOLD
            ).cpu().numpy()[:, 0],
        }

        fn_sel = fn_sel_t.cpu().numpy()[:, 0]
        fp_sel = fp_sel_t.cpu().numpy()[:, 0]
        gs_np = gscore.cpu().numpy()
        gt = batch["mask"].cpu().numpy()[:, 0] >= 0.5

        for bi, sid0 in enumerate(batch["id"]):
            sid = str(sid0)
            gt_i = gt[bi]
            gt_labels = np.asarray(gt_cache[sid])

            fn_pos, fp_pos, _ = effective_small_error_masks(
                base=base,
                raw=pred["Base"][bi],
                gt=gt_i,
                rng=None,
                fit_cap_pixels_per_direction=0,
            )

            row: Dict[str, Any] = {"id": sid}

            base_raw = pred["Base"][bi]
            base_wrong = base_raw != gt_i

            for arm in ("Base", "FNOnly", "FPOnly", "Union"):
                pr = np.asarray(pred[arm][bi], bool)
                ari = float(
                    parent.fast_boundary_ari(
                        base,
                        pr,
                        gt_labels,
                    )
                )
                dice = raw_dice(pr, gt_i)
                arms[arm].append(
                    {
                        "id": sid,
                        "ARI": ari,
                        "Dice": dice,
                    }
                )
                row[f"{arm}_ARI"] = ari
                row[f"{arm}_Dice"] = dice

                totals["gt"] += (
                    int(gt_i.sum())
                    if arm == "Base"
                    else 0
                )
                totals[f"{arm}_pred"] += int(pr.sum())
                totals[f"{arm}_inter"] += int(
                    (pr & gt_i).sum()
                )

            for branch, sel, target_mask in (
                ("FN", fn_sel[bi], fn_pos),
                ("FP", fp_sel[bi], fp_pos),
            ):
                nsel = int(sel.sum())
                tp_target = int(
                    (sel & target_mask).sum()
                )
                target_n = int(target_mask.sum())

                gate_diag[branch]["selected"] += nsel
                gate_diag[branch]["target_tp"] += tp_target
                gate_diag[branch]["target_total"] += target_n

                row[f"{branch}_Selected"] = nsel
                row[f"{branch}_TargetPrecision"] = (
                    tp_target / nsel
                    if nsel > 0
                    else float("nan")
                )
                row[f"{branch}_TargetRecall"] = (
                    tp_target / target_n
                    if target_n > 0
                    else float("nan")
                )

            changed = pred["Union"][bi] != base_raw
            new_wrong = pred["Union"][bi] != gt_i
            fix = int(
                (changed & base_wrong & (~new_wrong)).sum()
            )
            harm = int(
                (changed & (~base_wrong) & new_wrong).sum()
            )

            row["Changed"] = int(changed.sum())
            row["Fix"] = fix
            row["Harm"] = harm
            row["PixelNetFix"] = fix - harm
            row["UnionGain"] = (
                row["Union_ARI"] - row["Base_ARI"]
            )
            rows.append(row)

    summary_arms = {}
    for arm, rr in arms.items():
        aris = [float(x["ARI"]) for x in rr]
        dices = [float(x["Dice"]) for x in rr]
        macro = float(np.mean(dices))

        if arm == "Base":
            gains = np.zeros(len(aris), dtype=np.float64)
        else:
            base_map = {
                x["id"]: float(x["ARI"])
                for x in arms["Base"]
            }
            gains = np.asarray(
                [
                    float(x["ARI"])
                    - base_map[x["id"]]
                    for x in rr
                ],
                dtype=np.float64,
            )

        gm, lo, hi = bootstrap_mean_ci(
            gains,
            seed=int(args.seed) + 500 + len(summary_arms),
            n_boot=int(args.bootstrap),
        )

        micro = (
            2.0 * totals[f"{arm}_inter"]
            / max(
                1,
                totals[f"{arm}_pred"]
                + totals["gt"],
            )
        )

        summary_arms[arm] = {
            "BoundaryARI": float(np.mean(aris)),
            "MacroDice": macro,
            "MicroDice": float(micro),
            "GainVsBase": gm,
            "Gain95Low": lo,
            "Gain95High": hi,
        }

    for branch in ("FN", "FP"):
        sel = int(gate_diag[branch]["selected"])
        tp = int(gate_diag[branch]["target_tp"])
        pos = int(gate_diag[branch]["target_total"])
        gate_diag[branch] = {
            "selected": sel,
            "audited_target_tp": tp,
            "audited_target_total": pos,
            "audited_target_precision": (
                tp / sel if sel > 0 else float("nan")
            ),
            "audited_target_recall": (
                tp / pos if pos > 0 else 0.0
            ),
        }

    changed = int(sum(int(r["Changed"]) for r in rows))
    fix = int(sum(int(r["Fix"]) for r in rows))
    harm = int(sum(int(r["Harm"]) for r in rows))

    return {
        "arms": summary_arms,
        "gate": gate_diag,
        "pixels": {
            "Changed": changed,
            "Fix": fix,
            "Harm": harm,
            "PixelNetFix": fix - harm,
            "FixHarmRatio": (
                fix / harm
                if harm > 0
                else float("inf")
                if fix > 0
                else float("nan")
            ),
        },
        "rows": rows,
    }


# =============================================================================
# Self-tests
# =============================================================================

def self_test() -> None:
    ids = [f"id{i:03d}" for i in range(280)]
    a, b = stable_split(ids, 3407, 0.80)
    a2, b2 = stable_split(ids, 3407, 0.80)
    if (
        len(a) != 224
        or len(b) != 56
        or a != a2
        or b != b2
    ):
        raise RuntimeError("Historical stable_split self-test failed")

    # Precision threshold.
    sc = np.asarray(
        [0.99, 0.98, 0.97, 0.8, 0.7, 0.1],
        np.float64,
    )
    yy = np.asarray(
        [1, 1, 1, 0, 0, 0],
        np.uint8,
    )
    cal = select_precision_threshold(
        sc,
        yy,
        precision_min=0.90,
        min_selected=2,
    )
    if (
        not cal["active"]
        or cal["selected"] != 3
        or abs(cal["precision"] - 1.0) > 1e-12
    ):
        raise RuntimeError("Calibration self-test failed")

    # Patch and dense outputs must be exact at center.
    torch.manual_seed(3407)
    C, H, W = 7, 9, 9
    gate = ConditionalPatchGate(C).eval()
    dense = torch.randn(1, C, H, W)
    y, x = 4, 5
    patch = extract_3x3_patches(
        dense[0],
        [y],
        [x],
    )
    with torch.no_grad():
        a = gate.forward_patches(patch)[0]
        b = gate.forward_dense(dense)[0, :, y, x]
    if not torch.allclose(a, b, atol=1e-6, rtol=1e-6):
        raise RuntimeError(
            f"Patch/dense equivalence failed: {a} vs {b}"
        )

    # Production execution function must not accept GT/evaluator.
    sig = inspect.signature(apply_gate_actions)
    if any(
        name in sig.parameters
        for name in ("gt", "mask", "evaluator", "dari")
    ):
        raise RuntimeError(
            "Production action function illegally accepts GT/evaluator"
        )

    # Direction sanity.
    zthr = math.log(THRESHOLD / (1 - THRESHOLD))
    z = torch.tensor(
        [[[[zthr - 0.1, zthr + 0.1]]]],
        dtype=torch.float32,
    )
    fn = torch.tensor([[[[0.99, 0.0]]]])
    fp = torch.tensor([[[[0.0, 0.99]]]])
    zz, fns, fps = apply_gate_actions(
        z,
        fn,
        fp,
        fn_threshold=0.9,
        fp_threshold=0.9,
        logit_margin=FIXED_LOGIT_MARGIN,
    )
    rr = torch.sigmoid(zz) >= THRESHOLD
    if not (
        bool(rr[0, 0, 0, 0])
        and not bool(rr[0, 0, 0, 1])
        and bool(fns[0, 0, 0, 0])
        and bool(fps[0, 0, 0, 1])
    ):
        raise RuntimeError("Production action direction self-test failed")

    print(
        "[FROZEN CONDITIONAL GATE SELF-TEST] PASS | "
        "Fit224Cal56Stable=True | PrecisionCalibration=True | "
        "PatchDenseEquivalent=True | SelectionNoGT=True | "
        "FNFPConditionalExecution=True | NoTopK=True",
        flush=True,
    )


# =============================================================================
# Real preflight
# =============================================================================

def preflight(
    args,
    apr,
    gp,
    parent,
    base,
) -> None:
    device = torch.device(args.device)
    ckpt = load_checkpoint(args.apr_checkpoint)
    cfg = gp.build_cfg(args, base)

    model = gp.GeometryPrimaryNet(
        base,
        parent,
        cfg,
        args,
    )
    inc = model.load_state_dict(
        extract_state_dict(ckpt),
        strict=False,
    )
    if inc.missing_keys or inc.unexpected_keys:
        raise RuntimeError("Preflight checkpoint/model mismatch")

    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    mother_sha_before = hashlib.sha256(
        b"".join(
            t.detach().cpu().numpy().tobytes()
            for _, t in sorted(model.state_dict().items())
        )
    ).hexdigest()

    tmp = (
        Path(args.root)
        / "apr_frozen_conditional_gate_runs"
        / ("preflight_" + time.strftime("%Y%m%d_%H%M%S"))
    )
    tmp.mkdir(parents=True, exist_ok=False)

    train_set, val_set, train_ids, _ = gp.build_split(
        args,
        base,
        cfg,
        tmp,
    )
    full_unaug = unwrap_dataset(val_set)
    fit_ids, _ = stable_split(
        train_ids,
        int(args.seed),
        0.80,
    )
    fit2 = subset_by_ids(full_unaug, fit_ids[:2])
    loader = base.build_val_loader(fit2, cfg)

    tap = FeatureTap(model)
    batch = next(iter(loader))
    x = batch["image"].to(device)

    tap.reset()
    # Mother forward is explicitly inference-only. Do NOT decorate the whole
    # preflight with @torch.no_grad(), because the same preflight must also
    # execute one real optimizer/backward step on the NEW gate below.
    with torch.no_grad():
        with torch.autocast(
            device_type=device.type,
            enabled=(device.type == "cuda"),
        ):
            out = model(
                x,
                mask=None,
                supervision=None,
                assimilation_scale=1.0,
            )
    stack, names = build_gate_stack(x, out, tap)

    if int(stack.shape[1]) < 32:
        raise RuntimeError(
            f"Unexpectedly small inference stack: {tuple(stack.shape)}"
        )

    # One tiny synthetic gate optimizer step; mother remains untouched.
    yy = [16, 32, 64, 96]
    xx = [16, 32, 64, 96]
    patches = extract_3x3_patches(
        stack[0],
        yy,
        xx,
    ).detach().cpu()
    mu, sd = fit_normalizer(patches)
    gate = ConditionalPatchGate(
        int(stack.shape[1])
    ).to(device)

    # FIX2: make the gate optimizer step explicitly autograd-enabled.
    # This is robust even if an outer caller accidentally enters no_grad().
    with torch.enable_grad():
        opt = torch.optim.AdamW(
            gate.parameters(),
            lr=1e-3,
        )
        xb = normalize_patches(
            patches,
            mu,
            sd,
        ).to(device)
        branches = torch.tensor(
            [0, 1, 0, 1],
            device=device,
        )
        labels = torch.tensor(
            [1.0, 0.0, 0.0, 1.0],
            device=device,
        )
        z = gate.forward_patches(xb)
        zs = z.gather(
            1,
            branches[:, None],
        )[:, 0]
        loss = F.binary_cross_entropy_with_logits(
            zs,
            labels,
        )

        if not torch.is_grad_enabled():
            raise RuntimeError(
                "FIX2 invariant failed: torch grad is not enabled inside gate preflight."
            )
        if not loss.requires_grad or loss.grad_fn is None:
            raise RuntimeError(
                "FIX2 invariant failed: gate preflight loss has no grad_fn."
            )

        opt.zero_grad(set_to_none=True)
        loss.backward()

        gate_grad = max(
            [
                float(p.grad.detach().abs().max().cpu())
                for p in gate.parameters()
                if p.grad is not None
            ]
            or [0.0]
        )
        if not (gate_grad > 0.0):
            raise RuntimeError(
                f"FIX2 invariant failed: gate gradient is zero ({gate_grad})."
            )

        opt.step()

    mother_grad = max(
        [
            float(p.grad.detach().abs().max())
            for p in model.parameters()
            if p.grad is not None
        ]
        or [0.0]
    )
    if mother_grad != 0.0:
        raise RuntimeError(
            f"Frozen mother unexpectedly received gradient: {mother_grad}"
        )

    mother_sha_after = hashlib.sha256(
        b"".join(
            t.detach().cpu().numpy().tobytes()
            for _, t in sorted(model.state_dict().items())
        )
    ).hexdigest()
    if mother_sha_before != mother_sha_after:
        raise RuntimeError("Frozen mother changed during gate preflight")

    tap.close()

    print(
        "[FROZEN CONDITIONAL GATE REAL PREFLIGHT] PASS | "
        f"FeatureChannels={stack.shape[1]} | "
        f"BRCModules={len(tap.selected_brc_modules)} | "
        f"GateParams={sum(p.numel() for p in gate.parameters())} | "
        "MotherFrozen=True | MotherGrad=0 | GateAutograd=True | GateOptimizerStep=True | "
        "DenseDeploymentPath=True",
        flush=True,
    )


# =============================================================================
# Formal run
# =============================================================================

def main_run(args, apr, gp, parent, base) -> None:
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    ckpt = load_checkpoint(args.apr_checkpoint)
    if not checkpoint_matches(ckpt):
        raise RuntimeError(
            "Selected checkpoint is not locked APR-DSPR Base-v1"
        )

    cfg = gp.build_cfg(args, base)
    seed_all(int(args.seed))

    model = gp.GeometryPrimaryNet(
        base,
        parent,
        cfg,
        args,
    )
    inc = model.load_state_dict(
        extract_state_dict(ckpt),
        strict=False,
    )
    if inc.missing_keys or inc.unexpected_keys:
        raise RuntimeError(
            f"Checkpoint/model mismatch | "
            f"missing={list(inc.missing_keys)} | "
            f"unexpected={list(inc.unexpected_keys)}"
        )

    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    run_dir = (
        Path(args.root)
        / "apr_frozen_conditional_gate_runs"
        / ("frozen_gate_" + time.strftime("%Y%m%d_%H%M%S"))
    )
    run_dir.mkdir(parents=True, exist_ok=False)

    train_set, val_set, train_ids, val_ids = gp.build_split(
        args,
        base,
        cfg,
        run_dir,
    )

    tsha = str(base.ids_hash(train_ids))
    vsha = str(base.ids_hash(val_ids))
    if tsha != TRAIN_SHA or vsha != VAL_SHA:
        raise RuntimeError(
            f"NEW350 split mismatch: {tsha} / {vsha}"
        )

    fit_ids, cal_ids = stable_split(
        train_ids,
        int(args.seed),
        0.80,
    )
    if len(fit_ids) != 224 or len(cal_ids) != 56:
        raise RuntimeError(
            f"Expected Fit224/Cal56, got {len(fit_ids)}/{len(cal_ids)}"
        )

    # Use same full AugOFF dataset underlying the project's fixed Val set.
    full_unaug = unwrap_dataset(val_set)
    fit_set = subset_by_ids(full_unaug, fit_ids)
    cal_set = subset_by_ids(full_unaug, cal_ids)

    verify_subset_order(fit_set, fit_ids)
    verify_subset_order(cal_set, cal_ids)

    fit_loader = base.build_val_loader(fit_set, cfg)
    cal_loader = base.build_val_loader(cal_set, cfg)
    val_loader = base.build_val_loader(val_set, cfg)

    parent.validate_fast_ari_regression(
        base,
        val_loader,
    )
    print(
        "[VAL CACHE] Build exact Val70 GT partitions...",
        flush=True,
    )
    gt_cache = gp.make_gt_partition_cache(
        base,
        val_loader,
    )

    tap = FeatureTap(model)

    manifest = {
        "version": VERSION,
        "checkpoint": str(args.apr_checkpoint),
        "checkpoint_sha256": sha256_file(args.apr_checkpoint),
        "checkpoint_version": str(ckpt.get("version", "")),
        "checkpoint_best": float(ckpt.get("best")),
        "checkpoint_best_epoch": int(ckpt.get("best_epoch")),
        "train_sha": tsha,
        "val_sha": vsha,
        "fit224_sha": ids_sha(fit_ids),
        "cal56_sha": ids_sha(cal_ids),
        "fit_ids": fit_ids,
        "cal_ids": cal_ids,
        "sources": {
            "apr": sha256_file(args.apr_source),
            "gp": sha256_file(args.gp_source),
            "parent": sha256_file(args.parent_source),
            "base": sha256_file(args.base_source),
        },
        "fixed": {
            "threshold": THRESHOLD,
            "max_component_size": MAX_COMPONENT_SIZE,
            "logit_margin": FIXED_LOGIT_MARGIN,
            "cal_precision": CAL_PRECISION,
            "cal_min_selected": CAL_MIN_SELECTED,
            "promotion_ari_gain": PROMOTE_ARI_GAIN,
            "brc_max_channels": BRC_MAX_CHANNELS,
            "geometry_max_channels": GEOMETRY_MAX_CHANNELS,
            "highres_max_channels": HIGHRES_MAX_CHANNELS,
            "gate_hidden": GATE_HIDDEN,
            "gate_mix": GATE_MIX,
            "gate_epochs": GATE_EPOCHS,
        },
        "contracts": {
            "MotherFrozen": True,
            "NoMotherOptimizer": True,
            "NoMotherBackward": True,
            "NoGTGateInput": True,
            "NoGTValSelection": True,
            "NoARIThresholdCalibration": True,
            "Fit224OnlyTrainsGate": True,
            "Cal56OnlyLocksThresholds": True,
            "Val70EvaluatedOnce": True,
            "NoTopK": True,
            "NoNMS": True,
            "NoActionBudget": True,
            "CurrentStateDeterminesFNvsFPBranch": True,
            "FixedActionMagnitude": True,
            "Threshold045": True,
            "ExactProjectClosingARI": True,
        },
    }

    print("=" * 204)
    print(
        "APR-DSPR FROZEN CONDITIONAL RESIDUAL GATE | "
        "FIT190 -> CAL47 -> VAL59"
    )
    print(
        f"Mother: locked APR-DSPR {EXPECTED_APR_BEST:.6f}@Ep53 | "
        "ALL mother parameters frozen"
    )
    print(
        "Gate questions: background->FN probability; boundary->FP probability. "
        "No Draw/Erase classifier."
    )
    print(
        "Inputs: RGB + STATE + BRC_STRUCT + GEOMETRY + HIGHRES | "
        "GT never enters gate input"
    )
    print(
        f"Cal rule: precision>={CAL_PRECISION:.2f}, "
        f"selected>={CAL_MIN_SELECTED}, maximize TP coverage | NO ARI tuning"
    )
    print(
        f"Action: fixed +/- threshold crossing, logit margin={FIXED_LOGIT_MARGIN:.2f} | "
        "No TopK/NMS/budget"
    )
    print(
        f"Promotion gate: Union dARI>={PROMOTE_ARI_GAIN:+.3f}, "
        "bootstrap95 low>0, Fix>Harm"
    )
    print(f"RunDir={run_dir}")
    print("=" * 204, flush=True)

    # ------------------------------------------------------------------
    # 1) Fit224 patch collection
    # ------------------------------------------------------------------
    X, y, branch, fit_summary, schema = collect_fit_patches(
        loader=fit_loader,
        model=model,
        tap=tap,
        base=base,
        device=device,
        args=args,
    )

    print(
        f"[FIT190] pairs={fit_summary['pairs']:,} "
        f"examples={fit_summary['examples']:,} "
        f"FNexamples={fit_summary['FN_examples']:,} "
        f"FPexamples={fit_summary['FP_examples']:,} "
        f"featureC={fit_summary['feature_channels']}",
        flush=True,
    )

    if int(fit_summary["pairs"]) < 1000:
        raise RuntimeError(
            "Too few Fit224 matched pairs for frozen gate audit"
        )

    # ------------------------------------------------------------------
    # 2) Fit one fixed tiny gate
    # ------------------------------------------------------------------
    gate, mu, sd, gate_hist = train_gate(
        X,
        y,
        branch,
        device=device,
        seed=int(args.seed) + 4401,
    )

    gate_path = run_dir / "frozen_conditional_gate.pt"
    torch.save(
        {
            "version": VERSION,
            "state_dict": gate.state_dict(),
            "feature_schema": schema,
            "mu": mu,
            "sd": sd,
            "gate_history": gate_hist,
        },
        gate_path,
    )

    # Release large patch cache before dense Cal/Val.
    del X, y, branch
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 3) Cal56 threshold lock
    # ------------------------------------------------------------------
    cal_data, cal_rows = collect_calibration(
        loader=cal_loader,
        model=model,
        tap=tap,
        gate=gate,
        mu=mu,
        sd=sd,
        base=base,
        device=device,
        args=args,
        expected_schema=schema,
    )

    thresholds = {}
    for bname in ("FN", "FP"):
        thresholds[bname] = select_precision_threshold(
            cal_data[bname]["score"],
            cal_data[bname]["label"],
            precision_min=CAL_PRECISION,
            min_selected=CAL_MIN_SELECTED,
        )
        print(
            f"[CAL47 {bname}] "
            f"Active={thresholds[bname]['active']} | "
            f"Thr={thresholds[bname]['threshold']:.6f} | "
            f"Sel={thresholds[bname]['selected']:,} | "
            f"Precision={thresholds[bname]['precision']:.4f} | "
            f"Recall={thresholds[bname]['recall']:.4f} | "
            f"Pos={thresholds[bname].get('positives',0):,} | "
            f"Pop={thresholds[bname].get('population',0):,}",
            flush=True,
        )

    write_json(
        run_dir / "calibration_thresholds.json",
        thresholds,
    )
    write_csv(
        run_dir / "fit224_collection.csv",
        fit_summary["rows"],
    )
    write_csv(
        run_dir / "cal56_images.csv",
        cal_rows,
    )

    # Important: thresholds are now frozen. Val70 is first touched for gate
    # execution only below (apart from the standard evaluator regression/cache).
    # ------------------------------------------------------------------
    # 4) One-shot Val70 deployment audit
    # ------------------------------------------------------------------
    val_result = evaluate_val(
        loader=val_loader,
        model=model,
        tap=tap,
        gate=gate,
        mu=mu,
        sd=sd,
        base=base,
        parent=parent,
        gt_cache=gt_cache,
        device=device,
        thresholds=thresholds,
        args=args,
        expected_schema=schema,
    )

    tap.close()

    base_ari = float(
        val_result["arms"]["Base"]["BoundaryARI"]
    )
    if abs(base_ari - EXPECTED_APR_BEST) > float(
        args.base_repro_tolerance
    ):
        raise RuntimeError(
            f"Base reproduction failed: {base_ari:.9f} "
            f"vs {EXPECTED_APR_BEST:.9f}"
        )

    union = val_result["arms"]["Union"]
    pix = val_result["pixels"]

    if (
        union["GainVsBase"] >= PROMOTE_ARI_GAIN
        and union["Gain95Low"] > 0.0
        and pix["Fix"] > pix["Harm"]
    ):
        verdict = (
            "DEPLOYABLE_MULTI_CUE_SIGNAL_CONFIRMED__"
            "NEXT_TARGET_IS_MAIN_MODEL_CONDITIONAL_DECISION_PARAMETERIZATION"
        )
    elif union["GainVsBase"] > 0.0:
        verdict = (
            "FROZEN_GATE_ONLY_MICRO_POSITIVE__"
            "INSUFFICIENT_FOR_NEW_ARCHITECTURE__STOP_BEFORE_FULL60"
        )
    else:
        verdict = (
            "MODERATE_PAIRRANK_DOES_NOT_TRANSLATE_TO_SAFE_ARI_ACTION__"
            "CLOSE_CURRENT_LOCAL_CORRECTION_FAMILY"
        )

    summary = {
        "version": VERSION,
        "base": {
            "BoundaryARI": base_ari,
            "Expected": EXPECTED_APR_BEST,
            "ReproDelta": base_ari - EXPECTED_APR_BEST,
        },
        "fit": {
            k: v
            for k, v in fit_summary.items()
            if k != "rows"
        },
        "feature_schema": schema,
        "calibration": thresholds,
        "val": {
            k: v
            for k, v in val_result.items()
            if k != "rows"
        },
        "promotion_gate": {
            "UnionGainAtLeast": PROMOTE_ARI_GAIN,
            "Bootstrap95LowPositive": True,
            "FixGreaterThanHarm": True,
        },
        "verdict": verdict,
        "run_dir": str(run_dir),
    }

    manifest["feature_schema"] = schema
    manifest["gate_params"] = int(
        sum(p.numel() for p in gate.parameters())
    )
    manifest["thresholds"] = thresholds

    write_json(run_dir / "manifest.json", manifest)
    write_json(run_dir / "summary.json", summary)
    write_csv(
        run_dir / "val70_per_image.csv",
        val_result["rows"],
    )

    print("=" * 204)
    print(
        "APR-DSPR FROZEN CONDITIONAL RESIDUAL GATE RESULT"
    )
    print(
        f"Base APR-DSPR                   : "
        f"ARI={val_result['arms']['Base']['BoundaryARI']:.6f} | "
        f"Macro={val_result['arms']['Base']['MacroDice']:.6f} | "
        f"Micro={val_result['arms']['Base']['MicroDice']:.6f}"
    )
    print(
        f"Fit224 pairs / feature channels: "
        f"{fit_summary['pairs']:,} / {fit_summary['feature_channels']}"
    )
    for bname in ("FN", "FP"):
        c = thresholds[bname]
        print(
            f"Cal56 {bname:2s} threshold           : "
            f"Active={c['active']} "
            f"Thr={c['threshold']:.6f} "
            f"Sel={c['selected']:,} "
            f"P={c['precision']:.4f} "
            f"R={c['recall']:.4f}"
        )

    for arm in ("FNOnly", "FPOnly", "Union"):
        a = val_result["arms"][arm]
        print(
            f"{arm:30s}: "
            f"ARI={a['BoundaryARI']:.6f} "
            f"Gain={a['GainVsBase']:+.6f} "
            f"CI95=[{a['Gain95Low']:+.6f},{a['Gain95High']:+.6f}] | "
            f"Macro={a['MacroDice']:.6f} "
            f"Micro={a['MicroDice']:.6f}"
        )

    for bname in ("FN", "FP"):
        g = val_result["gate"][bname]
        print(
            f"Val70 {bname:2s} audited-target gate    : "
            f"Selected={g['selected']:,} | "
            f"Precision={g['audited_target_precision']:.4f} | "
            f"Recall={g['audited_target_recall']:.4f}"
        )

    print(
        "Val70 Union raw correction       : "
        f"Changed={pix['Changed']:,} | "
        f"Fix={pix['Fix']:,} | "
        f"Harm={pix['Harm']:,} | "
        f"PixelNetFix={pix['PixelNetFix']:+,} | "
        f"Fix/Harm={pix['FixHarmRatio']:.3f}"
    )
    print(
        f"Predeclared promotion gate      : "
        f"UnionGain>={PROMOTE_ARI_GAIN:+.3f} AND CI95low>0 AND Fix>Harm"
    )
    print(f"VERDICT                         : {verdict}")
    print(f"Summary                         : {run_dir / 'summary.json'}")
    print(f"Per-image                       : {run_dir / 'val70_per_image.csv'}")
    print("=" * 204, flush=True)


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)

    p.add_argument("--root", default=r"D:\MTLUnet")
    p.add_argument(
        "--apr-source",
        default=r"D:\MTLUnet\train_unet_brc_geometry_primary_apr_dspr_full60_new296_FINAL.py",
    )
    p.add_argument(
        "--gp-source",
        default=r"D:\MTLUnet\train_unet_brc_geometry_primary_phase30_new296.py",
    )
    p.add_argument(
        "--parent-source",
        default=r"D:\MTLUnet\train_unet_brc_pbdf_flux_phase20_new296_FIX1_AMP.py",
    )
    p.add_argument(
        "--base-source",
        default=r"D:\MTLUnet\train_exact_event_guided_v7_joint24_new296_hardbarrier_base.py",
    )
    p.add_argument(
        "--apr-checkpoint",
        default=(
            r"D:\MTLUnet\unet_brc_geometry_primary_apr_dspr_runs"
            r"\apr_dspr_full60_20260920_222612\best_ari_model.pth"
        ),
    )

    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=3)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument(
        "--base-repro-tolerance",
        type=float,
        default=2e-4,
    )

    # Geometry-primary constructor compatibility.
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--weight-decay", type=float, default=3e-4)
    p.add_argument("--core-grad-clip", type=float, default=5.0)
    p.add_argument("--radius", type=int, default=6)
    p.add_argument(
        "--distance-match-sigma",
        type=float,
        default=0.60,
    )
    p.add_argument("--near-sigma", type=float, default=0.75)
    p.add_argument("--flux-weight", type=float, default=0.20)
    p.add_argument(
        "--lambda-direction",
        type=float,
        default=0.25,
    )
    p.add_argument(
        "--lambda-distance",
        type=float,
        default=0.50,
    )
    p.add_argument(
        "--lambda-boundary",
        type=float,
        default=1.00,
    )

    p.add_argument("--self-test", action="store_true")
    p.add_argument("--preflight-only", action="store_true")

    return p.parse_args()


def locked_guard(args) -> None:
    # Formal V1 has no exposed scientific knobs. Refuse quiet tuning.
    if int(args.seed) != 3407:
        raise RuntimeError("Frozen Gate V1 seed is locked to 3407")
    if int(args.batch_size) != 3:
        raise RuntimeError("Frozen Gate V1 batch-size is locked to 3")




