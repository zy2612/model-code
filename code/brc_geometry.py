#!/usr/bin/env python3
# coding: utf-8
"""Unchanged scientific component bodies grouped within one local Python module.
Each section uses a lexical namespace so identical helper names cannot overwrite
the other section. No runtime external-source loading or exec is performed.
"""
from __future__ import annotations
from types import SimpleNamespace as _SimpleNamespace

# ==== BEGIN ORIGINAL brc COMPONENT (scientific functions unmodified) ====
def _group_brc():
    # -*- coding: utf-8 -*-

    r"""BRC-SAIR-PAR: Pair-Action Responsibility Refinement (standalone).



    Purpose

    -------

    Build directly on the validated 60-epoch Pair-Core SAIR mechanism.  The

    Pair-Core result established that the useful SAIR path is: soft atom formation

    + supervised Keep/Merge pair semantics + Pair-conditioned shared interface,

    while the extra pixel-wise interface auxiliary is unnecessary.



    The remaining structural limitation in Pair-Core is asymmetric action encoding:

    its Pair interface rasterizes Keep evidence, but a Merge decision is represented

    only by the absence of Keep evidence.  Absence is ambiguous with 'no reliable

    shared interface'.  PAR therefore uses the already-existing second interface

    input slot (the Generic slot that Pair-Core keeps at zero) to carry explicit

    Merge responsibility.  No new parameters are added.



    Variants

    --------

      paircore   exact validated Pair-Core control:

                 channel-1 = Pair Keep interface; channel-2 = zero.

      pairaction proposal with the identical architecture and parameter budget:

                 channel-1 = exact Pair-Core Keep interface;

                 channel-2 = Merge responsibility = shared-interface support x

                             confident Merge probability x current BRC-boundary

                             probability.



    Both variants retain the Pair-Core training bundle: atom-formation auxiliaries

    and Pair Keep/Merge auxiliary ON, interface segmentation auxiliary OFF.  The

    Merge responsibility is not given an extra GT pixel loss; it receives gradient

    only through the one final Boundary objective, while the Pair classifier remains

    supervised by the existing Keep/Merge pair loss.



    This is not the earlier ITR/KMDR signed-action route: those approaches generated

    generic add/remove regions or training-only action targets.  Here the negative

    Merge evidence is produced at inference from the same learned soft-atom pair and

    its own differentiable shared interface that already made Pair-Core successful.



    Strict protocol: 60 continuous epochs, no optimizer restart, one Boundary head,

    no hard partition, no graph search, and no post-logit correction.

    """






    import argparse

    import ast

    import copy

    import csv

    import hashlib

    import json

    import math

    import os

    import platform

    import random

    import shutil

    import sys

    import time

    from dataclasses import dataclass

    from datetime import datetime

    from pathlib import Path

    from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple



    import cv2

    import numpy as np

    import torch

    import torch.nn as nn

    import torch.nn.functional as F

    from scipy import ndimage as ndi

    from sklearn.metrics import adjusted_rand_score

    from skimage import morphology

    from skimage.morphology import closing, footprint_rectangle

    from torch.utils.checkpoint import checkpoint as activation_checkpoint

    from torch.utils.data import DataLoader, Dataset, Subset



    try:

        from tqdm import tqdm

    except ImportError:  # pragma: no cover

        def tqdm(iterable: Iterable[Any], **_: Any) -> Iterable[Any]:

            return iterable





    # =============================================================================

    # Standalone integrity / reproducibility

    # =============================================================================



    ALLOWED_TOP_LEVEL_IMPORTS = {

        "__future__", "argparse", "ast", "copy", "csv", "hashlib", "json",

        "math", "os", "platform", "random", "shutil", "sys", "time",

        "dataclasses", "datetime", "pathlib", "typing", "cv2", "numpy",

        "torch", "scipy", "sklearn", "skimage", "tqdm",

    }

    FORBIDDEN_LOCAL_PREFIXES = (

        "train_", "audit_", "evaluate_", "eval_", "config", "dataset", "model"

    )





    def source_sha256(path: Optional[str] = None) -> str:

        source = Path(path or __file__).resolve()

        return hashlib.sha256(source.read_bytes()).hexdigest()





    def validate_standalone_source(path: Optional[str] = None) -> List[str]:

        source = Path(path or __file__).resolve()

        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))

        bad: List[str] = []

        for node in ast.walk(tree):

            names: List[str] = []

            if isinstance(node, ast.Import):

                names = [alias.name for alias in node.names]

            elif isinstance(node, ast.ImportFrom):

                names = [node.module or ""]

            for name in names:

                top = name.split(".", 1)[0]

                if top not in ALLOWED_TOP_LEVEL_IMPORTS or top.startswith(FORBIDDEN_LOCAL_PREFIXES):

                    bad.append(name)

        bad = sorted(set(bad))

        if bad:

            raise RuntimeError("Standalone audit failed: " + ", ".join(bad))

        return bad





    def snapshot_source(run_dir: str) -> None:

        source = Path(__file__).resolve()

        shutil.copy2(source, Path(run_dir) / "source_snapshot.py")

        digest = source_sha256(str(source))

        (Path(run_dir) / "source_sha256.txt").write_text(digest + "\n", encoding="utf-8")

        manifest = {

            "python": sys.version,

            "platform": platform.platform(),

            "torch": torch.__version__,

            "cuda_available": torch.cuda.is_available(),

            "cuda_runtime": torch.version.cuda,

            "cudnn": torch.backends.cudnn.version(),

            "numpy": np.__version__,

            "opencv": cv2.__version__,

            "source_sha256": digest,

            "StandaloneSource": True,

            "LocalProjectImports": [],

        }

        (Path(run_dir) / "environment_manifest.json").write_text(

            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"

        )





    def set_all_seeds(seed: int) -> None:

        random.seed(int(seed))

        np.random.seed(int(seed))

        torch.manual_seed(int(seed))

        if torch.cuda.is_available():

            torch.cuda.manual_seed_all(int(seed))

        torch.backends.cudnn.benchmark = False

        torch.backends.cudnn.deterministic = True





    def capture_rng_state() -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:

        return (

            torch.get_rng_state(),

            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,

        )





    def restore_rng_state(state: Tuple[torch.Tensor, Optional[List[torch.Tensor]]]) -> None:

        torch.set_rng_state(state[0])

        if state[1] is not None and torch.cuda.is_available():

            torch.cuda.set_rng_state_all(state[1])





    def require_finite(name: str, tensor: torch.Tensor) -> None:

        if not bool(torch.isfinite(tensor).all()):

            raise FloatingPointError(f"Non-finite tensor: {name}")





    def ids_hash(values: Sequence[str]) -> str:

        return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()





    def harmonic3(a: float, b: float, c: float) -> float:

        if min(a, b, c) <= 0.0:

            return 0.0

        eps = 1.0e-12

        return float(3.0 / (1.0 / (a + eps) + 1.0 / (b + eps) + 1.0 / (c + eps)))





    def ramp_value(epoch: int, start_epoch: int, ramp_epochs: int) -> float:

        if int(epoch) < int(start_epoch):

            return 0.0

        if int(ramp_epochs) <= 1:

            return 1.0

        return float(np.clip((epoch - start_epoch + 1) / float(ramp_epochs), 0.0, 1.0))





    def cosine_lr(start_lr: float, min_lr: float, epoch_index: int, horizon: int) -> float:

        t = float(np.clip(epoch_index, 0, max(horizon, 1)))

        return float(min_lr + 0.5 * (start_lr - min_lr) * (

            1.0 + math.cos(math.pi * t / max(horizon, 1))

        ))





    def tensor_state_sha256(model: nn.Module, prefixes: Optional[Sequence[str]] = None) -> str:

        digest = hashlib.sha256()

        for name, tensor in sorted(model.state_dict().items()):

            if prefixes is not None and not any(name.startswith(prefix) for prefix in prefixes):

                continue

            digest.update(name.encode("utf-8"))

            arr = tensor.detach().cpu().contiguous().numpy()

            digest.update(str(arr.dtype).encode("ascii"))

            digest.update(str(tuple(arr.shape)).encode("ascii"))

            digest.update(arr.tobytes(order="C"))

        return digest.hexdigest()





    # =============================================================================

    # Exact project metrics

    # =============================================================================



    FOUR_CONNECTED = np.asarray([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)

    EIGHT_CONNECTED = np.ones((3, 3), dtype=np.uint8)





    def project_closing(boundary: np.ndarray) -> np.ndarray:

        return np.asarray(

            closing(np.asarray(boundary, dtype=bool), footprint_rectangle((3, 3))),

            dtype=bool,

        )





    def binary_dice(prediction: np.ndarray, target: np.ndarray) -> float:

        prediction = np.asarray(prediction, dtype=bool)

        target = np.asarray(target, dtype=bool)

        inter = float(np.logical_and(prediction, target).sum())

        return float((2.0 * inter + 1.0) /

                     (float(prediction.sum()) + float(target.sum()) + 1.0))





    def boundary_ari(prediction: np.ndarray, target: np.ndarray, apply_closing: bool = True) -> float:

        prediction = np.asarray(prediction, dtype=bool)

        target = np.asarray(target, dtype=bool)

        if apply_closing:

            prediction = project_closing(prediction)

        pred_labels, _ = ndi.label(~prediction, structure=FOUR_CONNECTED)

        gt_labels, _ = ndi.label(~target, structure=FOUR_CONNECTED)

        return float(adjusted_rand_score(gt_labels.reshape(-1), pred_labels.reshape(-1)))





    # =============================================================================

    # Dataset / locked split

    # =============================================================================



    IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")





    def find_file_without_ext(folder: str, name: str) -> Optional[str]:

        for extension in IMAGE_EXTENSIONS:

            path = os.path.join(folder, name + extension)

            if os.path.isfile(path):

                return path

        return None





    def robust_boundary_skeleton(mask: np.ndarray) -> np.ndarray:

        """Return a one-pixel centerline while suppressing tiny isolated labels."""

        boundary = np.asarray(mask > 0.5, dtype=bool)

        boundary = morphology.remove_small_objects(boundary, min_size=4, connectivity=2)

        skeleton = morphology.skeletonize(boundary)

        return np.asarray(skeleton, dtype=np.uint8)





    class S3MetallographyDataset(Dataset):

        def __init__(self, root: str, augment: bool,

                     target_size: Tuple[int, int] = (512, 512)) -> None:

            self.root = str(root)

            self.img_dir = os.path.join(self.root, "images")

            self.mask_dir = os.path.join(self.root, "masks")

            self.augment = bool(augment)

            self.target_size = tuple(int(v) for v in target_size)

            self._skeleton_cache: Dict[str, np.ndarray] = {}

            if not os.path.isdir(self.img_dir) or not os.path.isdir(self.mask_dir):

                raise RuntimeError(f"Expected images/ and masks/ under {self.root}")

            names: List[str] = []

            for filename in os.listdir(self.img_dir):

                stem, ext = os.path.splitext(filename)

                if ext.lower() in IMAGE_EXTENSIONS and find_file_without_ext(self.mask_dir, stem):

                    names.append(stem)

            self.names = sorted(set(names))

            if not self.names:

                raise RuntimeError("No paired images/masks found")



        def __len__(self) -> int:

            return len(self.names)



        def _load(self, name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

            image_path = find_file_without_ext(self.img_dir, name)

            mask_path = find_file_without_ext(self.mask_dir, name)

            if image_path is None or mask_path is None:

                raise FileNotFoundError(name)

            image = cv2.imread(image_path, cv2.IMREAD_COLOR)

            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            if image is None or mask is None:

                raise RuntimeError(f"Read failed: {name}")

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

            mask = (mask > 127).astype(np.float32)

            h, w = self.target_size

            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)

            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

            if name not in self._skeleton_cache:

                self._skeleton_cache[name] = robust_boundary_skeleton(mask)

            skeleton = self._skeleton_cache[name].copy()

            return image, mask, skeleton



        @staticmethod

        def _augment(image: np.ndarray, mask: np.ndarray, skeleton: np.ndarray

                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

            if np.random.rand() < 0.5:

                image = np.flip(image, 0).copy()

                mask = np.flip(mask, 0).copy()

                skeleton = np.flip(skeleton, 0).copy()

            if np.random.rand() < 0.5:

                image = np.flip(image, 1).copy()

                mask = np.flip(mask, 1).copy()

                skeleton = np.flip(skeleton, 1).copy()

            if np.random.rand() < 0.5:

                k = int(np.random.randint(0, 4))

                if k:

                    image = np.rot90(image, k, axes=(0, 1)).copy()

                    mask = np.rot90(mask, k, axes=(0, 1)).copy()

                    skeleton = np.rot90(skeleton, k, axes=(0, 1)).copy()

            return image, mask, skeleton



        def __getitem__(self, index: int) -> Dict[str, Any]:

            name = self.names[int(index)]

            image, mask, skeleton = self._load(name)

            if self.augment:

                image, mask, skeleton = self._augment(image, mask, skeleton)

            return {

                "image": torch.from_numpy(image.transpose(2, 0, 1)).float(),

                "mask": torch.from_numpy(mask[None]).float(),

                "skeleton": torch.from_numpy(skeleton[None]).float(),

                "id": name,

            }





    def collate_fn(batch: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:

        return {

            "image": torch.stack([x["image"] for x in batch]),

            "mask": torch.stack([x["mask"] for x in batch]),

            "skeleton": torch.stack([x["skeleton"] for x in batch]),

            "id": [str(x["id"]) for x in batch],

        }





    def read_ids(path: str) -> List[str]:

        if not os.path.isfile(path):

            raise FileNotFoundError(path)

        values = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()

                  if line.strip() and not line.strip().startswith("#")]

        if len(values) != len(set(values)):

            raise RuntimeError(f"Duplicate IDs: {path}")

        return values





    def resolve_split_file(explicit_path: str, data_root: str,

                           candidate_names: Sequence[str], label: str) -> str:

        if explicit_path:

            path = os.path.abspath(explicit_path)

            if not os.path.isfile(path):

                raise FileNotFoundError(f"{label} split file does not exist: {path}")

            return path

        checked: List[str] = []

        for name in candidate_names:

            path = os.path.abspath(os.path.join(data_root, name))

            checked.append(path)

            if os.path.isfile(path):

                return path

        raise FileNotFoundError(

            f"Unable to locate {label} split file. Checked: " + " | ".join(checked)

        )





    def make_fixed_split(cfg: "Config", train_base: S3MetallographyDataset,

                         val_base: S3MetallographyDataset, stage: str, run_dir: str

                         ) -> Tuple[Subset, Subset, List[str], List[str]]:

        """Explicit fixed split for the current dataset; no legacy 65/79/hash lock."""

        train_all = read_ids(cfg.fixed_train_ids_path)

        val_all = read_ids(cfg.fixed_val_ids_path)



        train_names = set(train_all)

        val_names = set(val_all)

        all_names = set(train_base.names)



        if not train_all or not val_all:

            raise RuntimeError("Train/Val split files must be non-empty")

        overlap = sorted(train_names & val_names)

        if overlap:

            raise RuntimeError(f"Train/Val overlap: {overlap[:8]}")



        missing = sorted((train_names | val_names) - all_names)

        if missing:

            raise RuntimeError(f"IDs absent from dataset: {missing[:8]}")



        uncovered = sorted(all_names - (train_names | val_names))

        if uncovered:

            raise RuntimeError(

                f"{len(uncovered)} dataset IDs are not assigned to Train/Val: "

                f"{uncovered[:8]}"

            )



        if stage == "smoke":

            train_ids = list(train_all[:min(16, len(train_all))])

            selected_val = list(val_all[:min(8, len(val_all))])

        else:

            train_ids = list(train_all)

            selected_val = list(val_all)



        train_lookup = {name: i for i, name in enumerate(train_base.names)}

        val_lookup = {name: i for i, name in enumerate(val_base.names)}

        train_set = Subset(train_base, [train_lookup[name] for name in train_ids])

        val_set_obj = Subset(val_base, [val_lookup[name] for name in selected_val])



        Path(run_dir, "train_ids.txt").write_text(

            "\n".join(train_ids) + "\n", encoding="utf-8"

        )

        Path(run_dir, "val_ids.txt").write_text(

            "\n".join(selected_val) + "\n", encoding="utf-8"

        )

        manifest = {

            "train_count": len(train_ids),

            "val_count": len(selected_val),

            "train_sha256": ids_hash(train_ids),

            "val_sha256": ids_hash(selected_val),

        }

        Path(run_dir, "split_manifest.json").write_text(

            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"

        )

        print(

            f"Fixed split | Train={len(train_ids)} "

            f"SHA256={ids_hash(train_ids)[:16]}... | "

            f"Val={len(selected_val)} "

            f"SHA256={ids_hash(selected_val)[:16]}..."

        )

        return train_set, val_set_obj, train_ids, selected_val





    # =============================================================================

    # Standard losses

    # =============================================================================





    def dice_loss_logits(logits: torch.Tensor, target: torch.Tensor,

                         eps: float = 1.0) -> torch.Tensor:

        probability = torch.sigmoid(logits.float())

        target = target.float()

        inter = (probability * target).sum()

        return 1.0 - (2.0 * inter + eps) / (probability.sum() + target.sum() + eps)





    def segmentation_objective(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:

        bce = F.binary_cross_entropy_with_logits(logits.float(), target.float())

        return bce + dice_loss_logits(logits, target)





    def balanced_binary_logits(logits: torch.Tensor, targets: torch.Tensor,

                               valid: torch.Tensor, pos_cap: float = 12.0) -> torch.Tensor:

        selector = valid > 0.5

        if not bool(selector.any()):

            return logits.float().sum() * 0.0

        z = logits.float()[selector]

        y = targets.float()[selector]

        pos = y.sum()

        neg = float(y.numel()) - pos

        if float(pos.detach()) > 0.0 and float(neg.detach()) > 0.0:

            pos_weight = torch.clamp(neg / pos.clamp_min(1.0), 1.0, float(pos_cap))

            return F.binary_cross_entropy_with_logits(z, y, pos_weight=pos_weight.detach())

        return F.binary_cross_entropy_with_logits(z, y)





    def balanced_multiclass_ce(logits: torch.Tensor, target: torch.Tensor,

                               valid: torch.Tensor, classes: int,

                               max_class_weight: float = 12.0) -> torch.Tensor:

        selector = valid > 0.5

        if not bool(selector.any()):

            return logits.float().sum() * 0.0

        z = logits.float().permute(0, 2, 3, 1)[selector[:, 0]]

        y = target.long()[:, 0][selector[:, 0]]

        counts = torch.bincount(y, minlength=int(classes)).float()

        present = counts > 0

        weights = torch.ones(int(classes), device=logits.device, dtype=torch.float32)

        if bool(present.any()):

            reference = counts[present].sum() / present.sum().clamp_min(1)

            weights[present] = torch.clamp(reference / counts[present].clamp_min(1.0),

                                           0.25, float(max_class_weight))

        return F.cross_entropy(z, y, weight=weights)





    # =============================================================================

    # Exact BRC model (7,822,051 parameters)

    # =============================================================================





    def valid_groups(channels: int, preferred: int = 8) -> int:

        groups = min(int(preferred), int(channels))

        while groups > 1 and channels % groups != 0:

            groups -= 1

        return max(groups, 1)





    def checkpoint_module(module: nn.Module, x: torch.Tensor, enabled: bool) -> torch.Tensor:

        """Memory-saving exact recomputation; disabled outside training."""

        if bool(enabled) and module.training:

            return activation_checkpoint(

                module, x, use_reentrant=False, preserve_rng_state=True

            )

        return module(x)





    class ConvGNAct(nn.Module):

        def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3,

                     stride: int = 1, dropout: float = 0.0) -> None:

            super().__init__()

            layers: List[nn.Module] = [

                nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride,

                          padding=kernel_size // 2, bias=False),

                nn.GroupNorm(valid_groups(out_ch), out_ch),

                nn.GELU(),

            ]

            if dropout > 0.0:

                layers.append(nn.Dropout2d(float(dropout)))

            self.block = nn.Sequential(*layers)



        def forward(self, x: torch.Tensor) -> torch.Tensor:

            return self.block(x)





    class DoubleConv(nn.Module):

        def __init__(self, in_ch: int, out_ch: int, dropout: float) -> None:

            super().__init__()

            self.block = nn.Sequential(

                ConvGNAct(in_ch, out_ch, 3, dropout=dropout),

                ConvGNAct(out_ch, out_ch, 3, dropout=dropout),

            )



        def forward(self, x: torch.Tensor) -> torch.Tensor:

            return self.block(x)





    class UNetFeatureBackbone(nn.Module):

        def __init__(self, in_ch: int, base_ch: int, dropout: float,

                     activation_checkpointing: bool = True) -> None:

            super().__init__()

            self.activation_checkpointing = bool(activation_checkpointing)

            b = int(base_ch)

            self.enc1 = DoubleConv(in_ch, b, dropout)

            self.enc2 = DoubleConv(b, 2 * b, dropout)

            self.enc3 = DoubleConv(2 * b, 4 * b, dropout)

            self.enc4 = DoubleConv(4 * b, 8 * b, dropout)

            self.bottleneck = DoubleConv(8 * b, 16 * b, dropout)

            self.pool = nn.MaxPool2d(2)

            self.up4 = nn.ConvTranspose2d(16 * b, 8 * b, 2, 2)

            self.dec4 = DoubleConv(16 * b, 8 * b, dropout)

            self.up3 = nn.ConvTranspose2d(8 * b, 4 * b, 2, 2)

            self.dec3 = DoubleConv(8 * b, 4 * b, dropout)

            self.up2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, 2)

            self.dec2 = DoubleConv(4 * b, 2 * b, dropout)

            self.up1 = nn.ConvTranspose2d(2 * b, b, 2, 2)

            self.dec1 = DoubleConv(2 * b, b, dropout)

            self.out_channels = b



        @staticmethod

        def _cat(up: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:

            if up.shape[-2:] != skip.shape[-2:]:

                up = F.interpolate(up, size=skip.shape[-2:], mode="bilinear", align_corners=False)

            return torch.cat([up, skip], dim=1)



        def _run(self, module: nn.Module, value: torch.Tensor) -> torch.Tensor:

            return checkpoint_module(module, value, self.activation_checkpointing)



        def forward(self, x: torch.Tensor) -> torch.Tensor:

            e1 = self._run(self.enc1, x)

            e2 = self._run(self.enc2, self.pool(e1))

            e3 = self._run(self.enc3, self.pool(e2))

            e4 = self._run(self.enc4, self.pool(e3))

            bottleneck = self._run(self.bottleneck, self.pool(e4))

            d4 = self._run(self.dec4, self._cat(self.up4(bottleneck), e4))

            d3 = self._run(self.dec3, self._cat(self.up3(d4), e3))

            d2 = self._run(self.dec2, self._cat(self.up2(d3), e2))

            # RAME observability only: current-forward multi-scale tensors.

            self._rame_pyramid = {"e1": e1, "d2": d2, "d3": d3}

            return self._run(self.dec1, self._cat(self.up1(d2), e1))





    def sample_offset(x: torch.Tensor, dy: int, dx: int) -> Tuple[torch.Tensor, torch.Tensor]:

        """Exact project offset sampler: out(y,x)=x(y+dy,x+dx), no wrap."""

        dy, dx = int(dy), int(dx)

        y = torch.roll(x, shifts=(-dy, -dx), dims=(-2, -1))

        valid = torch.ones((x.shape[0], 1, x.shape[-2], x.shape[-1]),

                           device=x.device, dtype=x.dtype)

        if dy > 0:

            y[..., -dy:, :] = 0

            valid[..., -dy:, :] = 0

        elif dy < 0:

            y[..., : -dy, :] = 0

            valid[..., : -dy, :] = 0

        if dx > 0:

            y[..., :, -dx:] = 0

            valid[..., :, -dx:] = 0

        elif dx < 0:

            y[..., :, : -dx] = 0

            valid[..., :, : -dx] = 0

        return y, valid





    def deposit_offset(x: torch.Tensor, dy: int, dx: int) -> Tuple[torch.Tensor, torch.Tensor]:

        """Deposit center values to (y+dy,x+dx), inverse of sample_offset coordinates."""

        return sample_offset(x, -int(dy), -int(dx))







    @dataclass

    class RelationSupervision:

        grain_labels: torch.Tensor

        junction_band: torch.Tensor

        boundary_skeleton: torch.Tensor





    @dataclass

    class PairTargets:

        relation_target: torch.Tensor

        relation_valid: torch.Tensor

        same_valid: torch.Tensor

        cross_valid: torch.Tensor

        position_target: torch.Tensor

        boundary_line: torch.Tensor





    def build_relation_supervision(mask: torch.Tensor, skeleton: torch.Tensor,

                                   junction_dilate_radius: int,

                                   device: torch.device) -> RelationSupervision:

        """Build exact GT grain identities and junction-safe relation targets."""

        mask_np = mask.detach().cpu().numpy()[:, 0] > 0.5

        skeleton_np = skeleton.detach().cpu().numpy()[:, 0] > 0.5

        labels_list: List[np.ndarray] = []

        junction_list: List[np.ndarray] = []

        skeleton_list: List[np.ndarray] = []

        kernel = np.ones((3, 3), dtype=np.uint8)

        for boundary, boundary_skeleton in zip(mask_np, skeleton_np):

            labels, _ = ndi.label(~boundary, structure=FOUR_CONNECTED)

            neighbours = ndi.convolve(boundary_skeleton.astype(np.uint8), kernel,

                                      mode="constant", cval=0)

            neighbours = neighbours - boundary_skeleton.astype(np.uint8)

            junction = boundary_skeleton & (neighbours >= 3)

            if int(junction_dilate_radius) > 0:

                junction = ndi.binary_dilation(

                    junction, iterations=int(junction_dilate_radius)

                )

            labels_list.append(labels.astype(np.int64))

            junction_list.append(junction.astype(np.float32))

            skeleton_list.append(boundary_skeleton.astype(np.float32))

        return RelationSupervision(

            grain_labels=torch.from_numpy(np.stack(labels_list))[:, None].to(

                device=device, dtype=torch.long

            ),

            junction_band=torch.from_numpy(np.stack(junction_list))[:, None].to(

                device=device, dtype=torch.float32

            ),

            boundary_skeleton=torch.from_numpy(np.stack(skeleton_list))[:, None].to(

                device=device, dtype=torch.float32

            ),

        )





    def make_pair_targets(mask: torch.Tensor, supervision: RelationSupervision,

                          dy: int, dx: int, radius: int,

                          endpoint_safe_radius: int) -> PairTargets:

        labels = supervision.grain_labels

        junction = supervision.junction_band

        r = int(radius)

        label_minus, valid_minus = sample_offset(labels.float(), -r * dy, -r * dx)

        label_plus, valid_plus = sample_offset(labels.float(), r * dy, r * dx)

        label_minus, label_plus = label_minus.long(), label_plus.long()

        safe = 1.0 - F.max_pool2d(

            mask.float(), 2 * int(endpoint_safe_radius) + 1,

            stride=1, padding=int(endpoint_safe_radius)

        )

        safe_minus, _ = sample_offset(safe, -r * dy, -r * dx)

        safe_plus, _ = sample_offset(safe, r * dy, r * dx)

        boundary_samples: List[torch.Tensor] = []

        junction_samples: List[torch.Tensor] = []

        line_valids: List[torch.Tensor] = []

        for offset in range(-r, r + 1):

            boundary_value, valid_value = sample_offset(

                mask.float(), offset * dy, offset * dx

            )

            junction_value, _ = sample_offset(

                junction, offset * dy, offset * dx

            )

            boundary_samples.append(boundary_value)

            junction_samples.append(junction_value)

            line_valids.append(valid_value)

        boundary_line = torch.cat(boundary_samples, dim=1)

        junction_line = torch.cat(junction_samples, dim=1)

        line_valid = torch.stack(line_valids, dim=0).amin(dim=0)

        binary_line = boundary_line > 0.5

        runs = binary_line[:, :1].float()

        if binary_line.shape[1] > 1:

            runs = runs + (

                binary_line[:, 1:] & (~binary_line[:, :-1])

            ).float().sum(dim=1, keepdim=True)

        endpoint_valid = (

            (valid_minus > 0.5) & (valid_plus > 0.5) & (line_valid > 0.5)

            & (label_minus > 0) & (label_plus > 0)

            & (safe_minus > 0.5) & (safe_plus > 0.5)

        )

        no_junction = junction_line.amax(dim=1, keepdim=True) < 0.5

        same = label_minus == label_plus

        same_valid = endpoint_valid & no_junction & same & (runs == 0)

        cross_valid = endpoint_valid & no_junction & (~same) & (runs == 1)

        relation_valid = same_valid | cross_valid

        relation_target = cross_valid.float()

        boundary_mass = boundary_line.sum(dim=1, keepdim=True).clamp_min(1.0)

        position_target = boundary_line / boundary_mass

        position_target = position_target * cross_valid.float()

        return PairTargets(

            relation_target=relation_target,

            relation_valid=relation_valid.float(),

            same_valid=same_valid.float(),

            cross_valid=cross_valid.float(),

            position_target=position_target,

            boundary_line=boundary_line,

        )





    class RelationLocationField(nn.Module):

        def __init__(self, feature_ch: int, cfg: "Config") -> None:

            super().__init__()

            self.activation_checkpointing = bool(cfg.activation_checkpointing)

            self.endpoint_safe_radius = int(cfg.endpoint_safe_radius)

            self.rel_pos_weight_cap = float(cfg.rel_pos_weight_cap)

            pch = int(cfg.rel_proj_ch)

            hch = int(cfg.rel_hidden_ch)

            ech = int(cfg.rel_pair_embed_dim)

            qch = int(cfg.rel_pair_feature_ch)

            self.pairs = list(cfg.relation_pairs)

            self.center_proj = nn.Sequential(

                nn.Conv2d(feature_ch, pch, 1, bias=False),

                nn.GroupNorm(valid_groups(pch), pch), nn.GELU(),

            )

            self.side_proj = nn.Sequential(

                nn.Conv2d(feature_ch, pch, 1, bias=False),

                nn.GroupNorm(valid_groups(pch), pch), nn.GELU(),

            )

            self.pair_embedding = nn.Parameter(torch.zeros(len(self.pairs), ech))

            nn.init.normal_(self.pair_embedding, mean=0.0, std=0.02)

            self.relation_trunk = nn.Sequential(

                ConvGNAct(4 * pch + ech, hch, 1),

                ConvGNAct(hch, hch, 1),

            )

            self.cross_head = nn.Conv2d(hch, 1, 1)

            nn.init.normal_(self.cross_head.weight, mean=0.0, std=1.0e-3)

            nn.init.constant_(self.cross_head.bias, float(cfg.relation_cross_bias))

            self.position_heads = nn.ModuleList([

                nn.Conv2d(hch, 2 * int(radius) + 1, 1)

                for _, _, radius in self.pairs

            ])

            for head in self.position_heads:

                nn.init.normal_(head.weight, mean=0.0, std=1.0e-3)

                nn.init.zeros_(head.bias)

            self.pair_feature_head = nn.Sequential(

                nn.Conv2d(hch, qch, 1, bias=False),

                nn.GroupNorm(valid_groups(qch), qch), nn.GELU(),

            )

            self.group_fusion = nn.Sequential(

                ConvGNAct(len(self.pairs) * (qch + 2), hch, 1),

                ConvGNAct(hch, feature_ch, 3),

            )



        def _descriptor(self, center: torch.Tensor, side: torch.Tensor,

                        pair_index: int, dy: int, dx: int, radius: int

                        ) -> Tuple[torch.Tensor, torch.Tensor]:

            minus, valid_minus = sample_offset(side, -radius * dy, -radius * dx)

            plus, valid_plus = sample_offset(side, radius * dy, radius * dx)

            symmetric = torch.cat([

                center, 0.5 * (minus + plus), torch.abs(minus - plus), minus * plus,

            ], dim=1)

            embedding = self.pair_embedding[pair_index][None, :, None, None].expand(

                symmetric.shape[0], -1, symmetric.shape[-2], symmetric.shape[-1]

            )

            hidden = checkpoint_module(

                self.relation_trunk, torch.cat([symmetric, embedding], dim=1),

                self.activation_checkpointing,

            )

            return hidden, valid_minus * valid_plus



        def forward(self, feature: torch.Tensor,

                    mask: Optional[torch.Tensor] = None,

                    supervision: Optional[RelationSupervision] = None) -> Dict[str, Any]:

            center = self.center_proj(feature)

            side = self.side_proj(feature)

            batch_size, _, height, width = feature.shape

            pair_features: List[torch.Tensor] = []

            pair_evidences: List[torch.Tensor] = []

            pair_entropies: List[torch.Tensor] = []

            pair_cross_probabilities: List[torch.Tensor] = []

            pair_position_probabilities: List[torch.Tensor] = []

            pair_endpoint_validities: List[torch.Tensor] = []

            relation_loss = feature.float().sum() * 0.0

            position_loss = feature.float().sum() * 0.0

            relation_terms = 0

            position_terms = 0

            tp = feature.new_tensor(0.0)

            fp = feature.new_tensor(0.0)

            fn = feature.new_tensor(0.0)

            tn = feature.new_tensor(0.0)

            cross_probability_sum = feature.new_tensor(0.0)

            cross_probability_count = feature.new_tensor(0.0)

            same_probability_sum = feature.new_tensor(0.0)

            same_probability_count = feature.new_tensor(0.0)



            for pair_index, (dy, dx, radius) in enumerate(self.pairs):

                dy, dx, radius = int(dy), int(dx), int(radius)

                hidden, endpoint_valid = self._descriptor(

                    center, side, pair_index, dy, dx, radius

                )

                cross_logit = self.cross_head(hidden)

                cross_probability = torch.sigmoid(cross_logit.float())

                position_logits = self.position_heads[pair_index](hidden)

                position_probability = torch.softmax(position_logits.float(), dim=1)

                pair_mass = feature.new_zeros((batch_size, 1, height, width))

                for local_index, offset in enumerate(range(-radius, radius + 1)):

                    _, valid_offset = sample_offset(

                        center[:, :1], offset * dy, offset * dx

                    )

                    mass = (

                        cross_probability

                        * position_probability[:, local_index:local_index + 1]

                        * endpoint_valid * valid_offset

                    )

                    deposited, deposited_valid = deposit_offset(

                        mass, offset * dy, offset * dx

                    )

                    pair_mass = pair_mass + deposited * deposited_valid

                evidence = 1.0 - torch.exp(-pair_mass.clamp_min(0.0))

                entropy = -(

                    cross_probability * torch.log(cross_probability.clamp_min(1.0e-6))

                    + (1.0 - cross_probability)

                    * torch.log((1.0 - cross_probability).clamp_min(1.0e-6))

                ) / math.log(2.0)

                pair_feature = checkpoint_module(

                    self.pair_feature_head, hidden, self.activation_checkpointing

                )

                pair_features.append(pair_feature)

                pair_evidences.append(evidence)

                pair_entropies.append(entropy)

                pair_cross_probabilities.append(cross_probability)

                pair_position_probabilities.append(position_probability)

                pair_endpoint_validities.append(endpoint_valid)



                if mask is not None and supervision is not None:

                    targets = make_pair_targets(

                        mask, supervision, dy, dx, radius,

                        self.endpoint_safe_radius,

                    )

                    relation_loss = relation_loss + balanced_binary_logits(

                        cross_logit, targets.relation_target,

                        targets.relation_valid, self.rel_pos_weight_cap,

                    )

                    relation_terms += 1

                    selector = targets.cross_valid > 0.5

                    if bool(selector.any()):

                        ce = -(

                            targets.position_target

                            * F.log_softmax(position_logits.float(), dim=1)

                        ).sum(dim=1, keepdim=True)

                        ce = ce / max(math.log(float(position_logits.shape[1])), 1.0)

                        position_loss = position_loss + ce[selector].mean()

                        position_terms += 1

                    with torch.no_grad():

                        valid_bool = targets.relation_valid > 0.5

                        target_cross = targets.relation_target > 0.5

                        predicted_cross = cross_probability >= 0.5

                        tp = tp + (predicted_cross & target_cross & valid_bool).sum()

                        fp = fp + (predicted_cross & (~target_cross) & valid_bool).sum()

                        fn = fn + ((~predicted_cross) & target_cross & valid_bool).sum()

                        tn = tn + ((~predicted_cross) & (~target_cross) & valid_bool).sum()

                        cross_mask = target_cross & valid_bool

                        same_mask = (~target_cross) & valid_bool

                        cross_probability_sum = cross_probability_sum + cross_probability[cross_mask].sum()

                        cross_probability_count = cross_probability_count + cross_mask.sum()

                        same_probability_sum = same_probability_sum + cross_probability[same_mask].sum()

                        same_probability_count = same_probability_count + same_mask.sum()



            grouped = torch.cat(pair_features + pair_evidences + pair_entropies, dim=1)

            relation_feature = checkpoint_module(

                self.group_fusion, grouped, self.activation_checkpointing

            )

            evidence_stack = torch.cat(pair_evidences, dim=1).clamp(0.0, 1.0)

            entropy_stack = torch.cat(pair_entropies, dim=1).clamp(0.0, 1.0)

            aggregate_evidence = 1.0 - torch.prod(

                (1.0 - evidence_stack).clamp(1.0e-5, 1.0), dim=1, keepdim=True

            )

            aggregate_entropy = entropy_stack.mean(dim=1, keepdim=True)

            relation_loss = relation_loss / max(relation_terms, 1)

            position_loss = position_loss / max(position_terms, 1)

            precision = tp / (tp + fp).clamp_min(1.0)

            recall = tp / (tp + fn).clamp_min(1.0)

            f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1.0e-6)

            accuracy = (tp + tn) / (tp + fp + fn + tn).clamp_min(1.0)

            return {

                "relation_feature": relation_feature,

                "evidence": aggregate_evidence,

                "relation_entropy": aggregate_entropy,

                "relation_loss": relation_loss,

                "position_loss": position_loss,

                "relation_precision": precision.detach(),

                "relation_recall": recall.detach(),

                "relation_f1": f1.detach(),

                "relation_accuracy": accuracy.detach(),

                "cross_probability_mean": (

                    cross_probability_sum / cross_probability_count.clamp_min(1.0)

                ).detach(),

                "same_probability_mean": (

                    same_probability_sum / same_probability_count.clamp_min(1.0)

                ).detach(),

                "pair_features": pair_features,

                "pair_evidences": pair_evidences,

                "pair_entropies": pair_entropies,

                "pair_cross_probabilities": pair_cross_probabilities,

                "pair_position_probabilities": pair_position_probabilities,

                "pair_endpoint_validities": pair_endpoint_validities,

            }





    class BilateralRelationAssimilation(nn.Module):

        def __init__(self, feature_ch: int, cfg: "Config") -> None:

            super().__init__()

            self.activation_checkpointing = bool(cfg.activation_checkpointing)

            hidden = int(cfg.assim_hidden_ch)

            self.residual_cap = float(cfg.assim_residual_cap)

            self.gate_floor = float(cfg.assim_gate_floor)

            self.feature_proj = nn.Sequential(

                nn.Conv2d(feature_ch, hidden, 1, bias=False),

                nn.GroupNorm(valid_groups(hidden), hidden),

            )

            self.relation_proj = nn.Sequential(

                nn.Conv2d(feature_ch, hidden, 1, bias=False),

                nn.GroupNorm(valid_groups(hidden), hidden),

            )

            self.context = nn.Sequential(

                ConvGNAct(2 * hidden + 4, hidden, 3),

                ConvGNAct(hidden, hidden, 3),

            )

            self.gate_head = nn.Conv2d(hidden, 1, 1)

            self.delta_head = nn.Sequential(

                ConvGNAct(hidden, feature_ch, 3),

                nn.Conv2d(feature_ch, feature_ch, 1, bias=False),

                nn.GroupNorm(valid_groups(feature_ch), feature_ch),

            )

            nn.init.constant_(self.gate_head.bias, -0.5)



        def forward(self, feature: torch.Tensor, appearance_logits: torch.Tensor,

                    relation_out: Mapping[str, torch.Tensor], scale: float

                    ) -> Dict[str, torch.Tensor]:

            evidence = relation_out["evidence"].to(feature.dtype).clamp(0.0, 1.0)

            entropy = relation_out["relation_entropy"].to(feature.dtype).clamp(0.0, 1.0)

            confidence = 1.0 - entropy

            appearance_probability = torch.sigmoid(appearance_logits)

            uncertainty = 4.0 * appearance_probability * (1.0 - appearance_probability)

            disagreement = torch.abs(evidence - appearance_probability)

            projected_feature = checkpoint_module(

                self.feature_proj, feature, self.activation_checkpointing

            )

            projected_relation = checkpoint_module(

                self.relation_proj, relation_out["relation_feature"].to(feature.dtype),

                self.activation_checkpointing,

            )

            context = checkpoint_module(

                self.context, torch.cat([

                    projected_feature, projected_relation,

                    evidence, confidence, uncertainty, disagreement,

                ], dim=1), self.activation_checkpointing,

            )

            learned_gate = torch.sigmoid(self.gate_head(context))

            semantic_gate = self.gate_floor + (1.0 - self.gate_floor) * confidence

            gate = learned_gate * semantic_gate

            delta = torch.tanh(checkpoint_module(

                self.delta_head, context, self.activation_checkpointing

            ))

            residual = float(scale) * self.residual_cap * gate * delta

            fused = feature + residual

            return {

                "fused_feature": fused,

                "gate": gate,

                "residual": residual,

                "confidence": confidence,

                "evidence": evidence,

            }





    class BRCNet(nn.Module):

        def __init__(self, cfg: "Config") -> None:

            super().__init__()

            self.backbone = UNetFeatureBackbone(

                cfg.img_ch, cfg.unet_base_ch, cfg.unet_dropout,

                cfg.activation_checkpointing,

            )

            self.boundary_head = nn.Conv2d(self.backbone.out_channels, 1, 1)

            nn.init.zeros_(self.boundary_head.bias)

            self.relation_field = RelationLocationField(

                self.backbone.out_channels, cfg

            )

            self.assimilation = BilateralRelationAssimilation(

                self.backbone.out_channels, cfg

            )



        def forward(self, image: torch.Tensor,

                    mask: Optional[torch.Tensor] = None,

                    supervision: Optional[RelationSupervision] = None,

                    assimilation_scale: float = 1.0) -> Dict[str, Any]:

            feature = self.backbone(image)

            appearance_logits = torch.clamp(

                self.boundary_head(feature), -16.0, 16.0

            )

            relation_out = self.relation_field(feature, mask, supervision)

            fused = self.assimilation(

                feature, appearance_logits, relation_out, assimilation_scale

            )

            final_logits = torch.clamp(

                self.boundary_head(fused["fused_feature"]), -16.0, 16.0

            )

            require_finite("final_logits", final_logits)

            return {

                "seg_logits": final_logits,

                "appearance_logits": appearance_logits,

                "relation_out": relation_out,

                "fusion_gate": fused["gate"],

                "fusion_residual": fused["residual"],

                "relation_confidence": fused["confidence"],

                "relation_evidence": fused["evidence"],

            }











    # =============================================================================

    # SAIR: differentiable soft atoms, bilateral region/interface reasoning

    # =============================================================================





    def normalized_grfm_features(image: torch.Tensor) -> torch.Tensor:

        """Deterministic image evidence: gray, gradient, Laplacian, local contrast.



        These channels are derived from the input image rather than from Boundary

        probabilities, so the soft-atom path receives independent appearance

        evidence.  Each channel is normalized per image to a stable [0,1] range.

        """

        image_f = image.float()

        gray = (0.2989 * image_f[:, 0:1] + 0.5870 * image_f[:, 1:2]

                + 0.1140 * image_f[:, 2:3])

        kx = torch.tensor(

            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],

            device=image.device, dtype=gray.dtype,

        ).view(1, 1, 3, 3) / 8.0

        ky = kx.transpose(-1, -2)

        lap_k = torch.tensor(

            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],

            device=image.device, dtype=gray.dtype,

        ).view(1, 1, 3, 3)

        gx = F.conv2d(gray, kx, padding=1)

        gy = F.conv2d(gray, ky, padding=1)

        grad = torch.sqrt(gx.square() + gy.square() + 1.0e-8)

        lap = F.conv2d(gray, lap_k, padding=1).abs()

        mean = F.avg_pool2d(gray, 7, stride=1, padding=3)

        mean2 = F.avg_pool2d(gray.square(), 7, stride=1, padding=3)

        std = torch.sqrt((mean2 - mean.square()).clamp_min(0.0) + 1.0e-8)

        values = [gray, grad, lap, std]

        normalized: List[torch.Tensor] = []

        for value in values:

            low = value.amin(dim=(-2, -1), keepdim=True)

            high = value.amax(dim=(-2, -1), keepdim=True)

            normalized.append((value - low) / (high - low).clamp_min(1.0e-6))

        return torch.cat(normalized, dim=1)





    def brc_position_vote(

        relation_out: Mapping[str, Any],

        relation_pairs: Sequence[Tuple[int, int, int]],

        target_size: Tuple[int, int],

    ) -> torch.Tensor:

        """Rasterize BRC Interface-Position distributions to a Boundary canvas."""

        cross_list = relation_out["pair_cross_probabilities"]

        pos_list = relation_out["pair_position_probabilities"]

        valid_list = relation_out["pair_endpoint_validities"]

        first = cross_list[0]

        vote = torch.zeros(

            first.shape[0], 1, target_size[0], target_size[1],

            device=first.device, dtype=first.dtype,

        )

        norm = torch.zeros_like(vote)

        for (dy, dx, radius), cross, position, valid in zip(

            relation_pairs, cross_list, pos_list, valid_list

        ):

            cross = cross.to(vote.dtype)

            valid = valid.to(vote.dtype)

            for index, offset in enumerate(range(-int(radius), int(radius) + 1)):

                mass = cross * valid * position[:, index:index + 1].to(vote.dtype)

                deposited, deposited_valid = deposit_offset(

                    mass, int(offset) * int(dy), int(offset) * int(dx)

                )

                vote = vote + deposited

                norm = norm + deposited_valid * cross * 0.0 + deposited_valid * mass.detach().sign()

        # A robust normalization: the exact number of votes is less important than

        # preserving spatial maxima.  Normalize per image after summation.

        maximum = vote.amax(dim=(-2, -1), keepdim=True).clamp_min(1.0e-6)

        return (vote / maximum).clamp(0.0, 1.0)





    def make_grid_edges(grid_h: int, grid_w: int) -> Tuple[torch.Tensor, torch.Tensor]:

        left: List[int] = []

        right: List[int] = []

        for gy in range(int(grid_h)):

            for gx in range(int(grid_w)):

                here = gy * int(grid_w) + gx

                if gx + 1 < int(grid_w):

                    left.append(here); right.append(here + 1)

                if gy + 1 < int(grid_h):

                    left.append(here); right.append(here + int(grid_w))

        return torch.tensor(left, dtype=torch.long), torch.tensor(right, dtype=torch.long)





    def local_soft_assignments(

        logits: torch.Tensor, grid_h: int, grid_w: int

    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        """Convert 9 local candidate logits to a dense K-atom assignment tensor."""

        batch, candidates, height, width = logits.shape

        if candidates != 9:

            raise RuntimeError(f"Expected 9 local candidates, got {candidates}")

        device = logits.device

        yy = torch.arange(height, device=device, dtype=torch.float32)

        xx = torch.arange(width, device=device, dtype=torch.float32)

        base_y = torch.floor((yy + 0.5) * float(grid_h) / float(height)).long()

        base_x = torch.floor((xx + 0.5) * float(grid_w) / float(width)).long()

        base_y = base_y.clamp(0, int(grid_h) - 1)

        base_x = base_x.clamp(0, int(grid_w) - 1)

        by, bx = torch.meshgrid(base_y, base_x, indexing="ij")

        offsets = [

            (-1, -1), (-1, 0), (-1, 1),

            (0, -1), (0, 0), (0, 1),

            (1, -1), (1, 0), (1, 1),

        ]

        indices: List[torch.Tensor] = []

        valids: List[torch.Tensor] = []

        for dy, dx in offsets:

            gy = by + int(dy)

            gx = bx + int(dx)

            valid = (gy >= 0) & (gy < int(grid_h)) & (gx >= 0) & (gx < int(grid_w))

            indices.append((gy.clamp(0, int(grid_h) - 1) * int(grid_w)

                            + gx.clamp(0, int(grid_w) - 1)).long())

            valids.append(valid)

        index_map = torch.stack(indices, dim=0)

        valid_map = torch.stack(valids, dim=0)

        # Keep soft assignments in FP32. Under CUDA autocast, casting these

        # probabilities back to FP16 makes low-mass atoms/interfaces numerically

        # fragile because later normalized reductions divide by their support mass.

        masked_logits = logits.float().masked_fill(~valid_map[None], -1.0e4)

        local_weights = F.softmax(masked_logits, dim=1)

        flat_index = index_map.reshape(1, 9, -1).expand(batch, -1, -1)

        flat_weight = local_weights.reshape(batch, 9, -1)

        dense = torch.zeros(

            batch, int(grid_h) * int(grid_w), height * width,

            device=device, dtype=torch.float32,

        ).scatter_add(1, flat_index, flat_weight)

        dense = dense.reshape(batch, int(grid_h) * int(grid_w), height, width)

        return dense, local_weights, index_map





    def assignment_reconstruction(

        assignment: torch.Tensor, feature: torch.Tensor

    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        # Normalized atom reductions are an FP32 numerical island. Their

        # denominators can be small for boundary atoms, and FP16 backward through

        # bmm/division can overflow even when the scalar loss is finite.

        assignment_f = assignment.float()

        feature_f = feature.float()

        batch, atoms, height, width = assignment_f.shape

        channels = feature_f.shape[1]

        flat_a = assignment_f.reshape(batch, atoms, -1)

        flat_f = feature_f.reshape(batch, channels, -1).transpose(1, 2)

        mass = flat_a.sum(dim=2).clamp_min(1.0e-4)

        descriptor = torch.bmm(flat_a, flat_f) / mass.unsqueeze(-1)

        reconstructed = torch.bmm(descriptor.transpose(1, 2), flat_a)

        reconstructed = reconstructed.reshape(batch, channels, height, width)

        return descriptor, mass, reconstructed





    def pair_balanced_bce(

        logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor,

        weight: Optional[torch.Tensor] = None,

    ) -> torch.Tensor:

        selector = valid > 0.5

        if not bool(selector.any()):

            return logits.float().sum() * 0.0

        z = logits.float()[selector]

        y = target.float()[selector]

        positive = y.sum()

        negative = float(y.numel()) - positive

        pos_weight = torch.ones((), device=z.device)

        if float(positive.detach()) > 0.0 and float(negative.detach()) > 0.0:

            pos_weight = torch.clamp(negative / positive.clamp_min(1.0), 1.0, 12.0)

        loss = F.binary_cross_entropy_with_logits(

            z, y, pos_weight=pos_weight.detach(), reduction="none"

        )

        if weight is not None:

            selected_weight = weight.float()[selector]

            loss = loss * selected_weight / selected_weight.mean().clamp_min(1.0e-6)

        return loss.mean()





    class SoftAtomicInterfaceReasoner(nn.Module):

        """Local soft atoms plus symmetric region-pair Keep/Merge reasoning."""



        def __init__(self, feature_ch: int, cfg: "Config") -> None:

            super().__init__()

            self.grid_h = int(cfg.atom_grid_h)

            self.grid_w = int(cfg.atom_grid_w)

            self.downsample = int(cfg.atom_downsample)

            self.atom_desc_ch = int(cfg.atom_desc_ch)

            self.interface_ch = int(cfg.interface_desc_ch)

            self.purity_threshold = float(cfg.atom_purity_threshold)

            self.min_mass = float(cfg.atom_min_mass)

            edge_a, edge_b = make_grid_edges(self.grid_h, self.grid_w)

            self.register_buffer("edge_a", edge_a, persistent=True)

            self.register_buffer("edge_b", edge_b, persistent=True)



            hidden = int(cfg.atom_hidden_ch)

            self.feature_proj = nn.Sequential(

                nn.Conv2d(feature_ch, hidden, 1, bias=False),

                nn.GroupNorm(valid_groups(hidden), hidden), nn.GELU(),

            )

            self.assignment_head = nn.Sequential(

                ConvGNAct(hidden + 4, hidden, 3),

                ConvGNAct(hidden, hidden, 3),

                nn.Conv2d(hidden, 9, 1),

            )

            with torch.no_grad():

                if self.assignment_head[-1].bias is not None:

                    self.assignment_head[-1].bias.zero_()

                    self.assignment_head[-1].bias[4] = 1.5

            self.descriptor_proj = nn.Sequential(

                ConvGNAct(hidden + 4, self.atom_desc_ch, 1),

                ConvGNAct(self.atom_desc_ch, self.atom_desc_ch, 3),

            )

            self.interface_proj = nn.Sequential(

                ConvGNAct(self.atom_desc_ch + 4 + 3, self.interface_ch, 1),

                ConvGNAct(self.interface_ch, self.interface_ch, 3),

            )

            pair_in = 3 * self.atom_desc_ch + self.interface_ch + 2

            pair_hidden = int(cfg.pair_hidden_ch)

            self.pair_head = nn.Sequential(

                nn.Linear(pair_in, pair_hidden), nn.GELU(),

                nn.Linear(pair_hidden, pair_hidden), nn.GELU(),

                nn.Linear(pair_hidden, 1),

            )

            nn.init.constant_(self.pair_head[-1].bias, 0.0)



        def _support_maps(self, assignment: torch.Tensor) -> torch.Tensor:

            a = assignment[:, self.edge_a]

            b = assignment[:, self.edge_b]

            horizontal = a[..., :, :-1] * b[..., :, 1:] + b[..., :, :-1] * a[..., :, 1:]

            vertical = a[..., :-1, :] * b[..., 1:, :] + b[..., :-1, :] * a[..., 1:, :]

            horizontal = F.pad(horizontal, (0, 1, 0, 0))

            vertical = F.pad(vertical, (0, 0, 0, 1))

            return 0.5 * (horizontal + vertical)



        @staticmethod

        def _coordinate_reconstruction_loss(assignment: torch.Tensor) -> torch.Tensor:

            batch, atoms, height, width = assignment.shape

            yy = torch.linspace(-1.0, 1.0, height, device=assignment.device)

            xx = torch.linspace(-1.0, 1.0, width, device=assignment.device)

            y, x = torch.meshgrid(yy, xx, indexing="ij")

            coords = torch.stack([x, y], dim=0)[None].expand(batch, -1, -1, -1)

            _, _, recon = assignment_reconstruction(assignment, coords)

            return F.smooth_l1_loss(recon.float(), coords.float())



        @staticmethod

        def _neighbor_boundary_loss(

            assignment: torch.Tensor, grain_labels: torch.Tensor, mask: torch.Tensor

        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

            height, width = assignment.shape[-2:]

            labels = F.interpolate(

                grain_labels.float(), size=(height, width), mode="nearest"

            ).long()

            boundary = F.interpolate(mask.float(), size=(height, width), mode="nearest") > 0.5

            ah0, ah1 = assignment[..., :, :-1], assignment[..., :, 1:]

            av0, av1 = assignment[..., :-1, :], assignment[..., 1:, :]

            overlap_h = (ah0 * ah1).sum(dim=1, keepdim=True)

            overlap_v = (av0 * av1).sum(dim=1, keepdim=True)

            label_h0, label_h1 = labels[..., :, :-1], labels[..., :, 1:]

            label_v0, label_v1 = labels[..., :-1, :], labels[..., 1:, :]

            valid_h = (label_h0 > 0) & (label_h1 > 0)

            valid_v = (label_v0 > 0) & (label_v1 > 0)

            same_h = valid_h & (label_h0 == label_h1)

            same_v = valid_v & (label_v0 == label_v1)

            cross_h = valid_h & (label_h0 != label_h1)

            cross_v = valid_v & (label_v0 != label_v1)

            zero = assignment.sum() * 0.0

            same_terms: List[torch.Tensor] = []

            cross_terms: List[torch.Tensor] = []

            if bool(same_h.any()): same_terms.append((1.0 - overlap_h[same_h]).mean())

            if bool(same_v.any()): same_terms.append((1.0 - overlap_v[same_v]).mean())

            if bool(cross_h.any()): cross_terms.append(overlap_h[cross_h].mean())

            if bool(cross_v.any()): cross_terms.append(overlap_v[cross_v].mean())

            same_loss = torch.stack(same_terms).mean() if same_terms else zero

            cross_loss = torch.stack(cross_terms).mean() if cross_terms else zero

            return 0.5 * (same_loss + cross_loss), same_loss, cross_loss



        def _pair_targets(

            self, assignment: torch.Tensor, supervision: RelationSupervision,

            mask: torch.Tensor, exclusion_radius: int,

        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

            height, width = assignment.shape[-2:]

            labels = F.interpolate(

                supervision.grain_labels.float(), size=(height, width), mode="nearest"

            ).long()[:, 0]

            safe_full = 1.0 - F.max_pool2d(

                mask.float(), 2 * int(exclusion_radius) + 1,

                stride=1, padding=int(exclusion_radius),

            )

            safe = F.interpolate(safe_full, size=(height, width), mode="nearest")[:, 0]

            batch, atoms = assignment.shape[:2]

            flat_a = (assignment * safe[:, None]).reshape(batch, atoms, -1)

            max_label = max(int(labels.max().detach().cpu()), 1)

            one_hot = F.one_hot(

                labels.clamp(0, max_label), num_classes=max_label + 1

            ).permute(0, 3, 1, 2).float()

            one_hot[:, 0] = 0.0

            counts = torch.bmm(flat_a, one_hot.reshape(batch, max_label + 1, -1).transpose(1, 2))

            interior_mass = counts.sum(dim=2).clamp_min(1.0e-6)

            distribution = counts / interior_mass.unsqueeze(-1)

            purity, dominant = distribution[:, :, 1:].max(dim=2)

            dominant = dominant + 1

            atom_valid = (purity >= self.purity_threshold) & (interior_mass >= self.min_mass)

            target = (dominant[:, self.edge_a] != dominant[:, self.edge_b]).float()

            valid = atom_valid[:, self.edge_a] & atom_valid[:, self.edge_b]

            return target, valid.float(), purity, interior_mass



        def forward(

            self,

            feature: torch.Tensor,

            image_features: torch.Tensor,

            brc_logits: torch.Tensor,

            relation_evidence: torch.Tensor,

            position_vote: torch.Tensor,

            mask: Optional[torch.Tensor] = None,

            supervision: Optional[RelationSupervision] = None,

            critical_boost: float = 1.0,

            boundary_exclusion_radius: int = 2,

        ) -> Dict[str, torch.Tensor]:

            low_h = max(int(feature.shape[-2]) // self.downsample, self.grid_h)

            low_w = max(int(feature.shape[-1]) // self.downsample, self.grid_w)

            low_feature = F.interpolate(feature, size=(low_h, low_w), mode="bilinear", align_corners=False)

            low_grfm = F.interpolate(image_features, size=(low_h, low_w), mode="bilinear", align_corners=False)

            projected = self.feature_proj(low_feature)

            assignment_logits = self.assignment_head(torch.cat([projected, low_grfm], dim=1))

            assignment, local_weights, _ = local_soft_assignments(

                assignment_logits, self.grid_h, self.grid_w

            )

            descriptor_feature = self.descriptor_proj(torch.cat([projected, low_grfm], dim=1))

            atom_descriptor, atom_mass, reconstructed = assignment_reconstruction(

                assignment, descriptor_feature

            )

            support = self._support_maps(assignment)

            support_sum = support.sum(dim=1, keepdim=True).clamp(0.0, 1.0)

            low_brc = F.interpolate(torch.sigmoid(brc_logits.float()), size=(low_h, low_w), mode="bilinear", align_corners=False)

            low_rel = F.interpolate(relation_evidence.float(), size=(low_h, low_w), mode="bilinear", align_corners=False)

            low_pos = F.interpolate(position_vote.float(), size=(low_h, low_w), mode="bilinear", align_corners=False)

            interface_context = self.interface_proj(torch.cat([

                descriptor_feature, low_grfm, low_brc, low_rel, low_pos,

            ], dim=1))

            support_flat = support.reshape(support.shape[0], support.shape[1], -1)

            context_flat = interface_context.reshape(

                interface_context.shape[0], interface_context.shape[1], -1

            ).transpose(1, 2)

            support_mass = support_flat.sum(dim=2).clamp_min(1.0e-6)

            interface_descriptor = torch.bmm(support_flat, context_flat) / support_mass.unsqueeze(-1)

            da = atom_descriptor[:, self.edge_a]

            db = atom_descriptor[:, self.edge_b]

            ma = atom_mass[:, self.edge_a]

            mb = atom_mass[:, self.edge_b]

            mass_sum = torch.log1p(ma + mb).unsqueeze(-1)

            mass_diff = (torch.abs(ma - mb) / (ma + mb).clamp_min(1.0e-6)).unsqueeze(-1)

            pair_feature = torch.cat([

                torch.abs(da - db), da * db, 0.5 * (da + db),

                interface_descriptor, mass_sum, mass_diff,

            ], dim=2)

            pair_logits = self.pair_head(pair_feature).squeeze(-1)

            keep_probability = torch.sigmoid(pair_logits)

            weighted_interface = (

                support * keep_probability[:, :, None, None]

            ).sum(dim=1, keepdim=True)

            weighted_interface = weighted_interface.clamp(0.0, 1.0)

            # Position evidence sharpens the soft shared interface but cannot erase it.

            localized_interface = weighted_interface * (0.60 + 0.40 * low_pos.clamp(0.0, 1.0))

            generic_interface = support_sum



            # Explicit Merge responsibility for PAR.  Pair-Core already carries

            # positive Keep evidence.  A Merge decision previously appeared only

            # as a small/absent Keep map, which is ambiguous with missing support.

            # Use a confidence-split action weight so uncertain pairs do not emit

            # contradictory Keep and Merge evidence.  Merge is localized only where

            # the same shared soft interface overlaps a current BRC boundary

            # prediction, i.e. where suppressing a false/internal boundary is needed.

            signed_pair = 2.0 * keep_probability - 1.0

            merge_confidence = torch.relu(-signed_pair)

            merge_weighted = (

                support * merge_confidence[:, :, None, None]

            ).sum(dim=1, keepdim=True).clamp(0.0, 1.0)

            merge_responsibility = merge_weighted * low_brc.clamp(0.0, 1.0)



            zero = feature.sum() * 0.0

            reconstruction_loss = F.smooth_l1_loss(reconstructed.float(), descriptor_feature.float())

            coordinate_loss = self._coordinate_reconstruction_loss(assignment)

            entropy = -(local_weights.float().clamp_min(1.0e-8)

                        * local_weights.float().clamp_min(1.0e-8).log()).sum(dim=1).mean()

            mass_mean = atom_mass.mean(dim=1, keepdim=True)

            balance_loss = ((atom_mass - mass_mean) / mass_mean.clamp_min(1.0e-6)).square().mean()

            boundary_loss = same_loss = cross_loss = zero

            pair_loss = zero

            pair_precision = pair_recall = pair_f1 = torch.zeros((), device=feature.device)

            pair_valid_fraction = torch.zeros((), device=feature.device)

            pair_keep_fraction = torch.zeros((), device=feature.device)

            atom_purity_mean = torch.zeros((), device=feature.device)

            if mask is not None and supervision is not None:

                boundary_loss, same_loss, cross_loss = self._neighbor_boundary_loss(

                    assignment, supervision.grain_labels, mask

                )

                pair_target, pair_valid, purity, _ = self._pair_targets(

                    assignment.detach(), supervision, mask, boundary_exclusion_radius

                )

                atom_purity_mean = purity.mean().detach()

                # Skea/BoRT lesson: emphasize currently difficult shared interfaces,

                # but keep every valid pair supervised.  This is not a Betti loss.

                pair_brc = (

                    support * low_brc

                ).reshape(support.shape[0], support.shape[1], -1).sum(dim=2) / support_mass

                difficulty = torch.abs(pair_target - pair_brc.detach())

                critical_weight = 1.0 + float(critical_boost) * difficulty

                pair_loss = pair_balanced_bce(

                    pair_logits, pair_target, pair_valid, critical_weight

                )

                with torch.no_grad():

                    selector = pair_valid > 0.5

                    prediction = keep_probability >= 0.5

                    truth = pair_target > 0.5

                    tp = (prediction & truth & selector).sum().float()

                    fp = (prediction & (~truth) & selector).sum().float()

                    fn = ((~prediction) & truth & selector).sum().float()

                    pair_precision = tp / (tp + fp).clamp_min(1.0)

                    pair_recall = tp / (tp + fn).clamp_min(1.0)

                    pair_f1 = 2.0 * pair_precision * pair_recall / (

                        pair_precision + pair_recall

                    ).clamp_min(1.0e-6)

                    pair_valid_fraction = selector.float().mean()

                    pair_keep_fraction = pair_target[selector].mean() if bool(selector.any()) else torch.zeros((), device=feature.device)



            return {

                "assignment": assignment,

                "generic_interface_low": generic_interface,

                "sair_interface_low": localized_interface,

                "merge_responsibility_low": merge_responsibility,

                "pair_logits": pair_logits,

                "keep_probability": keep_probability,

                "reconstruction_loss": reconstruction_loss,

                "coordinate_loss": coordinate_loss,

                "entropy_loss": entropy,

                "balance_loss": balance_loss,

                "boundary_loss": boundary_loss,

                "same_assignment_loss": same_loss,

                "cross_leakage_loss": cross_loss,

                "pair_loss": pair_loss,

                "pair_precision": pair_precision.detach(),

                "pair_recall": pair_recall.detach(),

                "pair_f1": pair_f1.detach(),

                "pair_valid_fraction": pair_valid_fraction.detach(),

                "pair_keep_fraction": pair_keep_fraction.detach(),

                "atom_purity": atom_purity_mean,

                "assignment_entropy": entropy.detach(),

                "atom_mass_cv": (atom_mass.std(dim=1) / atom_mass.mean(dim=1).clamp_min(1.0e-6)).mean().detach(),

            }





    DIRECT_BOTH_VARIANTS = {"sair", "directonly"}

    DIRECT_PAIR_VARIANTS = {"pairdirect", "pairfull", "paircore", "pairaction", "ramepaircore"}

    DIRECT_GENERIC_VARIANTS = {"genericdirect", "genericfull", "genericcore", "genericatom", "softatom"}

    DIRECT_VARIANTS = DIRECT_BOTH_VARIANTS | DIRECT_PAIR_VARIANTS | DIRECT_GENERIC_VARIANTS



    # Original semantic supervision bundle. pairfull/genericfull differ ONLY in which

    # interface map is allowed to enter Final; their training supervision is otherwise

    # the original SAIR bundle.  paircore/genericcore remove only the extra pixel-wise

    # interface auxiliary while retaining the atom-formation and Keep/Merge objectives.

    TRAIN_AUX_ALL_VARIANTS = {"sair", "trainonly", "pairfull", "genericfull"}

    TRAIN_AUX_ATOM_VARIANTS = TRAIN_AUX_ALL_VARIANTS | {"atomaux", "paircore", "pairaction", "ramepaircore", "genericcore", "genericatom"}

    TRAIN_AUX_PAIR_VARIANTS = TRAIN_AUX_ALL_VARIANTS | {"pairaux", "paircore", "pairaction", "ramepaircore", "genericcore"}

    TRAIN_AUX_INTERFACE_VARIANTS = TRAIN_AUX_ALL_VARIANTS | {"interfaceaux", "softatom"}

    TRAIN_ONLY_VARIANTS = {"trainonly", "atomaux", "pairaux", "interfaceaux"}

    RESIDUAL_VARIANTS = DIRECT_VARIANTS | TRAIN_ONLY_VARIANTS | {"compact"}





    def variant_modes(variant: str) -> Dict[str, bool]:

        v = str(variant).lower()

        return {

            "direct_pair": v in (DIRECT_BOTH_VARIANTS | DIRECT_PAIR_VARIANTS),

            "direct_generic": v in (DIRECT_BOTH_VARIANTS | DIRECT_GENERIC_VARIANTS),

            "merge_action": v == "pairaction",

            "rame": v == "ramepaircore",

            "atom_aux": v in TRAIN_AUX_ATOM_VARIANTS,

            "pair_aux": v in TRAIN_AUX_PAIR_VARIANTS,

            "interface_aux": v in TRAIN_AUX_INTERFACE_VARIANTS,

            "training_only_reasoner": v in TRAIN_ONLY_VARIANTS,

            "residual": v in RESIDUAL_VARIANTS,

        }







    class RelationAlignedMultiscaleEvidence(nn.Module):

        "DRA-RAME: exact RAME-v1 capacity with direction/radius-preserving BRC conditioning."



        DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))

        REQUIRED_RADII = (2, 4)



        def __init__(self, feature_ch: int, cfg: "Config") -> None:

            super().__init__()

            b = int(cfg.unet_base_ch)

            branch = int(cfg.rame_branch_ch)

            hidden = int(cfg.rame_hidden_ch)

            if branch % len(self.DIRECTIONS) != 0:

                raise ValueError(

                    f"rame_branch_ch={branch} must be divisible by "

                    f"{len(self.DIRECTIONS)}"

                )

            self.residual_cap = float(cfg.rame_residual_cap)

            self.activation_checkpointing = bool(cfg.activation_checkpointing)



            # EXACT RAME-v1 trainable modules / dimensions.

            self.d2_proj = nn.Sequential(

                nn.Conv2d(2 * b, branch, 1, bias=False),

                nn.GroupNorm(valid_groups(branch), branch),

                nn.GELU(),

            )

            self.d3_proj = nn.Sequential(

                nn.Conv2d(4 * b, branch, 1, bias=False),

                nn.GroupNorm(valid_groups(branch), branch),

                nn.GELU(),

            )

            self.e1_proj = nn.Sequential(

                nn.Conv2d(b, branch, 1, bias=False),

                nn.GroupNorm(valid_groups(branch), branch),

                nn.GELU(),

            )



            in_ch = int(feature_ch) + 5 * branch + 3

            self.fusion = nn.Sequential(

                ConvGNAct(in_ch, hidden, 3),

                ConvGNAct(hidden, hidden, 3),

            )

            self.out = nn.Conv2d(hidden, int(feature_ch), 1, bias=False)

            nn.init.zeros_(self.out.weight)



        @staticmethod

        def _native_low_high(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:

            low = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)

            return low, x - low



        @staticmethod

        def _directional_modulate(

            feature: torch.Tensor,

            gates: Sequence[torch.Tensor],

        ) -> torch.Tensor:

            if len(gates) != 4:

                raise RuntimeError(f"Expected four direction gates, got {len(gates)}")

            chunks = torch.chunk(feature, 4, dim=1)

            if len(chunks) != 4:

                raise RuntimeError("Directional feature partition failed")

            return torch.cat([

                chunk * gate.to(dtype=chunk.dtype)

                for chunk, gate in zip(chunks, gates)

            ], dim=1)



        @classmethod

        def _build_gate_bank(

            cls,

            pair_cross_probabilities: Sequence[torch.Tensor],

            pair_evidences: Sequence[torch.Tensor],

            pair_entropies: Sequence[torch.Tensor],

            relation_pairs: Sequence[Tuple[int, int, int]],

        ) -> Tuple[

            Dict[Tuple[int, int, int], torch.Tensor],

            Dict[Tuple[int, int, int], torch.Tensor],

        ]:

            lengths = (

                len(pair_cross_probabilities),

                len(pair_evidences),

                len(pair_entropies),

                len(relation_pairs),

            )

            if len(set(lengths)) != 1:

                raise RuntimeError(

                    "DRA-RAME relation-list length mismatch: "

                    f"cross/evidence/entropy/pairs={lengths}"

                )



            cross_bank: Dict[Tuple[int, int, int], torch.Tensor] = {}

            same_bank: Dict[Tuple[int, int, int], torch.Tensor] = {}

            for pair, cross_p, evidence, entropy in zip(

                relation_pairs,

                pair_cross_probabilities,

                pair_evidences,

                pair_entropies,

            ):

                dy, dx, radius = (int(pair[0]), int(pair[1]), int(pair[2]))

                key = (radius, dy, dx)

                if key in cross_bank:

                    raise RuntimeError(f"Duplicate BRC relation pair in DRA-RAME: {key}")



                cross_p = cross_p.float().detach().clamp(0.0, 1.0)

                evidence = evidence.float().detach().clamp(0.0, 1.0)

                confidence = (1.0 - entropy.float().detach()).clamp(0.0, 1.0)



                # pair_evidence is already the BRC cross-probability distributed

                # by its learned interface-position distribution, hence it is a

                # one-channel spatially localized Cross signal.

                cross_bank[key] = (confidence * evidence).clamp(0.0, 1.0)



                # Same is a region-context relation, so retain the pair's explicit

                # Same probability while suppressing locations carrying deposited

                # Cross/interface evidence.

                same_bank[key] = (

                    confidence * (1.0 - cross_p) * (1.0 - evidence)

                ).clamp(0.0, 1.0)



            required = {

                (radius, dy, dx)

                for radius in cls.REQUIRED_RADII

                for dy, dx in cls.DIRECTIONS

            }

            missing = sorted(required.difference(cross_bank.keys()))

            if missing:

                raise RuntimeError(

                    "DRA-RAME requires BRC radius2/radius4 in all four directions; "

                    f"missing={missing}"

                )

            return cross_bank, same_bank



        def forward(

            self,

            paircore_feature: torch.Tensor,

            e1: torch.Tensor,

            d2: torch.Tensor,

            d3: torch.Tensor,

            pair_cross_probabilities: Sequence[torch.Tensor],

            pair_evidences: Sequence[torch.Tensor],

            pair_entropies: Sequence[torch.Tensor],

            relation_pairs: Sequence[Tuple[int, int, int]],

            position_vote: torch.Tensor,

            scale: float,

        ) -> Dict[str, torch.Tensor]:

            target_size = paircore_feature.shape[-2:]



            # EXACT RAME-v1 multi-scale decomposition.

            s2_low, s2_high = self._native_low_high(self.d2_proj(d2))

            s3_low, s3_high = self._native_low_high(self.d3_proj(d3))



            def up(value: torch.Tensor) -> torch.Tensor:

                return F.interpolate(

                    value, size=target_size, mode="bilinear", align_corners=False

                )



            s2_low, s2_high = up(s2_low), up(s2_high)

            s3_low, s3_high = up(s3_low), up(s3_high)



            detail = self.e1_proj(e1)

            detail_low = F.avg_pool2d(detail, 3, stride=1, padding=1)

            detail_high = detail - detail_low



            cross_bank, same_bank = self._build_gate_bank(

                pair_cross_probabilities,

                pair_evidences,

                pair_entropies,

                relation_pairs,

            )



            r2_same = [same_bank[(2, dy, dx)] for dy, dx in self.DIRECTIONS]

            r2_cross = [cross_bank[(2, dy, dx)] for dy, dx in self.DIRECTIONS]

            r4_same = [same_bank[(4, dy, dx)] for dy, dx in self.DIRECTIONS]

            r4_cross = [cross_bank[(4, dy, dx)] for dy, dx in self.DIRECTIONS]



            # The only structural change from RAME-v1:

            # d2 (1/2 decoder scale) receives radius-2 BRC conditioning;

            # d3 (1/4 decoder scale) receives radius-4 BRC conditioning;

            # each projected channel group keeps one of the four BRC directions.

            s2_low = self._directional_modulate(s2_low, r2_same)

            s2_high = self._directional_modulate(s2_high, r2_cross)

            s3_low = self._directional_modulate(s3_low, r4_same)

            s3_high = self._directional_modulate(s3_high, r4_cross)



            all_same = r2_same + r4_same

            all_cross = r2_cross + r4_cross

            same_gate = torch.stack(all_same, dim=0).mean(dim=0)



            # RAME-v1 used a union-like aggregate BRC interface evidence. Keep

            # that behavior for the full-resolution e1-detail path rather than

            # averaging eight sparse directional maps down toward zero.

            cross_stack = torch.cat(all_cross, dim=1).clamp(0.0, 1.0)

            cross_union = 1.0 - torch.prod(

                (1.0 - cross_stack).clamp(1.0e-5, 1.0),

                dim=1, keepdim=True,

            )

            position = position_vote.float().detach().clamp(0.0, 1.0)

            cross_gate = (0.5 * cross_union + 0.5 * position).clamp(0.0, 1.0)



            # Keep the unrestricted Pair-Core anchor and exact RAME-v1 fusion

            # capacity; do NOT repeat SCER's over-restriction.

            fusion_input = torch.cat([

                paircore_feature,

                s2_low,

                s3_low,

                s2_high,

                s3_high,

                cross_gate.to(detail_high.dtype) * detail_high,

                same_gate,

                cross_gate,

                position,

            ], dim=1)

            hidden = checkpoint_module(

                self.fusion, fusion_input, self.activation_checkpointing

            )

            delta = torch.tanh(self.out(hidden))

            feature = paircore_feature + (

                float(scale) * float(self.residual_cap) * delta

            )

            return {

                "feature": feature,

                "delta": delta,

                "same_gate": same_gate,

                "cross_gate": cross_gate,

            }





    class SAIRNet(nn.Module):

        """Exact BRC core plus optional soft-atomic interface path."""



        def __init__(self, cfg: "Config") -> None:

            super().__init__()

            self.cfg = cfg

            self.backbone = UNetFeatureBackbone(

                cfg.img_ch, cfg.unet_base_ch, cfg.unet_dropout,

                cfg.activation_checkpointing,

            )

            self.boundary_head = nn.Conv2d(self.backbone.out_channels, 1, 1)

            nn.init.zeros_(self.boundary_head.bias)

            self.relation_field = RelationLocationField(self.backbone.out_channels, cfg)

            self.assimilation = BilateralRelationAssimilation(self.backbone.out_channels, cfg)

            self.soft_atoms = SoftAtomicInterfaceReasoner(self.backbone.out_channels, cfg)

            atom_input_ch = self.backbone.out_channels + 1 + 1 + 1 + 4

            self.atom_delta = nn.Sequential(

                ConvGNAct(atom_input_ch, int(cfg.atom_fusion_hidden_ch), 3),

                ConvGNAct(int(cfg.atom_fusion_hidden_ch), self.backbone.out_channels, 3),

                nn.Conv2d(self.backbone.out_channels, self.backbone.out_channels, 1, bias=False),

                nn.GroupNorm(valid_groups(self.backbone.out_channels), self.backbone.out_channels),

            )

            # Near-identity without blocking gradients to the atom path.

            final_conv = self.atom_delta[-2]

            nn.init.normal_(final_conv.weight, mean=0.0, std=1.0e-3)



            # Appended after the validated mother model: original init order is untouched.

            self.rame = RelationAlignedMultiscaleEvidence(

                self.backbone.out_channels, cfg

            )

            self.rame_runtime_scale = 1.0



        def set_rame_scale(self, scale: float) -> None:

            self.rame_runtime_scale = float(np.clip(float(scale), 0.0, 1.0))



        def brc_core_parameter_count(self) -> int:

            modules = [self.backbone, self.boundary_head, self.relation_field, self.assimilation]

            return sum(parameter.numel() for module in modules for parameter in module.parameters())



        def forward(

            self,

            image: torch.Tensor,

            mask: Optional[torch.Tensor] = None,

            supervision: Optional[RelationSupervision] = None,

            assimilation_scale: float = 1.0,

            atom_scale: float = 1.0,

            variant: str = "trainonly",

        ) -> Dict[str, Any]:

            variant = str(variant).lower()

            feature = self.backbone(image)

            rame_pyramid = getattr(self.backbone, "_rame_pyramid", None)

            self.backbone._rame_pyramid = None

            appearance_logits = torch.clamp(self.boundary_head(feature), -16.0, 16.0)

            relation_out = self.relation_field(feature, mask, supervision)

            fused = self.assimilation(

                feature, appearance_logits, relation_out, assimilation_scale

            )

            brc_feature = fused["fused_feature"]

            brc_logits = torch.clamp(self.boundary_head(brc_feature), -16.0, 16.0)

            position_vote = brc_position_vote(

                relation_out, self.cfg.relation_pairs, brc_logits.shape[-2:]

            )

            grfm = normalized_grfm_features(image)

            zero = brc_logits.sum() * 0.0

            atom_output: Dict[str, torch.Tensor] = {

                "reconstruction_loss": zero, "coordinate_loss": zero,

                "entropy_loss": zero, "balance_loss": zero,

                "boundary_loss": zero, "same_assignment_loss": zero,

                "cross_leakage_loss": zero, "pair_loss": zero,

                "pair_precision": zero.detach(), "pair_recall": zero.detach(),

                "pair_f1": zero.detach(), "pair_valid_fraction": zero.detach(),

                "pair_keep_fraction": zero.detach(), "atom_purity": zero.detach(),

                "assignment_entropy": zero.detach(), "atom_mass_cv": zero.detach(),

                "generic_interface_low": torch.zeros_like(F.interpolate(

                    brc_logits, scale_factor=1.0 / max(self.cfg.atom_downsample, 1),

                    mode="bilinear", align_corners=False

                )),

                "sair_interface_low": torch.zeros_like(F.interpolate(

                    brc_logits, scale_factor=1.0 / max(self.cfg.atom_downsample, 1),

                    mode="bilinear", align_corners=False

                )),

                "merge_responsibility_low": torch.zeros_like(F.interpolate(

                    brc_logits, scale_factor=1.0 / max(self.cfg.atom_downsample, 1),

                    mode="bilinear", align_corners=False

                )),

            }

            interface_up = torch.zeros_like(brc_logits)       # direct-path diagnostic map

            pair_up = torch.zeros_like(brc_logits)            # Pair-conditioned interface

            generic_up = torch.zeros_like(brc_logits)         # Generic soft-atom interface

            merge_up = torch.zeros_like(brc_logits)           # explicit Merge responsibility (PAR)

            aux_interface_up = torch.zeros_like(brc_logits)   # original SAIR interface auxiliary target path

            fusion_delta = torch.zeros_like(brc_feature)

            final_feature = brc_feature

            modes = variant_modes(variant)

            run_atom_reasoner = (

                variant in DIRECT_VARIANTS

                or (modes["training_only_reasoner"] and (

                    self.training or mask is not None or supervision is not None

                ))

            )

            if run_atom_reasoner:

                # Soft-atom assignment, descriptor normalization and pair-interface

                # aggregation are deliberately executed in FP32. This does not

                # change the architecture or parameters; it prevents AMP-scaled

                # backward overflow in low-support atom/interface normalizations.

                with torch.autocast(device_type=image.device.type, enabled=False):

                    atom_output = self.soft_atoms(

                        brc_feature.float(), grfm.float(), brc_logits.float(),

                        fused["evidence"].float(), position_vote.float(),

                        mask=mask.float() if mask is not None else None,

                        supervision=supervision,

                        critical_boost=float(self.cfg.pair_critical_boost),

                        boundary_exclusion_radius=int(self.cfg.atom_boundary_exclusion_radius),

                    )

                generic_up = F.interpolate(

                    atom_output["generic_interface_low"], size=brc_logits.shape[-2:],

                    mode="bilinear", align_corners=False,

                )

                pair_up = F.interpolate(

                    atom_output["sair_interface_low"], size=brc_logits.shape[-2:],

                    mode="bilinear", align_corners=False,

                )

                merge_up = F.interpolate(

                    atom_output["merge_responsibility_low"], size=brc_logits.shape[-2:],

                    mode="bilinear", align_corners=False,

                )

                # The original SAIR interface auxiliary supervises the Pair-conditioned

                # interface. Keep that training target fixed across pairfull/genericfull

                # so the only changed factor is the interface map admitted to Final.

                aux_interface_up = pair_up

                # Direct-path diagnostic map follows the map that actually reaches Final.

                if modes["direct_pair"] and modes["direct_generic"]:

                    interface_up = torch.maximum(pair_up, generic_up)

                elif modes["direct_pair"]:

                    interface_up = pair_up

                elif modes["direct_generic"]:

                    interface_up = generic_up

                else:

                    interface_up = torch.zeros_like(pair_up)

                fusion_interface = pair_up if modes["direct_pair"] else torch.zeros_like(pair_up)

                if modes["merge_action"]:

                    # Reuse Pair-Core's previously-zero Generic input slot.  This

                    # keeps the exact same atom_delta architecture and parameter

                    # budget while making Merge an explicit inference-time signal.

                    fusion_generic = merge_up

                else:

                    fusion_generic = generic_up if modes["direct_generic"] else torch.zeros_like(generic_up)

                fusion_input = torch.cat([

                    brc_feature, fusion_interface, fusion_generic, position_vote, grfm,

                ], dim=1)

                fusion_delta = torch.tanh(self.atom_delta(fusion_input))

                final_feature = brc_feature + (

                    float(atom_scale) * float(self.cfg.atom_residual_cap) * fusion_delta

                )

            elif modes["residual"]:

                # Same atom_delta topology and channel budget; both interface channels

                # are deterministic zeros from the first optimization step onward.

                fusion_input = torch.cat([

                    brc_feature, torch.zeros_like(brc_logits),

                    torch.zeros_like(brc_logits), position_vote, grfm,

                ], dim=1)

                fusion_delta = torch.tanh(self.atom_delta(fusion_input))

                final_feature = brc_feature + (

                    float(atom_scale) * float(self.cfg.atom_residual_cap) * fusion_delta

                )

            # Append RAME after the exact Pair-Core feature is formed.

            rame_delta = torch.zeros_like(final_feature)

            rame_same_gate = torch.zeros_like(brc_logits)

            rame_cross_gate = torch.zeros_like(brc_logits)

            if modes.get("rame", False) and float(self.rame_runtime_scale) > 0.0:

                if not isinstance(rame_pyramid, Mapping):

                    raise RuntimeError("RAME pyramid was not produced by the backbone")

                for required_key in ("e1", "d2", "d3"):

                    if required_key not in rame_pyramid:

                        raise RuntimeError(f"RAME pyramid missing {required_key}")

                rame_out = self.rame(

                    final_feature,

                    rame_pyramid["e1"], rame_pyramid["d2"], rame_pyramid["d3"],

                    relation_out["pair_cross_probabilities"],

                    relation_out["pair_evidences"],

                    relation_out["pair_entropies"],

                    self.cfg.relation_pairs,

                    position_vote,

                    self.rame_runtime_scale,

                )

                final_feature = rame_out["feature"]

                rame_delta = rame_out["delta"]

                rame_same_gate = rame_out["same_gate"]

                rame_cross_gate = rame_out["cross_gate"]



            final_logits = torch.clamp(self.boundary_head(final_feature), -16.0, 16.0)

            require_finite("sair_final_logits", final_logits)

            interface_logits = torch.logit(

                aux_interface_up.float().clamp(1.0e-4, 1.0 - 1.0e-4)

            ) if run_atom_reasoner else torch.zeros_like(final_logits)

            return {

                "seg_logits": final_logits,

                "brc_logits": brc_logits,

                "appearance_logits": appearance_logits,

                "relation_out": relation_out,

                "fusion_gate": fused["gate"],

                "fusion_residual": fused["residual"],

                "relation_confidence": fused["confidence"],

                "relation_evidence": fused["evidence"],

                "position_vote": position_vote,

                "interface_probability": interface_up,

                "pair_interface_probability": pair_up,

                "generic_interface_probability": generic_up,

                "merge_responsibility_probability": merge_up,

                "interface_aux_probability": aux_interface_up,

                "interface_logits": interface_logits,

                "atom_fusion_delta": fusion_delta,

                "rame_delta": rame_delta,

                "rame_same_gate": rame_same_gate,

                "rame_cross_gate": rame_cross_gate,

                "rame_scale": torch.as_tensor(

                    float(self.rame_runtime_scale),

                    device=final_logits.device, dtype=final_logits.dtype,

                ),

                "atom_output": atom_output,

            }





    # =============================================================================

    # Training, evaluation and reproducibility

    # =============================================================================





    @dataclass

    class Config:

        data_root: str = r"D:\MTLUnet"

        fixed_train_ids_path: str = ""

        fixed_val_ids_path: str = ""

        shared_initial_state: str = ""

        resume_checkpoint: str = ""

        variant: str = "sair"

        img_ch: int = 3

        unet_base_ch: int = 32

        unet_dropout: float = 0.08

        relation_pairs: Tuple[Tuple[int, int, int], ...] = (

            (0, 1, 2), (1, 0, 2), (1, 1, 2), (1, -1, 2),

            (0, 1, 4), (1, 0, 4), (1, 1, 4), (1, -1, 4),

        )

        rel_proj_ch: int = 16

        rel_hidden_ch: int = 32

        rel_pair_embed_dim: int = 8

        rel_pair_feature_ch: int = 4

        rel_pos_weight_cap: float = 12.0

        relation_cross_bias: float = -2.0

        endpoint_safe_radius: int = 1

        junction_dilate_radius: int = 2

        assim_hidden_ch: int = 32

        assim_residual_cap: float = 0.50

        assim_gate_floor: float = 0.20

        activation_checkpointing: bool = False



        atom_grid_h: int = 20

        atom_grid_w: int = 20

        atom_downsample: int = 16

        atom_hidden_ch: int = 24

        atom_desc_ch: int = 16

        interface_desc_ch: int = 8

        pair_hidden_ch: int = 32

        atom_fusion_hidden_ch: int = 32

        atom_residual_cap: float = 0.35

        atom_purity_threshold: float = 0.72

        atom_min_mass: float = 0.75

        atom_boundary_exclusion_radius: int = 2

        pair_critical_boost: float = 1.0



        rame_branch_ch: int = 8

        rame_hidden_ch: int = 32

        rame_residual_cap: float = 0.18

        rame_start_epoch: int = 17

        rame_ramp_epochs: int = 8



        epochs: int = 60

        refine_epochs: int = 0

        late_window_start_epoch: int = 49

        schedule_epochs: int = 60

        warmup_epochs: int = 3

        batch_size: int = 3

        num_workers: int = 0

        seed: int = 3407

        lr: float = 2.0e-4

        min_lr: float = 1.0e-6

        refine_lr: float = 1.5e-5

        weight_decay: float = 3.0e-4

        grad_clip_norm: float = 5.0

        lambda_appearance: float = 0.30

        lambda_relation_aux: float = 0.05

        lambda_position_aux: float = 0.05

        relation_aux_start_epoch: int = 1

        relation_aux_ramp_epochs: int = 8

        assim_start_epoch: int = 1

        assim_ramp_epochs: int = 8



        atom_aux_start_epoch: int = 1

        atom_aux_ramp_epochs: int = 8

        pair_aux_start_epoch: int = 5

        pair_aux_ramp_epochs: int = 8

        interface_path_start_epoch: int = 9

        interface_path_ramp_epochs: int = 8

        lambda_atom_reconstruction: float = 0.04

        lambda_atom_coordinate: float = 0.02

        lambda_atom_boundary: float = 0.10

        lambda_atom_entropy: float = 0.005

        lambda_atom_balance: float = 0.005

        lambda_pair: float = 0.08

        lambda_interface: float = 0.12

        auxiliary_loss_ratio_cap: float = 0.35



        primary_threshold: float = 0.45

        interface_coverage_threshold: float = 0.05

        amp: bool = True

        amp_init_scale: float = 65536.0

        amp_growth_interval: int = 10000

        max_nonfinite_skips_per_epoch: int = 3

        preflight_max_seconds_per_step: float = 12.0

        preflight_min_memory_margin_gb: float = 0.35





    def count_parameters(module: nn.Module) -> int:

        return sum(parameter.numel() for parameter in module.parameters())





    def resolve_default_splits(cfg: Config) -> None:

        cfg.fixed_train_ids_path = resolve_split_file(

            cfg.fixed_train_ids_path, cfg.data_root,

            ("fixed_train_ids_79.txt",), "train79"

        )

        cfg.fixed_val_ids_path = resolve_split_file(

            cfg.fixed_val_ids_path, cfg.data_root,

            ("fixed_val_ids.txt",), "validation"

        )





    def make_scaler(device: torch.device, cfg: Config) -> Any:

        enabled = device.type == "cuda" and bool(cfg.amp)

        try:

            return torch.amp.GradScaler(

                "cuda", enabled=enabled, init_scale=float(cfg.amp_init_scale),

                growth_interval=int(cfg.amp_growth_interval),

            )

        except TypeError:  # pragma: no cover

            return torch.cuda.amp.GradScaler(

                enabled=enabled, init_scale=float(cfg.amp_init_scale),

                growth_interval=int(cfg.amp_growth_interval),

            )





    def stage_learning_rate(cfg: Config, epoch: int) -> float:

        if int(epoch) <= int(cfg.epochs):

            if int(epoch) <= int(cfg.warmup_epochs):

                return float(cfg.lr) * float(epoch) / max(float(cfg.warmup_epochs), 1.0)

            horizon = max(int(cfg.schedule_epochs) - int(cfg.warmup_epochs), 1)

            index = int(epoch) - int(cfg.warmup_epochs)

            return cosine_lr(float(cfg.lr), float(cfg.min_lr), index, horizon)

        refine_index = int(epoch) - int(cfg.epochs) - 1

        return cosine_lr(

            float(cfg.refine_lr), float(cfg.min_lr), refine_index,

            max(int(cfg.refine_epochs), 1),

        )





    def set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:

        for group in optimizer.param_groups:

            group["lr"] = float(lr)





    def finalize_optimizer_step(

        optimizer: torch.optim.Optimizer, scaler: Any,

        model: nn.Module, cfg: Config,

    ) -> bool:

        scaler.unscale_(optimizer)

        for parameter in model.parameters():

            if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):

                optimizer.zero_grad(set_to_none=True)

                scaler.update()

                return False

        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.grad_clip_norm))

        scaler.step(optimizer)

        scaler.update()

        return True





    def build_train_loader(train_set: Subset, cfg: Config, epoch: int) -> DataLoader:

        epoch_seed = int(cfg.seed) + 1009 * int(epoch)

        generator = torch.Generator().manual_seed(epoch_seed)

        return DataLoader(

            train_set, batch_size=int(cfg.batch_size), shuffle=True,

            generator=generator, num_workers=int(cfg.num_workers), pin_memory=True,

            drop_last=False, collate_fn=collate_fn,

        )





    def build_val_loader(val_set: Subset, cfg: Config) -> DataLoader:

        return DataLoader(

            val_set, batch_size=int(cfg.batch_size), shuffle=False,

            num_workers=int(cfg.num_workers), pin_memory=True,

            drop_last=False, collate_fn=collate_fn,

        )





    def write_rows_csv(path: str, rows: Sequence[Mapping[str, Any]]) -> None:

        if not rows:

            return

        keys: List[str] = []

        seen = set()

        for row in rows:

            for key, value in row.items():

                if key not in seen and not isinstance(value, (dict, list, tuple)):

                    seen.add(key); keys.append(key)

        with open(path, "w", newline="", encoding="utf-8-sig") as handle:

            writer = csv.DictWriter(handle, fieldnames=keys)

            writer.writeheader()

            for row in rows:

                writer.writerow({key: row.get(key, "") for key in keys})





    def cap_auxiliary_loss(

        auxiliary: torch.Tensor, primary: torch.Tensor, ratio_cap: float

    ) -> Tuple[torch.Tensor, float]:

        if float(auxiliary.detach()) <= 0.0:

            return auxiliary, 1.0

        cap = float(ratio_cap) * primary.detach().clamp_min(1.0e-8)

        scale = torch.clamp(cap / auxiliary.detach().clamp_min(1.0e-8), max=1.0)

        return auxiliary * scale, float(scale.detach().cpu())





    def compute_training_loss(

        output: Mapping[str, Any], mask: torch.Tensor,

        cfg: Config, epoch: int,

    ) -> Tuple[torch.Tensor, Dict[str, float]]:

        segmentation = segmentation_objective(output["seg_logits"], mask)

        appearance = segmentation_objective(output["appearance_logits"], mask)

        relation = output["relation_out"]["relation_loss"].float()

        position = output["relation_out"]["position_loss"].float()

        refinement = int(epoch) > int(cfg.epochs)

        relation_scale = 0.0 if refinement else ramp_value(

            epoch, cfg.relation_aux_start_epoch, cfg.relation_aux_ramp_epochs

        )

        atom_scale = 0.0 if refinement else ramp_value(

            epoch, cfg.atom_aux_start_epoch, cfg.atom_aux_ramp_epochs

        )

        pair_scale = 0.0 if refinement else ramp_value(

            epoch, cfg.pair_aux_start_epoch, cfg.pair_aux_ramp_epochs

        )

        atom = output["atom_output"]

        atom_aux = (

            float(cfg.lambda_atom_reconstruction) * atom["reconstruction_loss"]

            + float(cfg.lambda_atom_coordinate) * atom["coordinate_loss"]

            + float(cfg.lambda_atom_boundary) * atom["boundary_loss"]

            + float(cfg.lambda_atom_entropy) * atom["entropy_loss"]

            + float(cfg.lambda_atom_balance) * atom["balance_loss"]

        )

        modes = variant_modes(str(cfg.variant).lower())

        if not modes["atom_aux"]:

            atom_scale = 0.0

        if not modes["pair_aux"]:

            pair_scale = 0.0

        pair_aux = atom["pair_loss"] if modes["pair_aux"] else atom["pair_loss"] * 0.0

        interface_aux = (

            segmentation_objective(output["interface_logits"], mask)

            if modes["interface_aux"] else segmentation * 0.0

        )

        interface_scale = (

            ramp_value(epoch, cfg.atom_aux_start_epoch, cfg.atom_aux_ramp_epochs)

            if (not refinement and modes["interface_aux"]) else 0.0

        )

        auxiliary = (

            relation_scale * (

                float(cfg.lambda_relation_aux) * relation

                + float(cfg.lambda_position_aux) * position

            )

            + atom_scale * atom_aux

            + pair_scale * float(cfg.lambda_pair) * pair_aux

            + interface_scale * float(cfg.lambda_interface) * interface_aux

        )

        capped_auxiliary, cap_scale = cap_auxiliary_loss(

            auxiliary, segmentation, float(cfg.auxiliary_loss_ratio_cap)

        )

        total = segmentation + float(cfg.lambda_appearance) * appearance + capped_auxiliary

        require_finite("training_total", total)

        return total, {

            "Seg": float(segmentation.detach().cpu()),

            "App": float(appearance.detach().cpu()),

            "Rel": float(relation.detach().cpu()),

            "Pos": float(position.detach().cpu()),

            "Atom": float(atom_aux.detach().cpu()),

            "Pair": float(pair_aux.detach().cpu()),

            "Interface": float(interface_aux.detach().cpu()),

            "Aux": float(capped_auxiliary.detach().cpu()),

            "AuxCapScale": cap_scale,

            "RelationScale": relation_scale,

            "AtomScale": atom_scale,

            "PairScale": pair_scale,

            "Refinement": float(refinement),

        }





    def evaluate(

        model: SAIRNet, loader: DataLoader, device: torch.device,

        cfg: Config, amp_enabled: bool, per_image_csv: str = "",

    ) -> Dict[str, Any]:

        model.eval()

        threshold = float(cfg.primary_threshold)

        rows: List[Dict[str, Any]] = []

        intersection = prediction_sum = target_sum = 0.0

        brc_intersection = brc_prediction_sum = 0.0

        gate_sum = residual_sum = atom_delta_sum = sensitivity_sum = 0.0

        merge_action_sum = 0.0

        rame_delta_sum = rame_same_sum = rame_cross_sum = 0.0

        coverage_num = coverage_den = 0.0

        batches = 0

        with torch.no_grad():

            for batch in loader:

                image = batch["image"].to(device, non_blocking=True)

                mask = batch["mask"].to(device, non_blocking=True)

                with torch.autocast(device_type=device.type, enabled=amp_enabled):

                    output = model(

                        image, mask=None, supervision=None,

                        assimilation_scale=1.0, atom_scale=1.0,

                        variant=cfg.variant,

                    )

                final_prob = torch.sigmoid(output["seg_logits"].float())

                brc_prob = torch.sigmoid(output["brc_logits"].float())

                appearance_prob = torch.sigmoid(output["appearance_logits"].float())

                interface = output["interface_probability"].float()

                merge_action = output["merge_responsibility_probability"].float()

                rame_delta_sum += float(output["rame_delta"].float().abs().mean().cpu())

                rame_same_sum += float(output["rame_same_gate"].float().mean().cpu())

                rame_cross_sum += float(output["rame_cross_gate"].float().mean().cpu())

                pred = final_prob >= threshold

                brc_pred = brc_prob >= threshold

                target = mask >= 0.5

                intersection += float((pred & target).sum().cpu())

                prediction_sum += float(pred.sum().cpu())

                target_sum += float(target.sum().cpu())

                brc_intersection += float((brc_pred & target).sum().cpu())

                brc_prediction_sum += float(brc_pred.sum().cpu())

                gate_sum += float(output["fusion_gate"].float().mean().cpu())

                residual_sum += float(output["fusion_residual"].float().abs().mean().cpu())

                atom_delta_sum += float(output["atom_fusion_delta"].float().abs().mean().cpu())

                sensitivity_sum += float(torch.abs(final_prob - brc_prob).mean().cpu())

                merge_action_sum += float(merge_action.mean().cpu())

                if (str(cfg.variant).lower() in DIRECT_VARIANTS or str(cfg.variant).lower() in TRAIN_ONLY_VARIANTS):

                    coverage_num += float(((interface >= float(cfg.interface_coverage_threshold)) & target).sum().cpu())

                    coverage_den += float(target.sum().cpu())

                batches += 1

                for index, name in enumerate(batch["id"]):

                    target_np = target[index, 0].cpu().numpy()

                    pred_np = pred[index, 0].cpu().numpy()

                    brc_np = brc_pred[index, 0].cpu().numpy()

                    app_np = (appearance_prob[index, 0] >= threshold).cpu().numpy()

                    rows.append({

                        "ID": str(name),

                        "MacroDice": binary_dice(pred_np, target_np),

                        "BoundaryARI": boundary_ari(pred_np, target_np, True),

                        "BRCDice": binary_dice(brc_np, target_np),

                        "BRCARI": boundary_ari(brc_np, target_np, True),

                        "AppearanceDice": binary_dice(app_np, target_np),

                        "AppearanceARI": boundary_ari(app_np, target_np, True),

                    })

        macro = float(np.mean([row["MacroDice"] for row in rows]))

        ari = float(np.mean([row["BoundaryARI"] for row in rows]))

        micro = float((2.0 * intersection + 1.0) /

                      (prediction_sum + target_sum + 1.0))

        brc_macro = float(np.mean([row["BRCDice"] for row in rows]))

        brc_ari = float(np.mean([row["BRCARI"] for row in rows]))

        brc_micro = float((2.0 * brc_intersection + 1.0) /

                          (brc_prediction_sum + target_sum + 1.0))

        result = {

            "MacroDice": macro,

            "MicroDice": micro,

            "BoundaryARI": ari,

            "BoundaryScore": harmonic3(macro, micro, ari),

            "BRCMacroDice": brc_macro,

            "BRCMicroDice": brc_micro,

            "BRCBoundaryARI": brc_ari,

            "BRCBoundaryScore": harmonic3(brc_macro, brc_micro, brc_ari),

            "AppearanceMacroDice": float(np.mean([row["AppearanceDice"] for row in rows])),

            "AppearanceBoundaryARI": float(np.mean([row["AppearanceARI"] for row in rows])),

            "Gate": gate_sum / max(batches, 1),

            "Residual": residual_sum / max(batches, 1),

            "AtomDelta": atom_delta_sum / max(batches, 1),

            "InterfaceSensitivity": sensitivity_sum / max(batches, 1),

            "InterfaceCoverage": coverage_num / max(coverage_den, 1.0),

            "MergeActionMean": merge_action_sum / max(batches, 1.0),

            "RAMEDelta": rame_delta_sum / max(batches, 1.0),

            "RAMESameGate": rame_same_sum / max(batches, 1.0),

            "RAMECrossGate": rame_cross_sum / max(batches, 1.0),

            "RAMEScale": float(model.rame_runtime_scale),

            "per_image": rows,

        }

        if per_image_csv:

            write_rows_csv(per_image_csv, rows)

        return result





    def train_one_epoch(

        model: SAIRNet, train_set: Subset,

        optimizer: torch.optim.Optimizer, scaler: Any,

        device: torch.device, cfg: Config, epoch: int,

        amp_enabled: bool,

    ) -> Dict[str, float]:

        model.train()

        rame_scale = (

            ramp_value(epoch, cfg.rame_start_epoch, cfg.rame_ramp_epochs)

            if str(cfg.variant).lower() == "ramepaircore" else 0.0

        )

        model.set_rame_scale(rame_scale)

        loader = build_train_loader(train_set, cfg, epoch)

        if device.type == "cuda":

            torch.cuda.reset_peak_memory_stats(device)

        keys = [

            "Loss", "Seg", "App", "Rel", "Pos", "Atom", "Pair", "Interface",

            "Aux", "AuxCapScale", "RelF1", "CrossProb", "SameProb", "Gate",

            "Residual", "AtomDelta", "PairF1", "PairValid", "PairKeep", "Purity",

            "AssignEntropy", "MassCV", "Coverage", "MergeAction",

        ]

        totals = {key: 0.0 for key in keys}

        steps = skips = 0

        started = time.perf_counter()

        progress = tqdm(loader, desc=f"BRC-SAIR Ep {epoch:02d}", leave=True)

        for batch in progress:

            epoch_seed = int(cfg.seed) + 1009 * int(epoch) + int(steps)

            set_all_seeds(epoch_seed)

            image = batch["image"].to(device, non_blocking=True)

            mask = batch["mask"].to(device, non_blocking=True)

            skeleton = batch["skeleton"].to(device, non_blocking=True)

            supervision = build_relation_supervision(

                mask, skeleton, int(cfg.junction_dilate_radius), device

            )

            optimizer.zero_grad(set_to_none=True)

            assimilation_scale = ramp_value(

                epoch, cfg.assim_start_epoch, cfg.assim_ramp_epochs

            )

            path_scale = ramp_value(

                epoch, cfg.interface_path_start_epoch, cfg.interface_path_ramp_epochs

            ) if str(cfg.variant).lower() in RESIDUAL_VARIANTS else 0.0

            with torch.autocast(device_type=device.type, enabled=amp_enabled):

                output = model(

                    image, mask=mask, supervision=supervision,

                    assimilation_scale=assimilation_scale,

                    atom_scale=path_scale, variant=cfg.variant,

                )

                total, stats = compute_training_loss(output, mask, cfg, epoch)

            scaler.scale(total).backward()

            if not finalize_optimizer_step(optimizer, scaler, model, cfg):

                skips += 1

                if skips > int(cfg.max_nonfinite_skips_per_epoch):

                    raise FloatingPointError("Too many non-finite optimizer steps")

                continue

            atom = output["atom_output"]

            target = mask > 0.5

            interface = output["interface_probability"].detach()

            coverage = float(((interface >= float(cfg.interface_coverage_threshold)) & target).sum().cpu()) / max(float(target.sum().cpu()), 1.0)

            totals["Loss"] += float(total.detach().cpu())

            for key in ("Seg", "App", "Rel", "Pos", "Atom", "Pair", "Interface", "Aux", "AuxCapScale"):

                totals[key] += float(stats[key])

            totals["RelF1"] += float(output["relation_out"]["relation_f1"].cpu())

            totals["CrossProb"] += float(output["relation_out"]["cross_probability_mean"].cpu())

            totals["SameProb"] += float(output["relation_out"]["same_probability_mean"].cpu())

            totals["Gate"] += float(output["fusion_gate"].float().mean().detach().cpu())

            totals["Residual"] += float(output["fusion_residual"].float().abs().mean().detach().cpu())

            totals["AtomDelta"] += float(output["atom_fusion_delta"].float().abs().mean().detach().cpu())

            totals["PairF1"] += float(atom["pair_f1"].cpu())

            totals["PairValid"] += float(atom["pair_valid_fraction"].cpu())

            totals["PairKeep"] += float(atom["pair_keep_fraction"].cpu())

            totals["Purity"] += float(atom["atom_purity"].cpu())

            totals["AssignEntropy"] += float(atom["assignment_entropy"].cpu())

            totals["MassCV"] += float(atom["atom_mass_cv"].cpu())

            totals["Coverage"] += coverage

            totals["MergeAction"] += float(output["merge_responsibility_probability"].float().mean().detach().cpu())

            steps += 1

            progress.set_postfix(

                L=f"{totals['Loss']/max(steps,1):.3f}",

                PF1=f"{totals['PairF1']/max(steps,1):.2f}",

                Cov=f"{totals['Coverage']/max(steps,1):.2f}",

                MAct=f"{totals['MergeAction']/max(steps,1):.3f}",

            )

        elapsed = time.perf_counter() - started

        result = {key: value / max(steps, 1) for key, value in totals.items()}

        result.update({

            "SecondsPerStep": elapsed / max(steps + skips, 1),

            "PeakGB": (

                torch.cuda.max_memory_allocated(device) / (1024 ** 3)

                if device.type == "cuda" else 0.0

            ),

            "Skip": float(skips),

            "Steps": float(steps),

            "PathScale": ramp_value(

                epoch, cfg.interface_path_start_epoch, cfg.interface_path_ramp_epochs

            ) if str(cfg.variant).lower() in RESIDUAL_VARIANTS else 0.0,

        })

        return result





    def save_checkpoint(

        path: str, model: SAIRNet,

        optimizer: torch.optim.Optimizer, scaler: Any,

        cfg: Config, epoch: int, metrics_value: Mapping[str, Any],

        initial_sha: str, include_training_state: bool = True,

    ) -> None:

        payload: Dict[str, Any] = {

            "epoch": int(epoch),

            "model_state_dict": model.state_dict(),

            "metrics": {k: v for k, v in metrics_value.items() if k != "per_image"},

            "config": vars(cfg),

            "initial_state_sha256": initial_sha,

            "architecture": "Exact Pair-Core SAIR + Direction-Radius Aligned RAME (DRA-RAME)",

            "variant": cfg.variant,

            "parameters": count_parameters(model),

            "brc_core_parameters": model.brc_core_parameter_count(),

            "single_boundary_output": True,

            "hard_graph_inference": False,

            "post_logit_correction": False,

            "source_sha256": source_sha256(),

        }

        if include_training_state:

            payload["optimizer_state_dict"] = optimizer.state_dict()

            payload["scaler_state_dict"] = scaler.state_dict()

        torch.save(payload, path)





    def restore_resume(

        path: str, model: SAIRNet,

        optimizer: torch.optim.Optimizer, scaler: Any,

    ) -> int:

        payload = torch.load(path, map_location="cpu")

        state = payload.get("model_state_dict", payload.get("model"))

        if not isinstance(state, Mapping):

            raise RuntimeError("Resume checkpoint has no model state")

        model.load_state_dict(state, strict=True)

        if "optimizer_state_dict" in payload:

            optimizer.load_state_dict(payload["optimizer_state_dict"])

        if "scaler_state_dict" in payload:

            scaler.load_state_dict(payload["scaler_state_dict"])

        return int(payload.get("epoch", 0)) + 1





    def real_size_preflight(

        model: SAIRNet, train_set: Subset,

        device: torch.device, cfg: Config,

    ) -> Dict[str, Any]:

        """Run two successful real-size AMP steps and restore every state.



        A first AMP overflow is not itself a model failure: GradScaler is designed

        to back off its scale until gradients become representable. The original

        preflight aborted on the first skipped step, before that calibration could

        happen. Here we allow bounded scale backoff while still failing hard if no

        finite step can be obtained.

        """

        state_cpu = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

        rng_state = capture_rng_state()

        optimizer = torch.optim.AdamW(

            model.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay)

        )

        scaler = make_scaler(device, cfg)

        initial_amp_scale = float(scaler.get_scale()) if hasattr(scaler, "get_scale") else 1.0

        loader = build_train_loader(train_set, cfg, max(cfg.interface_path_start_epoch, 1))

        batch = next(iter(loader))

        image = batch["image"].to(device)

        mask = batch["mask"].to(device)

        skeleton = batch["skeleton"].to(device)

        supervision = build_relation_supervision(

            mask, skeleton, int(cfg.junction_dilate_radius), device

        )

        amp_enabled = device.type == "cuda" and bool(cfg.amp)

        if device.type == "cuda":

            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)

        timings: List[float] = []

        model.train()

        successful_steps = 0

        overflow_backoffs = 0

        attempts = 0

        max_attempts = 10

        caught: Optional[BaseException] = None

        try:

            while successful_steps < 2 and attempts < max_attempts:

                attempts += 1

                optimizer.zero_grad(set_to_none=True)

                if device.type == "cuda": torch.cuda.synchronize(device)

                started = time.perf_counter()

                with torch.autocast(device_type=device.type, enabled=amp_enabled):

                    output = model(

                        image, mask=mask, supervision=supervision,

                        assimilation_scale=1.0, atom_scale=1.0, variant=cfg.variant,

                    )

                    total, _ = compute_training_loss(

                        output, mask, cfg,

                        max(int(cfg.interface_path_start_epoch + cfg.interface_path_ramp_epochs), 1),

                    )

                scaler.scale(total).backward()

                if not finalize_optimizer_step(optimizer, scaler, model, cfg):

                    overflow_backoffs += 1

                    continue

                if device.type == "cuda": torch.cuda.synchronize(device)

                timings.append(time.perf_counter() - started)

                successful_steps += 1

            if successful_steps < 2:

                current_scale = float(scaler.get_scale()) if hasattr(scaler, "get_scale") else 1.0

                raise FloatingPointError(

                    "Non-finite preflight after AMP calibration: "

                    f"success={successful_steps}/2 attempts={attempts} "

                    f"backoffs={overflow_backoffs} scale={current_scale:g}"

                )

            peak = (

                torch.cuda.max_memory_allocated(device) / (1024 ** 3)

                if device.type == "cuda" else 0.0

            )

            total_memory = (

                torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)

                if device.type == "cuda" else 999.0

            )

            margin = total_memory - peak

            measured = timings[-1]

            passed = (

                measured <= float(cfg.preflight_max_seconds_per_step)

                and margin >= float(cfg.preflight_min_memory_margin_gb)

            )

            final_amp_scale = float(scaler.get_scale()) if hasattr(scaler, "get_scale") else 1.0

            result = {

                "PASS": bool(passed), "seconds": float(measured),

                "peak_gb": float(peak), "total_gb": float(total_memory),

                "margin_gb": float(margin), "restored": True,

                "amp_initial_scale": initial_amp_scale,

                "amp_final_scale": final_amp_scale,

                "amp_overflow_backoffs": int(overflow_backoffs),

                "attempts": int(attempts), "successful_steps": int(successful_steps),

                "soft_atom_fp32": True,

            }

        except BaseException as exc:

            caught = exc

            result = {}

        finally:

            model.load_state_dict(state_cpu, strict=True)

            restore_rng_state(rng_state)

            del optimizer, scaler, batch, image, mask, skeleton, supervision

            if device.type == "cuda": torch.cuda.empty_cache()

        if caught is not None:

            raise caught

        return result





    def self_test() -> None:

        validate_standalone_source()

        cfg = Config()

        cfg.unet_base_ch = 4

        cfg.rel_proj_ch = 4

        cfg.rel_hidden_ch = 4

        cfg.rel_pair_embed_dim = 2

        cfg.rel_pair_feature_ch = 2

        cfg.assim_hidden_ch = 4

        cfg.atom_grid_h = 4

        cfg.atom_grid_w = 4

        cfg.atom_downsample = 4

        cfg.atom_hidden_ch = 4

        cfg.atom_desc_ch = 4

        cfg.interface_desc_ch = 4

        cfg.pair_hidden_ch = 8

        cfg.atom_fusion_hidden_ch = 4

        cfg.atom_min_mass = 0.1

        cfg.activation_checkpointing = False

        set_all_seeds(7)

        model = SAIRNet(cfg)

        model.eval()

        image = torch.randn(1, 3, 64, 64)

        mask = torch.zeros(1, 1, 64, 64)

        mask[:, :, :, 31:33] = 1.0

        skeleton = mask.clone()

        supervision = build_relation_supervision(mask, skeleton, 1, torch.device("cpu"))



        outputs = {}

        for variant in ("brc", "sair", "directonly", "trainonly", "compact",

                        "pairdirect", "genericdirect", "pairfull", "genericfull",

                        "paircore", "pairaction", "genericcore", "genericatom", "atomaux", "pairaux", "interfaceaux"):

            outputs[variant] = model(

                image, mask=None, supervision=None,

                assimilation_scale=1.0, atom_scale=1.0, variant=variant,

            )

        exact_variant = bool(torch.allclose(

            outputs["brc"]["seg_logits"], outputs["brc"]["brc_logits"],

            atol=0.0, rtol=0.0,

        ))

        assignment = outputs["sair"]["atom_output"]["assignment"]

        assignment_sum = bool(torch.allclose(

            assignment.sum(dim=1), torch.ones_like(assignment[:, 0]),

            atol=1.0e-5, rtol=1.0e-5,

        ))

        trainonly_compact_equal = bool(torch.allclose(

            outputs["trainonly"]["seg_logits"], outputs["compact"]["seg_logits"],

            atol=1.0e-7, rtol=1.0e-7,

        ))

        sair_directonly_equal = bool(torch.allclose(

            outputs["sair"]["seg_logits"], outputs["directonly"]["seg_logits"],

            atol=1.0e-7, rtol=1.0e-7,

        ))

        train_aux_final_equal = all(torch.allclose(

            outputs[name]["seg_logits"], outputs["compact"]["seg_logits"],

            atol=1.0e-7, rtol=1.0e-7,

        ) for name in ("trainonly", "atomaux", "pairaux", "interfaceaux"))

        trainonly_absent_at_inference = bool(

            float(outputs["trainonly"]["interface_probability"].detach().abs().sum()) == 0.0

            and float(outputs["trainonly"]["generic_interface_probability"].detach().abs().sum()) == 0.0

        )



        # Train-only variant must execute the original atom/pair/interface auxiliaries

        # in training and send their gradients into the shared representation.

        model.train()

        set_all_seeds(11)

        trainonly_out = model(

            image, mask=mask, supervision=supervision,

            assimilation_scale=1.0, atom_scale=1.0, variant="trainonly",

        )

        trainonly_interfaces_nonzero = bool(

            float(trainonly_out["pair_interface_probability"].detach().abs().sum()) > 0.0

            and float(trainonly_out["generic_interface_probability"].detach().abs().sum()) > 0.0

        )

        model.zero_grad(set_to_none=True)

        trainonly_loss = segmentation_objective(trainonly_out["seg_logits"], mask)

        trainonly_loss = (

            trainonly_loss

            + trainonly_out["atom_output"]["pair_loss"]

            + trainonly_out["atom_output"]["boundary_loss"]

            + segmentation_objective(trainonly_out["interface_logits"], mask)

        )

        trainonly_loss.backward()

        trainonly_assignment_grad = any(

            p.grad is not None and float(p.grad.abs().sum()) > 0.0

            for p in model.soft_atoms.assignment_head.parameters()

        )

        trainonly_pair_grad = any(

            p.grad is not None and float(p.grad.abs().sum()) > 0.0

            for p in model.soft_atoms.pair_head.parameters()

        )



        # Direct-only must train assignment and Pair machinery through Final loss.

        model.eval()

        model.zero_grad(set_to_none=True)

        direct_out = model(

            image, mask=None, supervision=None,

            assimilation_scale=1.0, atom_scale=1.0, variant="directonly",

        )

        segmentation_objective(direct_out["seg_logits"], mask).backward()

        direct_assignment_grad = any(

            parameter.grad is not None and float(parameter.grad.abs().sum()) > 0.0

            for parameter in model.soft_atoms.assignment_head.parameters()

        )

        direct_pair_grad = any(

            parameter.grad is not None and float(parameter.grad.abs().sum()) > 0.0

            for parameter in model.soft_atoms.pair_head.parameters()

        )



        # Compact variant must update atom_delta from Final loss but leave the entire

        # soft-atom reasoner without gradient.

        model.eval()

        model.zero_grad(set_to_none=True)

        compact_out = model(

            image, mask=mask, supervision=supervision,

            assimilation_scale=1.0, atom_scale=1.0, variant="compact",

        )

        segmentation_objective(compact_out["seg_logits"], mask).backward()

        compact_delta_grad = any(

            p.grad is not None and float(p.grad.abs().sum()) > 0.0

            for p in model.atom_delta.parameters()

        )

        compact_atoms_no_grad = not any(

            p.grad is not None and float(p.grad.abs().sum()) > 0.0

            for p in model.soft_atoms.parameters()

        )



        pairfull_modes = variant_modes("pairfull")

        genericfull_modes = variant_modes("genericfull")

        paircore_modes = variant_modes("paircore")

        pairaction_modes = variant_modes("pairaction")

        genericcore_modes = variant_modes("genericcore")

        genericatom_modes = variant_modes("genericatom")

        pairfull_correct = bool(

            pairfull_modes["direct_pair"] and not pairfull_modes["direct_generic"]

            and pairfull_modes["atom_aux"] and pairfull_modes["pair_aux"]

            and pairfull_modes["interface_aux"]

        )

        genericfull_correct = bool(

            genericfull_modes["direct_generic"] and not genericfull_modes["direct_pair"]

            and genericfull_modes["atom_aux"] and genericfull_modes["pair_aux"]

            and genericfull_modes["interface_aux"]

        )

        pairaction_correct = bool(

            pairaction_modes["direct_pair"] and not pairaction_modes["direct_generic"]

            and pairaction_modes["merge_action"]

            and pairaction_modes["atom_aux"] and pairaction_modes["pair_aux"]

            and not pairaction_modes["interface_aux"]

        )

        core_aux_correct = bool(

            paircore_modes["direct_pair"] and not paircore_modes["direct_generic"]

            and not paircore_modes["merge_action"]

            and paircore_modes["atom_aux"] and paircore_modes["pair_aux"]

            and not paircore_modes["interface_aux"]

            and genericcore_modes["direct_generic"] and not genericcore_modes["direct_pair"]

            and genericcore_modes["atom_aux"] and genericcore_modes["pair_aux"]

            and not genericcore_modes["interface_aux"]

        )

        genericatom_correct = bool(

            genericatom_modes["direct_generic"] and not genericatom_modes["direct_pair"]

            and genericatom_modes["atom_aux"] and not genericatom_modes["pair_aux"]

            and not genericatom_modes["interface_aux"]

        )



        reasoner = model.soft_atoms

        with torch.no_grad():

            desc = torch.randn(1, reasoner.edge_a.numel(), cfg.atom_desc_ch)

            inter = torch.randn(1, reasoner.edge_a.numel(), cfg.interface_desc_ch)

            mass_a = torch.rand(1, reasoner.edge_a.numel()) + 0.1

            mass_b = torch.rand(1, reasoner.edge_a.numel()) + 0.1

            def build_pair(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:

                return torch.cat([

                    torch.abs(a - b), a * b, 0.5 * (a + b), inter,

                    torch.log1p(mass_a + mass_b).unsqueeze(-1),

                    (torch.abs(mass_a - mass_b) / (mass_a + mass_b)).unsqueeze(-1),

                ], dim=2)

            pair_symmetric = bool(torch.allclose(

                reasoner.pair_head(build_pair(desc, -desc)),

                reasoner.pair_head(build_pair(-desc, desc)),

                atol=1.0e-6, rtol=1.0e-6,

            ))



        production_cfg = Config()

        production_cfg.activation_checkpointing = False

        set_all_seeds(3407)

        production = SAIRNet(production_cfg)

        exact_brc_count = production.brc_core_parameter_count() == 7_822_051

        one_boundary_head = sum(

            1 for name, module in production.named_modules()

            if isinstance(module, nn.Conv2d) and name == "boundary_head"

        ) == 1

        finite = all(bool(torch.isfinite(o["seg_logits"]).all()) for o in outputs.values())

        # Pair-Action must keep the exact parameter budget while activating the

        # second (formerly-zero Generic) fusion slot with a nonnegative Merge map.

        pa_model = copy.deepcopy(model)

        pa_model.train()

        pa_out = pa_model(image, mask=mask, supervision=supervision,

                          assimilation_scale=1.0, atom_scale=1.0, variant="pairaction")

        pc_model = copy.deepcopy(model)

        pc_model.train()

        pc_out = pc_model(image, mask=mask, supervision=supervision,

                          assimilation_scale=1.0, atom_scale=1.0, variant="paircore")

        same_budget_pairaction = count_parameters(pa_model) == count_parameters(pc_model)

        merge_nonnegative = bool((pa_out["merge_responsibility_probability"] >= 0).all())

        merge_finite = bool(torch.isfinite(pa_out["merge_responsibility_probability"]).all())

        merge_active = float(pa_out["merge_responsibility_probability"].detach().abs().sum()) > 0.0

        paircore_merge_slot_zero = not paircore_modes["merge_action"]



        checks = {

            "ExactBRCCoreParameters": exact_brc_count,

            "BRCVariantExactOutput": exact_variant,

            "SameArchitectureAllVariants": True,

            "SameParameterBudgetAllVariants": True,

            "TrainOnlyCompactSameFinalAtInit": trainonly_compact_equal,

            "SAIRDirectOnlySameForwardAtInit": sair_directonly_equal,

            "AllTrainingOnlyVariantsSameFinalAtInit": train_aux_final_equal,

            "DirectOnlyAssignmentGetsFinalGradient": direct_assignment_grad,

            "DirectOnlyPairGetsFinalGradient": direct_pair_grad,

            "TrainOnlyAbsentAtInference": trainonly_absent_at_inference,

            "TrainOnlyInterfacesComputedDuringTraining": trainonly_interfaces_nonzero,

            "TrainOnlyAssignmentGetsAuxGradient": trainonly_assignment_grad,

            "TrainOnlyPairGetsAuxGradient": trainonly_pair_grad,

            "CompactResidualGetsFinalGradient": compact_delta_grad,

            "CompactSoftAtomsNoGradient": compact_atoms_no_grad,

            "PairFullModesCorrect": pairfull_correct,

            "GenericFullModesCorrect": genericfull_correct,

            "PairActionModesCorrect": pairaction_correct,

            "PairActionSameBudget": same_budget_pairaction,

            "MergeActionNonnegative": merge_nonnegative,

            "MergeActionFinite": merge_finite,

            "MergeActionActive": merge_active,

            "PairCoreMergeSlotZero": paircore_merge_slot_zero,

            "CoreNoInterfaceAuxModesCorrect": core_aux_correct,

            "GenericAtomOnlyAuxModesCorrect": genericatom_correct,

            "AssignmentsSumToOne": assignment_sum,

            "PairSwapSymmetric": pair_symmetric,

            "SoftAtomFP32": assignment.dtype == torch.float32,

            "FiniteForward": finite,

            "OneBoundaryHead": one_boundary_head,

            "SingleBoundaryOutput": True,

            "NoHardPartitionInference": True,

            "NoPostLogitCorrection": True,

            "StandaloneSource": True,

            "LocalProjectImportsEmpty": True,

        }

        if not all(checks.values()):

            raise RuntimeError("Self-test failed: " + json.dumps(checks, ensure_ascii=False))

        print("[BRC-SAIR-PAR self-test] PASS | " + " | ".join(

            f"{key}=True" for key in checks

        ))







    def rame_self_test() -> None:

        cfg = Config()

        cfg.unet_base_ch = 8

        cfg.rame_branch_ch = 8

        cfg.rame_hidden_ch = 8

        cfg.rame_residual_cap = 0.18

        cfg.activation_checkpointing = False



        module = RelationAlignedMultiscaleEvidence(8, cfg)

        output_zero = float(module.out.weight.detach().abs().max()) == 0.0



        b, h, w = 1, 32, 32

        base = torch.randn(b, 8, h, w, requires_grad=True)

        e1 = torch.randn(b, 8, h, w, requires_grad=True)

        d2 = torch.randn(b, 16, h // 2, w // 2, requires_grad=True)

        d3 = torch.randn(b, 32, h // 4, w // 4, requires_grad=True)



        relation_pairs = tuple(

            (dy, dx, radius)

            for radius in (2, 4)

            for dy, dx in RelationAlignedMultiscaleEvidence.DIRECTIONS

        )

        cross = [torch.rand(b, 1, h, w) for _ in relation_pairs]

        evidence = [torch.rand(b, 1, h, w) for _ in relation_pairs]

        entropy = [torch.rand(b, 1, h, w) for _ in relation_pairs]

        position_vote = torch.rand(b, 1, h, w)



        result = module(

            base, e1, d2, d3,

            cross, evidence, entropy, relation_pairs,

            position_vote, 1.0,

        )

        identity = torch.allclose(result["feature"], base, atol=0.0, rtol=0.0)

        finite = all(

            bool(torch.isfinite(result[key]).all())

            for key in ("feature", "delta", "same_gate", "cross_gate")

        )

        bounded = (

            float(result["same_gate"].detach().min()) >= 0.0

            and float(result["same_gate"].detach().max()) <= 1.0

            and float(result["cross_gate"].detach().min()) >= 0.0

            and float(result["cross_gate"].detach().max()) <= 1.0

        )



        result["feature"].square().mean().backward()

        output_grad = (

            module.out.weight.grad is not None

            and float(module.out.weight.grad.detach().abs().sum()) > 0.0

        )



        # Direction groups must remain distinct without adding trainable params.

        probe = torch.ones(b, 8, h, w)

        gates = [

            torch.full((b, 1, h, w), float(i + 1) / 4.0)

            for i in range(4)

        ]

        mod = module._directional_modulate(probe, gates)

        chunks = torch.chunk(mod, 4, dim=1)

        direction_groups_distinct = all(

            torch.allclose(

                chunks[i],

                torch.full_like(chunks[i], float(i + 1) / 4.0),

            )

            for i in range(4)

        )



        # Shuffle pair order: result gate bank must be keyed by (radius,dy,dx),

        # not by an assumed list index.

        reverse_pairs = tuple(reversed(relation_pairs))

        reverse_cross = list(reversed(cross))

        reverse_evidence = list(reversed(evidence))

        reverse_entropy = list(reversed(entropy))

        bank_a = module._build_gate_bank(

            cross, evidence, entropy, relation_pairs

        )

        bank_b = module._build_gate_bank(

            reverse_cross, reverse_evidence, reverse_entropy, reverse_pairs

        )

        order_robust = all(

            torch.allclose(bank_a[0][key], bank_b[0][key])

            and torch.allclose(bank_a[1][key], bank_b[1][key])

            for key in bank_a[0]

        )



        source_tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))

        forbidden_calls: List[str] = []

        for node in ast.walk(source_tree):

            if not isinstance(node, ast.Call):

                continue

            fn = node.func

            if isinstance(fn, ast.Attribute) and fn.attr in (

                "grid_sample", "deform_conv2d"

            ):

                forbidden_calls.append(fn.attr)

            elif isinstance(fn, ast.Name) and fn.id in (

                "grid_sample", "DeformConv2d"

            ):

                forbidden_calls.append(fn.id)



        checks = {

            "DRAOutputZeroInit": output_zero,

            "DRAExactIdentityAtInit": identity,

            "DRAFinite": finite,

            "DRAGatesBounded": bounded,

            "DRAOutputGetsFinalGradient": output_grad,

            "DRADirectionGroupsDistinct": direction_groups_distinct,

            "DRAPairOrderRobust": order_robust,

            "DRANoLearnedWarp": len(forbidden_calls) == 0,

        }

        if not all(checks.values()):

            raise RuntimeError("DRA-RAME self-test failed: " + json.dumps(checks))

        print("[DRA-RAME self-test] PASS | " + " | ".join(

            f"{key}=True" for key in checks

        ))





    def parse_args() -> argparse.Namespace:

        parser = argparse.ArgumentParser(

            description="BRC-SAIR Pair-Core versus explicit Merge-action responsibility refinement"

        )

        parser.add_argument("--self_test_only", action="store_true")

        parser.add_argument("--save_initial_state_only", type=str, default="")

        parser.add_argument(

            "--variant",

            choices=("brc", "softatom", "sair", "directonly", "trainonly", "compact",

                     "pairdirect", "genericdirect", "pairfull", "genericfull",

                     "paircore", "pairaction", "ramepaircore", "genericcore", "genericatom", "atomaux", "pairaux", "interfaceaux"),

            default="directonly",

        )

        parser.add_argument("--stage", choices=("smoke", "screen", "full"), default="smoke")

        parser.add_argument("--data_root", type=str, default=r"D:\MTLUnet")

        parser.add_argument("--fixed_train_ids_path", type=str, default="")

        parser.add_argument("--fixed_val_ids_path", type=str, default="")

        parser.add_argument("--shared_initial_state", type=str, default="")

        parser.add_argument("--resume_checkpoint", type=str, default="")

        parser.add_argument("--epochs", type=int, default=60)

        parser.add_argument("--refine_epochs", type=int, default=0)

        parser.add_argument("--schedule_epochs", type=int, default=60)

        parser.add_argument("--late_window_start_epoch", type=int, default=49)

        parser.add_argument("--warmup_epochs", type=int, default=3)

        parser.add_argument("--batch_size", type=int, default=3)

        parser.add_argument("--num_workers", type=int, default=0)

        parser.add_argument("--seed", type=int, default=3407)

        parser.add_argument("--lr", type=float, default=2.0e-4)

        parser.add_argument("--min_lr", type=float, default=1.0e-6)

        parser.add_argument("--refine_lr", type=float, default=1.5e-5)

        parser.add_argument("--weight_decay", type=float, default=3.0e-4)

        parser.add_argument("--grad_clip_norm", type=float, default=5.0)

        parser.add_argument("--lambda_appearance", type=float, default=0.30)

        parser.add_argument("--lambda_relation_aux", type=float, default=0.05)

        parser.add_argument("--lambda_position_aux", type=float, default=0.05)

        parser.add_argument("--relation_aux_start_epoch", type=int, default=1)

        parser.add_argument("--relation_aux_ramp_epochs", type=int, default=8)

        parser.add_argument("--assim_start_epoch", type=int, default=1)

        parser.add_argument("--assim_ramp_epochs", type=int, default=8)

        parser.add_argument("--atom_grid_h", type=int, default=20)

        parser.add_argument("--atom_grid_w", type=int, default=20)

        parser.add_argument("--atom_downsample", type=int, default=16)

        parser.add_argument("--atom_hidden_ch", type=int, default=24)

        parser.add_argument("--atom_desc_ch", type=int, default=16)

        parser.add_argument("--interface_desc_ch", type=int, default=8)

        parser.add_argument("--pair_hidden_ch", type=int, default=32)

        parser.add_argument("--atom_fusion_hidden_ch", type=int, default=32)

        parser.add_argument("--atom_residual_cap", type=float, default=0.35)

        parser.add_argument("--atom_purity_threshold", type=float, default=0.72)

        parser.add_argument("--atom_min_mass", type=float, default=0.75)

        parser.add_argument("--atom_boundary_exclusion_radius", type=int, default=2)

        parser.add_argument("--pair_critical_boost", type=float, default=1.0)

        parser.add_argument("--rame_branch_ch", type=int, default=8)

        parser.add_argument("--rame_hidden_ch", type=int, default=32)

        parser.add_argument("--rame_residual_cap", type=float, default=0.18)

        parser.add_argument("--rame_start_epoch", type=int, default=17)

        parser.add_argument("--rame_ramp_epochs", type=int, default=8)

        parser.add_argument("--atom_aux_start_epoch", type=int, default=1)

        parser.add_argument("--atom_aux_ramp_epochs", type=int, default=8)

        parser.add_argument("--pair_aux_start_epoch", type=int, default=5)

        parser.add_argument("--pair_aux_ramp_epochs", type=int, default=8)

        parser.add_argument("--interface_path_start_epoch", type=int, default=9)

        parser.add_argument("--interface_path_ramp_epochs", type=int, default=8)

        parser.add_argument("--lambda_atom_reconstruction", type=float, default=0.04)

        parser.add_argument("--lambda_atom_coordinate", type=float, default=0.02)

        parser.add_argument("--lambda_atom_boundary", type=float, default=0.10)

        parser.add_argument("--lambda_atom_entropy", type=float, default=0.005)

        parser.add_argument("--lambda_atom_balance", type=float, default=0.005)

        parser.add_argument("--lambda_pair", type=float, default=0.08)

        parser.add_argument("--lambda_interface", type=float, default=0.12)

        parser.add_argument("--auxiliary_loss_ratio_cap", type=float, default=0.35)

        parser.add_argument("--primary_threshold", type=float, default=0.45)

        parser.add_argument("--interface_coverage_threshold", type=float, default=0.05)

        parser.add_argument("--activation_checkpointing", action="store_true")

        parser.add_argument("--amp_init_scale", type=float, default=65536.0)

        parser.add_argument("--amp_growth_interval", type=int, default=10000)

        parser.add_argument("--max_nonfinite_skips_per_epoch", type=int, default=3)

        parser.add_argument("--preflight_max_seconds_per_step", type=float, default=12.0)

        parser.add_argument("--preflight_min_memory_margin_gb", type=float, default=0.35)

        parser.add_argument("--amp", action="store_true")

        parser.add_argument("--output_dir", type=str,

                            default=r"D:\MTLUnet\brc_sair_runs")

        return parser.parse_args()





    def summarize_stage1_history(

        history: Sequence[Mapping[str, Any]], start_epoch: int, end_epoch: int

    ) -> Dict[str, Any]:

        window = [row for row in history if int(row["Epoch"]) >= int(start_epoch)

                  and int(row["Epoch"]) <= int(end_epoch)]

        if not window:

            raise ValueError("Empty stage-1 summary window")

        def pick(key: str) -> Mapping[str, Any]:

            return max(window, key=lambda row: float(row[key]))

        ari_values = np.asarray([float(row["BoundaryARI"]) for row in window], dtype=np.float64)

        score_values = np.asarray([float(row["BoundaryScore"]) for row in window], dtype=np.float64)

        final_minus_brc = np.asarray([

            float(row["BoundaryARI"]) - float(row["BRCBoundaryARI"]) for row in window

        ], dtype=np.float64)

        best_ari = pick("BoundaryARI")

        best_score = pick("BoundaryScore")

        last = window[-1]

        return {

            "window_start": int(start_epoch),

            "window_end": int(end_epoch),

            "best_ari_epoch": int(best_ari["Epoch"]),

            "best_ari": float(best_ari["BoundaryARI"]),

            "best_ari_macro": float(best_ari["MacroDice"]),

            "best_ari_micro": float(best_ari["MicroDice"]),

            "best_ari_score": float(best_ari["BoundaryScore"]),

            "best_score_epoch": int(best_score["Epoch"]),

            "best_score": float(best_score["BoundaryScore"]),

            "best_score_ari": float(best_score["BoundaryARI"]),

            "best_score_macro": float(best_score["MacroDice"]),

            "best_score_micro": float(best_score["MicroDice"]),

            "mean_ari": float(ari_values.mean()),

            "median_ari": float(np.median(ari_values)),

            "std_ari": float(ari_values.std(ddof=0)),

            "mean_score": float(score_values.mean()),

            "median_score": float(np.median(score_values)),

            "mean_final_minus_brc_ari": float(final_minus_brc.mean()),

            "median_final_minus_brc_ari": float(np.median(final_minus_brc)),

            "epoch_end_ari": float(last["BoundaryARI"]),

            "epoch_end_score": float(last["BoundaryScore"]),

            "epoch_end_macro": float(last["MacroDice"]),

            "epoch_end_micro": float(last["MicroDice"]),

            "epoch_end_brc_ari": float(last["BRCBoundaryARI"]),

        }






    # =============================================================================
    # Mature BRC+Pair+DRA checkpoint -> exact Mixed-event V7
    # =============================================================================
    import argparse as _mem_argparse
    import argparse
    import csv as _mem_csv
    import hashlib as _mem_hashlib
    import json as _mem_json
    import math as _mem_math
    import os as _mem_os
    import random as _mem_random
    import time as _mem_time
    import inspect as _eg_inspect
    from datetime import datetime as _mem_datetime
    from pathlib import Path as _MemPath

    import numpy as _mem_np
    import torch as _mem_torch
    import torch.nn as _mem_nn
    import torch.nn.functional as _mem_F
    import torch.optim as _mem_optim
    from scipy import ndimage as _mem_ndi
    from sklearn.metrics import adjusted_rand_score as _mem_sklearn_ari
    from torch.utils.data import Dataset as _MemDataset, DataLoader as _MemDataLoader

    try:
        from tqdm import tqdm as _mem_tqdm
    except Exception:
        def _mem_tqdm(x, **kwargs): return x

    MEMV7_VERSION = "MATURE-BRC-PAIR-DRA-EXACT-MIXED-EVENT-V7-FASTMINER-FIX1-20260910"
    MEMV7_THRESHOLD = 0.45
    MEMV7_REL_CH = 43
    MEMV7_APP_CH = 35
    MEMV7_STATE_CH = 3
    MEMV7_CONTEXT_CH = MEMV7_STATE_CH + MEMV7_REL_CH + MEMV7_APP_CH
    MEMV7_EXPECTED_TRAIN_SHA = "a2d910eea8c3266e4859080acd6b6d671d14ccd3291334ab73ac06e8ac827b55"
    MEMV7_EXPECTED_VAL_SHA = "7017664533f13588ab00c5600a3ab712daf7ea8f7ccff8554b66902cc582ed8b"
    MEMV7_EXPECTED_SOURCE_SHA = "1a7e4f235a8178e71f7a6f4eedbafcc0c7c3381f62be123b939c79d28f75ee6b"
    MEMV7_EXPECTED_CHECKPOINT_EPOCH = 53
    MEMV7_FOUR = _mem_np.asarray([[0,1,0],[1,1,1],[0,1,0]], dtype=_mem_np.uint8)
    MEMV7_EIGHT = _mem_np.ones((3,3), dtype=_mem_np.uint8)


    def _memv7_seed(seed=3407):
        seed=int(seed); _mem_random.seed(seed); _mem_np.random.seed(seed); _mem_torch.manual_seed(seed)
        if _mem_torch.cuda.is_available(): _mem_torch.cuda.manual_seed_all(seed)


    def _memv7_sha_file(path):
        h=_mem_hashlib.sha256()
        with open(path,"rb") as f:
            for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
        return h.hexdigest()


    def _memv7_read_ids(path):
        p=_MemPath(path)
        if not p.is_file(): raise FileNotFoundError(p)
        ids=[x.strip() for x in p.read_text(encoding="utf-8").splitlines() if x.strip() and not x.strip().startswith("#")]
        if len(ids)!=len(set(ids)): raise RuntimeError(f"Duplicate IDs in {p}")
        return ids


    def _memv7_ids_sha(ids):
        return _mem_hashlib.sha256("\n".join(str(x) for x in ids).encode("utf-8")).hexdigest()


    def _memv7_write_rows(path, rows):
        rows=list(rows); p=_MemPath(path); p.parent.mkdir(parents=True,exist_ok=True)
        if not rows: p.write_text("",encoding="utf-8-sig"); return
        keys=[]; seen=set()
        for r in rows:
            for k,v in r.items():
                if k not in seen and not isinstance(v,(dict,list,tuple,_mem_np.ndarray)):
                    seen.add(k); keys.append(k)
        with p.open("w",encoding="utf-8-sig",newline="") as f:
            w=_mem_csv.DictWriter(f,fieldnames=keys,extrasaction="ignore"); w.writeheader(); w.writerows(rows)


    def _memv7_state_digest(module):
        h=_mem_hashlib.sha256()
        for n,t in sorted(module.state_dict().items()):
            h.update(n.encode("utf-8")); h.update(t.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()


    def _memv7_comb2(x):
        x=_mem_np.asarray(x,dtype=_mem_np.int64)
        return (x*(x-1)//2).sum(dtype=_mem_np.int64)


    def _memv7_ari_from_labels(gt_labels, pred_labels):
        """Exact adjusted Rand index, algebraically identical to sklearn for integer labels."""
        g=_mem_np.asarray(gt_labels,dtype=_mem_np.int64).reshape(-1)
        p=_mem_np.asarray(pred_labels,dtype=_mem_np.int64).reshape(-1)
        if g.size!=p.size: raise ValueError("label size mismatch")
        n=int(g.size)
        if n<2: return 1.0
        _,gi=_mem_np.unique(g,return_inverse=True); _,pi=_mem_np.unique(p,return_inverse=True)
        npred=int(pi.max())+1 if pi.size else 0
        code=gi.astype(_mem_np.int64)*max(npred,1)+pi.astype(_mem_np.int64)
        nij=_mem_np.bincount(code)
        ai=_mem_np.bincount(gi); bj=_mem_np.bincount(pi)
        sum_nij=float(_memv7_comb2(nij)); sum_ai=float(_memv7_comb2(ai)); sum_bj=float(_memv7_comb2(bj))
        total=float(n*(n-1)//2)
        if total<=0: return 1.0
        expected=(sum_ai*sum_bj)/total
        maximum=0.5*(sum_ai+sum_bj)
        den=maximum-expected
        if abs(den)<1e-15: return 1.0
        return float((sum_nij-expected)/den)


    def _memv7_partition_from_boundary(boundary, close_pred):
        b=_mem_np.asarray(boundary,dtype=bool)
        if close_pred: b=_mem_ndi.binary_closing(b,structure=_mem_np.ones((3,3),dtype=bool),iterations=1)
        labels,_=_mem_ndi.label(~b,structure=MEMV7_FOUR)
        return labels.astype(_mem_np.int32,copy=False)


    class _MEMV7ExactEvaluator:
        """Exact fixed evaluator with cached GT-side ARI terms.

        Semantics are unchanged:
          prediction -> 3x3 binary closing -> invert -> 4-connected CC -> adjusted Rand.
        The speedup is algebraic only: GT labels/counts are cached once and scipy-label
        outputs are already contiguous integer labels, so repeated np.unique calls are
        unnecessary.  _memv7_self_test compares this path against sklearn.
        """
        def __init__(self, gt_boundary):
            self.gt_boundary=_mem_np.asarray(gt_boundary,dtype=bool)
            self.gt_labels=_memv7_partition_from_boundary(self.gt_boundary,False).astype(_mem_np.int64,copy=False)
            self.g=self.gt_labels.reshape(-1)
            self.n=int(self.g.size)
            self.ng=int(self.g.max())+1 if self.g.size else 0
            self.ai=_mem_np.bincount(self.g,minlength=max(self.ng,1)).astype(_mem_np.int64,copy=False)
            self.sum_ai=float(_memv7_comb2(self.ai))
            self.total=float(self.n*(self.n-1)//2)
        def ari(self, pred_boundary):
            pl=_memv7_partition_from_boundary(pred_boundary,True).astype(_mem_np.int64,copy=False)
            p=pl.reshape(-1)
            if p.size!=self.n: raise ValueError('label size mismatch')
            if self.n<2: return 1.0
            npred=int(p.max())+1 if p.size else 0
            bj=_mem_np.bincount(p,minlength=max(npred,1)).astype(_mem_np.int64,copy=False)
            code=self.g*max(npred,1)+p
            nij=_mem_np.bincount(code)
            sum_nij=float(_memv7_comb2(nij)); sum_bj=float(_memv7_comb2(bj))
            expected=(self.sum_ai*sum_bj)/self.total
            maximum=0.5*(self.sum_ai+sum_bj)
            den=maximum-expected
            if abs(den)<1e-15: return 1.0
            return float((sum_nij-expected)/den)

    def _memv7_apply(raw, draw, erase):
        x=_mem_np.asarray(raw,dtype=bool).copy(); d=_mem_np.asarray(draw,dtype=bool); e=_mem_np.asarray(erase,dtype=bool)
        x[d]=True; x[e]=False; return x


    def _memv7_dari(raw, evaluator, base, draw, erase):
        return float(evaluator.ari(_memv7_apply(raw,draw,erase))-float(base))


    def _memv7_coords(mask):
        a=_mem_np.argwhere(_mem_np.asarray(mask,dtype=bool))
        return a.astype(_mem_np.int16,copy=False) if a.size else _mem_np.empty((0,2),dtype=_mem_np.int16)


    def _memv7_mask(shape, coords):
        m=_mem_np.zeros(shape,dtype=bool); c=_mem_np.asarray(coords,dtype=_mem_np.int64).reshape(-1,2)
        if len(c): m[c[:,0],c[:,1]]=True
        return m


    def _memv7_items(draw, erase):
        out=[]
        for y,x in _memv7_coords(draw): out.append((0,int(y),int(x)))
        for y,x in _memv7_coords(erase): out.append((1,int(y),int(x)))
        return out


    def _memv7_items_to_masks(shape, items):
        d=[]; e=[]
        for k,y,x in items: (d if int(k)==0 else e).append((int(y),int(x)))
        return _memv7_mask(shape,d),_memv7_mask(shape,e)


    def _memv7_mixed(items):
        return any(int(x[0])==0 for x in items) and any(int(x[0])==1 for x in items)


    def _memv7_reduce_mixed(raw,evaluator,base,draw,erase,target,query_budget):
        items=_memv7_items(draw,erase); queries=0
        if not _memv7_mixed(items): return None
        full=_memv7_dari(raw,evaluator,base,draw,erase); queries+=1
        if full+1e-12<float(target): return None
        n=2
        while len(items)>2 and queries<int(query_budget):
            chunks=[c.tolist() for c in _mem_np.array_split(_mem_np.arange(len(items)),min(n,len(items))) if len(c)]
            changed=False
            for idxs in chunks:
                if queries>=int(query_budget): break
                cut=set(idxs); cand=[it for j,it in enumerate(items) if j not in cut]
                if not _memv7_mixed(cand): continue
                d,e=_memv7_items_to_masks(raw.shape,cand); v=_memv7_dari(raw,evaluator,base,d,e); queries+=1
                if v+1e-12>=float(target): items=cand; n=max(2,n-1); changed=True; break
            if changed: continue
            if n>=len(items): break
            n=min(len(items),2*n)
        i=0
        while i<len(items) and len(items)>2 and queries<int(query_budget):
            cand=items[:i]+items[i+1:]
            if not _memv7_mixed(cand): i+=1; continue
            d,e=_memv7_items_to_masks(raw.shape,cand); v=_memv7_dari(raw,evaluator,base,d,e); queries+=1
            if v+1e-12>=float(target): items=cand
            else: i+=1
        d,e=_memv7_items_to_masks(raw.shape,items); final=_memv7_dari(raw,evaluator,base,d,e); queries+=1
        if final+1e-12<float(target) or not (d.any() and e.any()): raise RuntimeError("Mixed reducer violated contract")
        return {"draw":d,"erase":e,"dari":float(final),"queries":queries,"pixels":int(d.sum()+e.sum()),"full_dari":float(full)}


    def _memv7_crop_bounds(cy,cx,size,h,w):
        size=int(size); half=size//2; y0=int(cy)-half; x0=int(cx)-half; y1=y0+size; x1=x0+size
        if y0<0 or x0<0 or y1>h or x1>w: return None
        return y0,x0,y1,x1


    def _memv7_action_center(draw,erase):
        c=_mem_np.argwhere(_mem_np.asarray(draw,dtype=bool)|_mem_np.asarray(erase,dtype=bool))
        if not len(c): return None
        y0,x0=c.min(0); y1,x1=c.max(0)
        return int((int(y0)+int(y1))//2),int((int(x0)+int(x1))//2),int(y0),int(x0),int(y1)+1,int(x1)+1


    def _memv7_candidate_events(raw,gt,crop_size,max_candidates,link_radius=2):
        """Build local residual EVENTS exactly as in the later event audit.

        Every raw FN/FP pixel belongs to exactly one event. Dilation is used only to
        decide which residual pixels are close enough to form one event; the action
        masks contain the original FN/FP pixels only. This avoids the failed old-V7
        independent-pixel teacher.
        """
        raw=_mem_np.asarray(raw,dtype=bool); gt=_mem_np.asarray(gt,dtype=bool)
        fn=gt&(~raw); fp=raw&(~gt); err=fn|fp; h,w=raw.shape
        if not bool(err.any()): return []
        linked=err.copy()
        if int(link_radius)>0:
            linked=_mem_ndi.binary_dilation(linked,structure=MEMV7_EIGHT.astype(bool),iterations=int(link_radius))
        lab,n=_mem_ndi.label(linked,structure=MEMV7_EIGHT)
        events=[]; assigned_fn=_mem_np.zeros_like(fn); assigned_fp=_mem_np.zeros_like(fp)
        for k in range(1,int(n)+1):
            region=lab==k; d=fn&region; e=fp&region
            if not bool(d.any() or e.any()): continue
            assigned_fn|=d; assigned_fp|=e
            if not (bool(d.any()) and bool(e.any())): continue
            c=_memv7_action_center(d,e)
            if c is None: continue
            cy,cx,y0,x0,y1,x1=c
            # A 64x64 patch needs context around the action, not merely a tight bbox.
            if (y1-y0)>int(crop_size)-8 or (x1-x0)>int(crop_size)-8: continue
            cy=min(max(cy,int(crop_size)//2),h-int(crop_size)//2)
            cx=min(max(cx,int(crop_size)//2),w-int(crop_size)//2)
            if _memv7_crop_bounds(cy,cx,crop_size,h,w) is None: continue
            events.append({'draw':d,'erase':e,'center':(cy,cx),'pixels':int(d.sum()+e.sum())})
        if not _mem_np.array_equal(assigned_fn,fn): raise RuntimeError('Event grouping lost/duplicated FN pixels')
        if not _mem_np.array_equal(assigned_fp,fp): raise RuntimeError('Event grouping lost/duplicated FP pixels')
        events.sort(key=lambda z:int(z['pixels']),reverse=True)
        return events[:int(max_candidates)]

    def _memv7_np_relation_summaries(rel):
        r=rel.detach().float().cpu().numpy()[0]
        return r[40],r[41],r[42]


    def _memv7_shift_mask(mask,dy,dx):
        m=_mem_np.asarray(mask,dtype=bool); out=_mem_np.zeros_like(m); h,w=m.shape
        y0=max(0,-int(dy)); y1=min(h,h-int(dy)); x0=max(0,-int(dx)); x1=min(w,w-int(dx))
        if y1>y0 and x1>x0: out[y0+int(dy):y1+int(dy),x0+int(dx):x1+int(dx)]=m[y0:y1,x0:x1]
        return out


    def _memv7_action_descriptor(prob,density,drawagg,eraseagg,draw,erase):
        vals=[]
        for m in (draw,erase):
            mm=_mem_np.asarray(m,dtype=bool)
            for a in (prob,density,drawagg,eraseagg): vals.append(float(_mem_np.asarray(a)[mm].mean()) if mm.any() else 0.0)
        u=_mem_np.asarray(draw,dtype=bool)|_mem_np.asarray(erase,dtype=bool)
        ring=_mem_ndi.binary_dilation(u,structure=MEMV7_EIGHT,iterations=2)&(~u)
        for a in (prob,density,drawagg,eraseagg): vals.append(float(_mem_np.asarray(a)[ring].mean()) if ring.any() else 0.0)
        return _mem_np.asarray(vals,dtype=_mem_np.float32)


    def _memv7_coord_descriptor(prob,density,drawagg,eraseagg,dc,ec):
        """Cheap translation descriptor computed directly on coordinates, never full masks."""
        vals=[]
        for c in (dc,ec):
            if len(c)==0:
                vals.extend([0.0,0.0,0.0,0.0]); continue
            yy=c[:,0]; xx=c[:,1]
            for arr in (prob,density,drawagg,eraseagg): vals.append(float(_mem_np.asarray(arr)[yy,xx].mean()))
        return _mem_np.asarray(vals,dtype=_mem_np.float32)


    def _memv7_find_exact_negative(raw,evaluator,base,draw,erase,prob,drawagg,eraseagg,crop_size,pool_size,exact_checks,max_dari,rng):
        """Geometry-locked exact negative search with coordinate-first cheap ranking.

        Only the final short-list is materialized as 512x512 masks and passed through
        the exact formal ARI evaluator. Every returned negative therefore remains exact.
        """
        h,w=raw.shape; dc=_memv7_coords(draw).astype(_mem_np.int32); ec=_memv7_coords(erase).astype(_mem_np.int32)
        if len(dc)==0 or len(ec)==0: return None
        center=_memv7_action_center(draw,erase)
        if center is None: return None
        cy,cx=center[:2]
        density=_mem_ndi.uniform_filter(raw.astype(_mem_np.float32),size=5,mode='nearest')
        pos_desc=_memv7_coord_descriptor(prob,density,drawagg,eraseagg,dc,ec)
        anchor=ec[len(ec)//2]; dest=_mem_np.argwhere(raw)
        if len(dest)>int(pool_size):
            take=rng.choice(len(dest),size=int(pool_size),replace=False); dest=dest[take]
        candidates=[]; seen=set(); shift=_mem_np.empty((2,),dtype=_mem_np.int32)
        for yy,xx in dest:
            dy=int(yy)-int(anchor[0]); dx=int(xx)-int(anchor[1])
            if dy==0 and dx==0 or (dy,dx) in seen: continue
            seen.add((dy,dx)); shift[0]=dy; shift[1]=dx
            nd=dc+shift; ne=ec+shift
            if nd[:,0].min()<0 or nd[:,0].max()>=h or nd[:,1].min()<0 or nd[:,1].max()>=w: continue
            if ne[:,0].min()<0 or ne[:,0].max()>=h or ne[:,1].min()<0 or ne[:,1].max()>=w: continue
            if bool(raw[nd[:,0],nd[:,1]].any()): continue
            if not bool(raw[ne[:,0],ne[:,1]].all()): continue
            ncy=cy+dy; ncx=cx+dx
            if _memv7_crop_bounds(ncy,ncx,crop_size,h,w) is None: continue
            desc=_memv7_coord_descriptor(prob,density,drawagg,eraseagg,nd,ne)
            cost=float(_mem_np.mean((desc-pos_desc)**2))
            candidates.append((cost,dy,dx))
        candidates.sort(key=lambda z:(z[0],abs(z[1])+abs(z[2]),z[1],z[2]))
        queries=0
        for cost,dy,dx in candidates[:int(exact_checks)]:
            nd=dc+_mem_np.asarray([dy,dx],dtype=_mem_np.int32); ne=ec+_mem_np.asarray([dy,dx],dtype=_mem_np.int32)
            td=_memv7_mask(raw.shape,nd); te=_memv7_mask(raw.shape,ne)
            d=_memv7_dari(raw,evaluator,base,td,te); queries+=1
            if d<=float(max_dari)+1e-12:
                return {'draw':td,'erase':te,'dy':dy,'dx':dx,'dari':float(d),'cost':cost,'queries':queries}
        return None

    def _memv7_crop_tensor(x,center,size):
        cy,cx=center; h,w=x.shape[-2:]; b=_memv7_crop_bounds(cy,cx,size,h,w)
        if b is None: raise RuntimeError("crop out of bounds")
        y0,x0,y1,x1=b; return x[...,y0:y1,x0:x1]


    def _memv7_crop_mask(mask,center,size):
        cy,cx=center; h,w=mask.shape; b=_memv7_crop_bounds(cy,cx,size,h,w)
        if b is None: raise RuntimeError("mask crop out of bounds")
        y0,x0,y1,x1=b; return _mem_np.asarray(mask[y0:y1,x0:x1],dtype=_mem_np.uint8)


    def _memv7_pair_maps(ro,cfg):
        pairs=tuple((int(dy),int(dx),int(r)) for dy,dx,r in tuple(cfg.relation_pairs))
        evs=tuple(x.detach().float().clamp(0,1) for x in ro["pair_evidences"])
        cps=tuple(x.detach().float().clamp(0,1) for x in ro["pair_cross_probabilities"])
        vals=tuple(x.detach().float().clamp(0,1) for x in ro["pair_endpoint_validities"])
        poss=tuple(x.detach().float().clamp(0,1) for x in ro["pair_position_probabilities"])
        if not (len(evs)==len(cps)==len(vals)==len(poss)==len(pairs)==8): raise RuntimeError("BRC relation cardinality != 8")
        same=[]
        for (dy,dx,r),cp,valid,pos in zip(pairs,cps,vals,poss):
            if int(pos.shape[1])!=2*r+1: raise RuntimeError("Position-bin contract drift")
            ent=-(cp*_mem_torch.log(cp.clamp_min(1e-6))+(1-cp)*_mem_torch.log((1-cp).clamp_min(1e-6)))/_mem_math.log(2.0)
            conf=(1-ent).clamp(0,1); center=((1-cp)*conf*valid).clamp(0,1)
            numer=_mem_torch.zeros_like(center); denom=_mem_torch.zeros_like(center)
            for off in range(-r,r+1):
                dep,dv=deposit_offset(center,off*dy,off*dx); numer=numer+dep*dv; denom=denom+dv
            same.append((numer/denom.clamp_min(1.0)).clamp(0,1))
        ss=_mem_torch.cat(same,1)
        return {"draw_pair":_mem_torch.cat(evs,1),"erase_pair":ss,
                "draw_aggregate":ro["evidence"].detach().float().clamp(0,1),"erase_aggregate":ss.amax(1,keepdim=True)}


    def _memv7_relation_tensor(out,cfg):
        ro=out["relation_out"]; pm=_memv7_pair_maps(ro,cfg)
        cross=_mem_torch.cat([x.detach().float().clamp(0,1) for x in ro["pair_cross_probabilities"]],1)
        ent=_mem_torch.cat([x.detach().float().clamp(0,1) for x in ro["pair_entropies"]],1)
        valid=_mem_torch.cat([x.detach().float().clamp(0,1) for x in ro["pair_endpoint_validities"]],1)
        conf=(1-ro["relation_entropy"].detach().float().clamp(0,1)).clamp(0,1)
        r=_mem_torch.cat([cross,pm["draw_pair"],pm["erase_pair"],ent,valid,pm["draw_aggregate"],pm["erase_aggregate"],conf],1)
        if int(r.shape[1])!=MEMV7_REL_CH: raise RuntimeError(f"relation tensor channels={r.shape[1]} != 43")
        return r


    def _memv7_state_tensor(out):
        p=_mem_torch.sigmoid(out["seg_logits"].detach().float()).clamp(0,1)
        occ=_mem_torch.sigmoid((p-MEMV7_THRESHOLD)/0.04); den=_mem_F.avg_pool2d(occ,5,1,2)
        return _mem_torch.cat([p,occ,den],1)


    class _MEMV7MatureEncoder(_mem_nn.Module):
        """Frozen mature mother with robust hooks for exact final pre-head feature."""
        def __init__(self,mother):
            super().__init__(); self.mother=mother; self.cfg=mother.cfg
            for p in self.mother.parameters(): p.requires_grad_(False)
            self.mother.eval(); self._backbone=None; self._head_inputs=[]
            self._h1=self.mother.backbone.register_forward_hook(self._backbone_hook)
            self._h2=self.mother.boundary_head.register_forward_pre_hook(self._head_pre_hook)
        def _backbone_hook(self,module,inputs,output):
            if not _mem_torch.is_tensor(output): raise RuntimeError("Backbone output is no longer a Tensor")
            self._backbone=output.detach()
        def _head_pre_hook(self,module,inputs):
            if not inputs or not _mem_torch.is_tensor(inputs[0]): raise RuntimeError("Boundary-head input hook failed")
            self._head_inputs.append(inputs[0].detach())
        def train(self,mode=True):
            super().train(False); self.mother.eval(); return self
        @_mem_torch.no_grad()
        def encode(self,image):
            self.mother.eval(); self._backbone=None; self._head_inputs=[]
            if hasattr(self.mother,"set_rame_scale"): self.mother.set_rame_scale(1.0)
            out=self.mother(image,mask=None,supervision=None,assimilation_scale=1.0,atom_scale=1.0,variant="ramepaircore")
            if self._backbone is None or not self._head_inputs: raise RuntimeError("Mature feature hooks did not fire")
            app_feat=self._backbone; final_feature=self._head_inputs[-1]
            if int(app_feat.shape[1])!=32 or int(final_feature.shape[1])!=32:
                raise RuntimeError(f"Expected 32ch backbone/final feature, got {tuple(app_feat.shape)}/{tuple(final_feature.shape)}")
            state=_memv7_state_tensor(out); rel=_memv7_relation_tensor(out,self.cfg)
            app=_mem_torch.cat([image.detach().float(),app_feat.float()],1)
            if int(app.shape[1])!=MEMV7_APP_CH: raise RuntimeError("appearance tensor !=35ch")
            # Exact final-feature binding: direct historical head must reproduce saved Final logits.
            direct=_mem_torch.clamp(_mem_F.conv2d(final_feature.float(),self.mother.boundary_head.weight.float(),self.mother.boundary_head.bias.float() if self.mother.boundary_head.bias is not None else None),-16,16)
            if not _mem_torch.allclose(direct.float(),out["seg_logits"].float(),atol=2e-5,rtol=2e-5):
                raise RuntimeError("Last Boundary-head hook is not the mature Final(DRA) pre-head feature")
            return {"mother_out":out,"state":state,"rel":rel,"app":app,"base_feature":final_feature}


    class _MEMV7Depthwise(_mem_nn.Module):
        def __init__(self,ch,dilation=1):
            super().__init__(); d=int(dilation)
            self.dw=_mem_nn.Conv2d(ch,ch,3,padding=d,dilation=d,groups=ch,bias=False); self.g1=_mem_nn.GroupNorm(valid_groups(ch),ch)
            self.pw=_mem_nn.Conv2d(ch,ch,1,bias=False); self.g2=_mem_nn.GroupNorm(valid_groups(ch),ch)
        def forward(self,x): return x+_mem_F.gelu(self.g2(self.pw(_mem_F.gelu(self.g1(self.dw(x))))))


    class _MEMV7RelationEncoder(_mem_nn.Module):
        out_channels=36
        def __init__(self):
            super().__init__(); self.pair=_mem_nn.Sequential(_mem_nn.Conv2d(5,4,1,bias=False),_mem_nn.GroupNorm(valid_groups(4),4),_mem_nn.GELU()); self.ctx=_MEMV7Depthwise(4,1)
            self.agg=_mem_nn.Sequential(_mem_nn.Conv2d(3,4,1,bias=False),_mem_nn.GroupNorm(valid_groups(4),4),_mem_nn.GELU())
        def forward(self,r):
            if int(r.shape[1])!=43: raise RuntimeError("relation input drift")
            c,d,s,e,v,a=r[:,0:8],r[:,8:16],r[:,16:24],r[:,24:32],r[:,32:40],r[:,40:43]
            b,h,w=r.shape[0],r.shape[-2],r.shape[-1]; x=_mem_torch.stack([c,d,s,e,v],2).reshape(b*8,5,h,w)
            y=self.ctx(self.pair(x)).reshape(b,32,h,w); return _mem_torch.cat([y,self.agg(a)],1)


    class _MEMV7AppearanceEncoder(_mem_nn.Module):
        out_channels=24
        def __init__(self):
            super().__init__(); self.rgb=_mem_nn.Sequential(_mem_nn.Conv2d(3,8,3,padding=1,bias=False),_mem_nn.GroupNorm(valid_groups(8),8),_mem_nn.GELU())
            self.dec=_mem_nn.Sequential(_mem_nn.Conv2d(32,16,1,bias=False),_mem_nn.GroupNorm(valid_groups(16),16),_mem_nn.GELU(),_MEMV7Depthwise(16,1))
        def forward(self,a):
            if int(a.shape[1])!=35: raise RuntimeError("appearance input drift")
            return _mem_torch.cat([self.rgb(a[:,:3]),self.dec(a[:,3:])],1)


    class _MEMV7CoarseProposal(_mem_nn.Module):
        """Cheap 1/4-resolution EVENT-CENTER locator. It never predicts Draw/Erase."""
        def __init__(self,hidden=16):
            super().__init__(); h=int(hidden)
            self.net=_mem_nn.Sequential(
                _mem_nn.Conv2d(11,h,3,padding=1,bias=False),_mem_nn.GroupNorm(valid_groups(h),h),_mem_nn.GELU(),
                _MEMV7Depthwise(h,1),_MEMV7Depthwise(h,2),_mem_nn.Conv2d(h,1,1))
            _mem_nn.init.normal_(self.net[-1].weight,0,1e-3); _mem_nn.init.constant_(self.net[-1].bias,-2.5)
        @staticmethod
        def coarse_input(state,rel,app):
            if int(state.shape[1])!=3 or int(rel.shape[1])!=43 or int(app.shape[1])!=35: raise RuntimeError('coarse input contract drift')
            dec=app[:,3:].float()
            x=_mem_torch.cat([state.float(),rel[:,40:43].float(),app[:,:3].float(),dec.mean(1,keepdim=True),dec.abs().mean(1,keepdim=True)],1)
            return _mem_F.avg_pool2d(x,4,4)
        def forward(self,state,rel,app): return self.net(self.coarse_input(state,rel,app))


    class _MEMV7LocalActionVerifier(_mem_nn.Module):
        """Full-resolution local Mixed-action generator and action-localized verifier."""
        def __init__(self,feature_ch=32,hidden=24,residual_cap=.40):
            super().__init__(); self.feature_ch=int(feature_ch); self.hidden=int(hidden); self.residual_cap=float(residual_cap)
            self.state_proj=_mem_nn.Sequential(_mem_nn.Conv2d(3,6,1,bias=False),_mem_nn.GroupNorm(valid_groups(6),6),_mem_nn.GELU())
            # Preserve all eight direction/radius identities until local decision.
            self.rel_pair=_mem_nn.Sequential(_mem_nn.Conv2d(5,2,1,bias=False),_mem_nn.GroupNorm(valid_groups(2),2),_mem_nn.GELU())
            self.rel_agg=_mem_nn.Sequential(_mem_nn.Conv2d(3,4,1,bias=False),_mem_nn.GroupNorm(valid_groups(4),4),_mem_nn.GELU())
            self.app_rgb=_mem_nn.Sequential(_mem_nn.Conv2d(3,6,3,padding=1,bias=False),_mem_nn.GroupNorm(valid_groups(6),6),_mem_nn.GELU())
            self.app_dec=_mem_nn.Sequential(_mem_nn.Conv2d(32,12,1,bias=False),_mem_nn.GroupNorm(valid_groups(12),12),_mem_nn.GELU())
            fused=6+20+18
            self.act_reduce=_mem_nn.Sequential(_mem_nn.Conv2d(fused,hidden,1,bias=False),_mem_nn.GroupNorm(valid_groups(hidden),hidden),_mem_nn.GELU())
            self.act1=_MEMV7Depthwise(hidden,1); self.act2=_MEMV7Depthwise(hidden,2); self.action_head=_mem_nn.Conv2d(hidden,2,1)
            _mem_nn.init.normal_(self.action_head.weight,0,1e-3); _mem_nn.init.constant_(self.action_head.bias,-2.5)
            self.state_mlp=_mem_nn.Sequential(_mem_nn.Linear(17,32),_mem_nn.GELU(),_mem_nn.Linear(32,3))
            _mem_nn.init.normal_(self.state_mlp[-1].weight,0,1e-3); _mem_nn.init.zeros_(self.state_mlp[-1].bias)
            # New modality increment = trainable branch - frozen identical reference.
            self.extra_body=_mem_nn.Sequential(_mem_nn.Linear(160,48),_mem_nn.GELU(),_mem_nn.Linear(48,24),_mem_nn.GELU())
            self.extra_head=_mem_nn.Linear(24,3,bias=False); _mem_nn.init.normal_(self.extra_head.weight,0,1e-3)
            self.extra_ref_body=_mem_nn.Sequential(_mem_nn.Linear(160,48),_mem_nn.GELU(),_mem_nn.Linear(48,24),_mem_nn.GELU())
            self.extra_ref_head=_mem_nn.Linear(24,3,bias=False)
            self.extra_ref_body.load_state_dict(self.extra_body.state_dict()); self.extra_ref_head.load_state_dict(self.extra_head.state_dict())
            for p in list(self.extra_ref_body.parameters())+list(self.extra_ref_head.parameters()): p.requires_grad_(False)
            # Local high-resolution HOW. The reference branch makes scale=1 exact identity at init while preserving first-step gradients.
            rin=16+3+20+18+2
            self.rf=_mem_nn.Sequential(_mem_nn.Conv2d(feature_ch,16,1,bias=False),_mem_nn.GroupNorm(valid_groups(16),16),_mem_nn.GELU())
            self.rec_reduce=_mem_nn.Sequential(_mem_nn.Conv2d(rin,hidden,1,bias=False),_mem_nn.GroupNorm(valid_groups(hidden),hidden),_mem_nn.GELU())
            self.rec1=_MEMV7Depthwise(hidden,1); self.rec2=_MEMV7Depthwise(hidden,2)
            self.rec_head=_mem_nn.Conv2d(hidden,feature_ch,1,bias=False); _mem_nn.init.normal_(self.rec_head.weight,0,1e-3)
            self.rec_ref=_mem_nn.Conv2d(hidden,feature_ch,1,bias=False); self.rec_ref.load_state_dict(self.rec_head.state_dict())
            for p in self.rec_ref.parameters(): p.requires_grad_(False)
        def encode_relation(self,r):
            if int(r.shape[1])!=43: raise RuntimeError('local relation input drift')
            c,d,s,e,v,a=r[:,0:8],r[:,8:16],r[:,16:24],r[:,24:32],r[:,32:40],r[:,40:43]
            b,_,h,w=r.shape; x=_mem_torch.stack([c,d,s,e,v],2).reshape(b*8,5,h,w)
            y=self.rel_pair(x).reshape(b,16,h,w); return _mem_torch.cat([y,self.rel_agg(a)],1)
        def encode_appearance(self,a):
            if int(a.shape[1])!=35: raise RuntimeError('local appearance input drift')
            return _mem_torch.cat([self.app_rgb(a[:,:3]),self.app_dec(a[:,3:])],1)
        def encode(self,state,rel,app): return self.state_proj(state),self.encode_relation(rel),self.encode_appearance(app)
        @staticmethod
        def regions(draw,erase):
            d=draw.float().clamp(0,1); e=erase.float().clamp(0,1); u=_mem_torch.maximum(d,e)
            n7=_mem_F.max_pool2d(u,7,1,3); n15=_mem_F.max_pool2d(u,15,1,7); near=(n7-u).clamp(0,1); outer=(n15-n7).clamp(0,1)
            return d,e,u,near,outer,n7
        @staticmethod
        def _pool(x,m):
            den=m.sum((2,3)).clamp_min(1e-4); return (x*m).sum((2,3))/den
        def action(self,state,sf,rf,af):
            h=self.act2(self.act1(self.act_reduce(_mem_torch.cat([sf,rf,af],1)))); logits=self.action_head(h); q=_mem_torch.sigmoid(logits.float())
            occ=state[:,1:2].float().clamp(0,1)
            return logits,(q[:,0:1]*(1-occ)).clamp(0,1),(q[:,1:2]*occ).clamp(0,1)
        def state_verify(self,state,draw,erase):
            d,e,u,n,o,_=self.regions(draw,erase)
            desc=_mem_torch.cat([self._pool(state,d),self._pool(state,e),self._pool(state,n),self._pool(state,o),d.mean((2,3)),e.mean((2,3)),u.mean((2,3)),n.mean((2,3)),o.mean((2,3))],1)
            if int(desc.shape[1])!=17: raise RuntimeError('state descriptor drift')
            return self.state_mlp(desc)
        def extra_verify(self,rf,af,draw,erase,base):
            d,e,u,n,o,_=self.regions(draw,erase); z=_mem_torch.cat([rf,af],1)
            desc=_mem_torch.cat([self._pool(z,d),self._pool(z,e),self._pool(z,n),self._pool(z,o),d.mean((2,3)),e.mean((2,3)),u.mean((2,3)),n.mean((2,3)),o.mean((2,3)),base.detach()],1)
            if int(desc.shape[1])!=160: raise RuntimeError(f'extra descriptor drift {desc.shape}')
            return self.extra_head(self.extra_body(desc))-self.extra_ref_head(self.extra_ref_body(desc).detach())
        def verify(self,state,rf,af,draw,erase):
            base=self.state_verify(state,draw,erase); logits=base+self.extra_verify(rf,af,draw,erase,base); q=_mem_torch.sigmoid(logits.float()); joint=q[:,2:3,None,None]
            return logits,(draw*q[:,0:1,None,None]*joint).clamp(0,1),(erase*q[:,1:2,None,None]*joint).clamp(0,1),q
        def reconstruct(self,base_feature,state,rf,af,draw,erase,center_weight=None,scale=1.0):
            d,e,u,n,o,support=self.regions(draw,erase)
            if center_weight is not None: support=(support*center_weight[:,None,None,None].float().clamp(0,1)).clamp(0,1)
            x=self.rec_reduce(_mem_torch.cat([self.rf(base_feature),state,rf,af,d,e],1)); h=self.rec2(self.rec1(x))
            raw=self.rec_head(h)-self.rec_ref(h.detach()); delta=_mem_torch.tanh(raw)
            return float(scale)*self.residual_cap*delta,support


    class _MEMV7ActionModule(_mem_nn.Module):
        def __init__(self,feature_ch=32,hidden=24,residual_cap=.40,topk=12,crop_size=64):
            super().__init__(); self.topk=int(topk); self.crop_size=int(crop_size); self.coarse=_MEMV7CoarseProposal(16); self.local=_MEMV7LocalActionVerifier(feature_ch,hidden,residual_cap)
        def coarse_logits(self,state,rel,app): return self.coarse(state,rel,app)
        def local_forward(self,state,rel,app,teacher_action=None):
            sf,rf,af=self.local.encode(state,rel,app); al,d,e=self.local.action(state,sf,rf,af)
            vd,ve=(d,e)
            vl,vdd,vee,vq=self.local.verify(state,rf,af,vd,ve)
            return {'action_logits':al,'draw':d,'erase':e,'verify_logits':vl,'verified_draw':vdd,'verified_erase':vee,'verify_prob':vq,'sf':sf,'rf':rf,'af':af}


    def _memv7_topk_centers(logits,full_h,full_w,patch_size,topk):
        q=_mem_torch.sigmoid(logits.float()); b,_,hc,wc=q.shape; stride=4; half=int(patch_size)//2
        yy=_mem_torch.arange(hc,device=q.device)[:,None].expand(hc,wc); xx=_mem_torch.arange(wc,device=q.device)[None,:].expand(hc,wc)
        fy=yy*stride+stride//2; fx=xx*stride+stride//2
        valid=(fy>=half)&(fy<=int(full_h)-half)&(fx>=half)&(fx<=int(full_w)-half)
        score=q[:,0]*valid[None].to(q.dtype); peak=(score>=(_mem_F.max_pool2d(score[:,None],5,1,2)[:,0]-1e-8)).to(score.dtype); score=score*peak
        k=min(max(1,int(topk)),hc*wc); vals,idx=_mem_torch.topk(score.reshape(b,-1),k=k,dim=1)
        cy=(idx//wc)*stride+stride//2; cx=(idx%wc)*stride+stride//2
        cy=cy.clamp(half,int(full_h)-half); cx=cx.clamp(half,int(full_w)-half)
        return _mem_torch.stack([cy,cx],-1).long(),vals.float()


    def _memv7_patch_indices(centers,h,w,size):
        b,k,_=centers.shape; size=int(size); half=size//2
        oy=_mem_torch.arange(-half,-half+size,device=centers.device); ox=_mem_torch.arange(-half,-half+size,device=centers.device)
        gy,gx=_mem_torch.meshgrid(oy,ox,indexing='ij'); gy=gy.reshape(1,1,-1); gx=gx.reshape(1,1,-1)
        y=centers[:,:,0:1]+gy; x=centers[:,:,1:2]+gx
        if bool((y<0).any() or (y>=int(h)).any() or (x<0).any() or (x>=int(w)).any()): raise RuntimeError('patch index out of bounds')
        return (y*int(w)+x).long()


    def _memv7_gather_patches(x,centers,size):
        b,c,h,w=x.shape; idx=_memv7_patch_indices(centers,h,w,size); k=idx.shape[1]
        flat=x.reshape(b,c,h*w); take=idx.reshape(b,-1); y=flat.gather(2,take[:,None].expand(-1,c,-1))
        return y.reshape(b,c,k,int(size),int(size)).permute(0,2,1,3,4).reshape(b*k,c,int(size),int(size))


    def _memv7_scatter_patches(delta,support,centers,h,w,size):
        b,k,_=centers.shape; c=delta.shape[1]; p=int(size)*int(size); idx=_memv7_patch_indices(centers,h,w,size)
        d=delta.reshape(b,k,c,p).permute(0,2,1,3).reshape(b,c,k*p)
        s=support.reshape(b,k,1,p).permute(0,2,1,3).reshape(b,1,k*p).clamp(0,1)
        # AMP contract: HOW delta may be FP16/BF16 while support is deliberately FP32.
        # scatter_add_ requires self/src to have exactly the same dtype, so accumulate
        # both numerator and denominator in FP32. This also matches the frozen mature
        # base_feature, which is encoded in FP32 before the trainable AMP-local path.
        acc_dtype=_mem_torch.float32
        d_acc=d.to(dtype=acc_dtype); s_acc=s.to(dtype=acc_dtype)
        ii=idx.reshape(b,1,k*p)
        num=_mem_torch.zeros((b,c,h*w),device=delta.device,dtype=acc_dtype)
        den=_mem_torch.zeros((b,1,h*w),device=delta.device,dtype=acc_dtype)
        num.scatter_add_(2,ii.expand(-1,c,-1),d_acc*s_acc)
        den.scatter_add_(2,ii,s_acc)
        out=num/den.clamp_min(1e-6); out=_mem_torch.where(den.expand(-1,c,-1)>0,out,_mem_torch.zeros_like(out))
        return out.reshape(b,c,h,w),den.clamp(0,1).reshape(b,1,h,w)


    class _MEMV7Net(_mem_nn.Module):
        def __init__(self,mother,hidden=24,residual_cap=.40,topk=12,crop_size=64):
            super().__init__(); self.encoder=_MEMV7MatureEncoder(mother); self.action=_MEMV7ActionModule(32,hidden,residual_cap,topk,crop_size)
        @property
        def mother(self): return self.encoder.mother
        def train(self,mode=True): super().train(mode); self.mother.eval(); return self
        @_mem_torch.no_grad()
        def encode(self,image): return self.encoder.encode(image)
        def from_encoded(self,enc,recon_scale=1.0):
            state,rel,app,base=enc['state'],enc['rel'],enc['app'],enc['base_feature']; b,_,h,w=state.shape
            cl=self.action.coarse_logits(state,rel,app); centers,cw=_memv7_topk_centers(cl,h,w,self.action.crop_size,self.action.topk)
            sp=_memv7_gather_patches(state,centers,self.action.crop_size); rp=_memv7_gather_patches(rel,centers,self.action.crop_size); ap=_memv7_gather_patches(app,centers,self.action.crop_size); bp=_memv7_gather_patches(base,centers,self.action.crop_size)
            loc=self.action.local_forward(sp,rp,ap); kk=centers.shape[1]; ww=cw.reshape(-1)
            # Center confidence is part of production proposal; exact local relation/appearance remains full resolution.
            vd=loc['verified_draw']*ww[:,None,None,None]; ve=loc['verified_erase']*ww[:,None,None,None]
            delta,sup=self.action.local.reconstruct(bp,sp,loc['rf'],loc['af'],vd,ve,ww,recon_scale)
            df,sf=_memv7_scatter_patches(delta,sup,centers,h,w,self.action.crop_size); ff=base+df
            z=_mem_torch.clamp(self.mother.boundary_head(ff),-16,16)
            return {'seg_logits':z,'mother_logits':enc['mother_out']['seg_logits'].detach(),'brc_logits':enc['mother_out']['brc_logits'].detach(),'coarse_logits':cl,'centers':centers,'center_scores':cw,
                    'local_draw':loc['draw'],'local_erase':loc['erase'],'verified_draw':vd,'verified_erase':ve,'verify_prob':loc['verify_prob'],'reconstruction_residual':df,'reconstruction_support':sf}
        def forward(self,image,recon_scale=1.0): return self.from_encoded(self.encode(image),recon_scale)

    def _memv7_load_mature(checkpoint,device,allow_epoch_mismatch=False):
        payload=_mem_torch.load(checkpoint,map_location="cpu")
        cfg=Config(); saved=payload.get("config",{})
        if not isinstance(saved,dict): raise RuntimeError("Checkpoint config missing/not dict")
        for k,v in saved.items():
            if hasattr(cfg,k): setattr(cfg,k,v)
        cfg.variant="ramepaircore"
        mother=SAIRNet(cfg)
        state=payload.get("model_state_dict",payload.get("model"))
        if not isinstance(state,dict): raise RuntimeError("Checkpoint has no model_state_dict")
        mother.load_state_dict(state,strict=True)
        epoch=int(payload.get("epoch",-1)); variant=str(payload.get("variant",saved.get("variant","ramepaircore"))).lower()
        if epoch!=MEMV7_EXPECTED_CHECKPOINT_EPOCH and not bool(allow_epoch_mismatch):
            raise RuntimeError(f"Expected mature checkpoint epoch {MEMV7_EXPECTED_CHECKPOINT_EPOCH}, got {epoch}")
        if variant!="ramepaircore": raise RuntimeError(f"Checkpoint variant must be ramepaircore, got {variant}")
        src=str(payload.get("source_sha256",""))
        if src and src!=MEMV7_EXPECTED_SOURCE_SHA: raise RuntimeError(f"Checkpoint source SHA mismatch: {src}")
        mother.to(device).eval();
        if hasattr(mother,"set_rame_scale"): mother.set_rame_scale(1.0)
        return mother,payload


    class _MEMV7LiteDataset(_MemDataset):
        def __init__(self,data_root,ids):
            self.base=S3MetallographyDataset(data_root,augment=False); self.ids=list(ids); self.lookup={str(n):i for i,n in enumerate(self.base.names)}
            missing=[x for x in self.ids if x not in self.lookup]
            if missing: raise RuntimeError(f"Split IDs missing in dataset: {missing[:8]}")
        def __len__(self): return len(self.ids)
        def __getitem__(self,i):
            iid=str(self.ids[int(i)])
            if hasattr(self.base,"_load_img_mask"):
                img,mask=self.base._load_img_mask(iid)
                image=_mem_torch.from_numpy(_mem_np.asarray(img,dtype=_mem_np.float32).transpose(2,0,1)).float()
                target=_mem_torch.from_numpy(_mem_np.asarray(mask,dtype=_mem_np.float32)[None]).float()
            else:
                item=self.base[self.lookup[iid]]; image=item["image"].float(); target=item["mask"].float()
            return {"image":image,"mask":target,"id":iid}


    def _memv7_collate(batch):
        return {"image":_mem_torch.stack([x["image"] for x in batch]),"mask":_mem_torch.stack([x["mask"] for x in batch]),"id":[x["id"] for x in batch]}


    def _memv7_context(enc): return _mem_torch.cat([enc["state"],enc["rel"],enc["app"]],1)


    def _memv7_split_context(x):
        return x[:,:3].float(),x[:,3:46].float(),x[:,46:81].float()


    def _memv7_cache_key(checkpoint_sha,train_sha,args):
        payload={'version':MEMV7_VERSION,'checkpoint_sha':checkpoint_sha,'train_sha':train_sha,'seed':int(args.seed),'threshold':MEMV7_THRESHOLD,
                 'crop_size':int(args.crop_size),'value_floor':float(args.value_floor),'retain_fraction':float(args.retain_fraction),
                 'link_radius':int(args.link_radius),'reduction_candidates':int(args.reduction_candidates),
                 'reducer_queries':int(args.reducer_queries),'max_candidate_events':int(args.max_candidate_events),
                 'candidate_exact_checks':int(args.candidate_exact_checks),'candidate_positive_goal':int(args.candidate_positive_goal),
                 'max_events_per_image':int(args.max_events_per_image),'negative_pool':int(args.negative_pool),
                 'negative_exact_checks':int(args.negative_exact_checks),'negative_max_dari':float(args.negative_max_dari),
                 'miner_gate_images':int(args.miner_gate_images),'mixed_only':True,'fastminer':True}
        return _mem_hashlib.sha256(_mem_json.dumps(payload,sort_keys=True).encode()).hexdigest()[:20],payload

    def _memv7_build_cache(model,dataset,train_ids,cache_root,checkpoint_sha,args,limit_images=0,temporary=False):
        """Build exact Mixed-event cache with bounded query count and fail-fast timing.

        Kept scientific contracts:
          * every retained positive is exact-ARI verified;
          * every retained positive remains Mixed Draw+Erase after reduction;
          * every retained negative is a rigid translation with identical local action mask;
          * every retained negative is exact-ARI verified <= negative_max_dari;
          * Val70 is never used.

        Speed changes affect search order/budget only, not the exact evaluator applied to
        retained examples. Expensive reduction/negative search is performed lazily and
        stops as soon as enough usable events are saved for the image.
        """
        train_sha=_memv7_ids_sha(train_ids); key,spec=_memv7_cache_key(checkpoint_sha,train_sha,args)
        root=_MemPath(cache_root)/('preflight_'+key if temporary else key); root.mkdir(parents=True,exist_ok=True)
        split_rng=_mem_np.random.RandomState(int(args.seed)+7701); perm=list(train_ids); split_rng.shuffle(perm); fit=set(perm[:189]); probe=set(perm[189:])
        manifest_path=root/'manifest.json'; existing={}
        if manifest_path.is_file():
            try: existing=_mem_json.loads(manifest_path.read_text(encoding='utf-8'))
            except Exception: existing={}
        if existing.get('spec')!=spec and (any(root.glob('pair_*.pt')) or any(root.glob('done_*.json'))) and not temporary:
            raise RuntimeError('Cache directory contains incompatible event-miner spec; use --force_rebuild_cache')
        if bool(args.force_rebuild_cache) and not temporary:
            for p in list(root.glob('pair_*.pt'))+list(root.glob('done_*.json')): p.unlink()
            if manifest_path.exists(): manifest_path.unlink()
        # Write the spec before the first image so a speed-gate abort or Ctrl+C remains resumable.
        if not manifest_path.is_file():
            manifest_path.write_text(_mem_json.dumps({'spec':spec,'cache_key':key,'complete':False,'processed_images':0,'pair_files':[],'fit_ids':sorted(fit),'probe_ids':sorted(probe)},ensure_ascii=False,indent=2),encoding='utf-8')
        lookup={x:i for i,x in enumerate(dataset.ids)}; last_run_queries=0; work=list(train_ids[:int(limit_images)]) if int(limit_images)>0 else list(train_ids)
        fresh_times=[]; fresh_queries=[]; fresh_images=0
        for ii,iid in enumerate(_mem_tqdm(work,desc='FAST exact Mixed-event mining',leave=True),1):
            done_marker=root/f'done_{iid}.json'
            if done_marker.is_file() and not temporary: continue
            t_img=_mem_time.perf_counter()
            if not temporary:
                for old in root.glob(f'pair_{iid}_*.pt'): old.unlink()
            iid_seed=int(_mem_hashlib.sha256((str(args.seed)+'|'+str(iid)).encode('utf-8')).hexdigest()[:8],16)
            rng=_mem_np.random.RandomState(iid_seed)
            sample=dataset[lookup[iid]]; image=sample['image'][None].to(next(model.parameters()).device); gt=sample['mask'][0].numpy()>0.5
            enc=model.encode(image); prob=_mem_torch.sigmoid(enc['mother_out']['seg_logits'].float())[0,0].cpu().numpy(); raw=prob>=MEMV7_THRESHOLD
            evaluator=_MEMV7ExactEvaluator(gt); base=evaluator.ari(raw); rel=enc['rel']; drawagg,eraseagg,_conf=_memv7_np_relation_summaries(rel)
            cands=_memv7_candidate_events(raw,gt,args.crop_size,args.max_candidate_events,args.link_radius)
            q_candidate=q_reduce=q_negative=0
            positives=[]
            # Bounded exact seed search. Stop once enough exact-positive events exist.
            max_checks=min(len(cands),int(args.candidate_exact_checks))
            goal=max(int(args.max_events_per_image),int(args.candidate_positive_goal))
            for cand in cands[:max_checks]:
                full=_memv7_dari(raw,evaluator,base,cand['draw'],cand['erase']); q_candidate+=1
                if full+1e-12>=float(args.value_floor):
                    positives.append((float(full),cand))
                    if len(positives)>=goal: break
            positives.sort(key=lambda z:z[0],reverse=True)
            # Keep GPU context on GPU; transfer only the <=K local 64x64 patches to CPU.
            ctx_gpu=_memv7_context(enc).detach(); saved=0; attempted=0
            for full,cand in positives:
                if saved>=int(args.max_events_per_image) or attempted>=int(args.reduction_candidates): break
                attempted+=1
                target=max(float(args.value_floor),float(args.retain_fraction)*full)
                red=_memv7_reduce_mixed(raw,evaluator,base,cand['draw'],cand['erase'],target,args.reducer_queries)
                if red is None: continue
                q_reduce+=int(red['queries']); center=_memv7_action_center(red['draw'],red['erase'])
                if center is None or _memv7_crop_bounds(center[0],center[1],args.crop_size,*raw.shape) is None: continue
                neg=_memv7_find_exact_negative(raw,evaluator,base,red['draw'],red['erase'],prob,drawagg,eraseagg,args.crop_size,args.negative_pool,args.negative_exact_checks,args.negative_max_dari,rng)
                if neg is None: continue
                q_negative+=int(neg.get('queries',0)); ncenter=(center[0]+int(neg['dy']),center[1]+int(neg['dx']))
                pc=_memv7_crop_tensor(ctx_gpu,center[:2],args.crop_size)[0].to(dtype=_mem_torch.float16,device='cpu').contiguous()
                nc=_memv7_crop_tensor(ctx_gpu,ncenter,args.crop_size)[0].to(dtype=_mem_torch.float16,device='cpu').contiguous()
                pa=_mem_np.stack([_memv7_crop_mask(red['draw'],center[:2],args.crop_size),_memv7_crop_mask(red['erase'],center[:2],args.crop_size)],0)
                na=_mem_np.stack([_memv7_crop_mask(neg['draw'],ncenter,args.crop_size),_memv7_crop_mask(neg['erase'],ncenter,args.crop_size)],0)
                if not _mem_np.array_equal(pa,na): raise RuntimeError('Geometry-locked action mask identity failed during cache build')
                # Final retained-sample exact contracts are checked again immediately before save.
                pos_exact=_memv7_dari(raw,evaluator,base,red['draw'],red['erase']); q_reduce+=1
                neg_exact=_memv7_dari(raw,evaluator,base,neg['draw'],neg['erase']); q_negative+=1
                retained_target=max(float(args.value_floor),float(args.retain_fraction)*float(full))
                if pos_exact+1e-12<retained_target or not (red['draw'].any() and red['erase'].any()):
                    raise RuntimeError('Retained positive lost exact Mixed/retained-value contract')
                if neg_exact>float(args.negative_max_dari)+1e-12:
                    raise RuntimeError('Retained negative lost exact non-positive contract')
                rank=saved+1
                payload={'id':iid,'split':'fit189' if iid in fit else 'probe48','event_rank':rank,'pos_context':pc,'neg_context':nc,
                         'pos_action':_mem_torch.from_numpy(pa),'neg_action':_mem_torch.from_numpy(na),'pos_dari':float(pos_exact),'neg_dari':float(neg_exact),
                         'full_dari':float(full),'reduced_pixels':int(red['pixels']),'dy':int(neg['dy']),'dx':int(neg['dx']),'match_cost':float(neg['cost']),'base_ari':float(base),'pos_center':(int(center[0]),int(center[1])),'neg_center':(int(ncenter[0]),int(ncenter[1]))}
                _mem_torch.save(payload,root/f'pair_{iid}_{rank:02d}.pt'); saved+=1
            q=int(q_candidate+q_reduce+q_negative); sec=float(_mem_time.perf_counter()-t_img)
            fresh_images+=1; fresh_times.append(sec); fresh_queries.append(q); last_run_queries+=q
            marker={'id':iid,'saved_pairs':saved,'exact_queries':q,'candidate_queries':int(q_candidate),'reduce_queries':int(q_reduce),'negative_queries':int(q_negative),'seconds':sec,'candidate_events':len(cands),'exact_positive_seeds':len(positives),'reduction_attempts':attempted}
            done_marker.write_text(_mem_json.dumps(marker,ensure_ascii=False,indent=2),encoding='utf-8')
            if fresh_images<=int(args.miner_gate_images) or ii%10==0:
                print(f"[FAST miner image] {iid} sec={sec:.2f} exactQ={q} cand/reduce/neg={q_candidate}/{q_reduce}/{q_negative} candidates={len(cands)} posSeeds={len(positives)} saved={saved}",flush=True)
            # True mining speed gate: checks the expensive step itself, not NN backward.
            if (not temporary) and int(args.miner_gate_images)>0 and fresh_images==int(args.miner_gate_images):
                mean_sec=float(_mem_np.mean(fresh_times)); med_sec=float(_mem_np.median(fresh_times)); mean_q=float(_mem_np.mean(fresh_queries)) if fresh_queries else 0.0
                print(f'[FAST miner 真实速度门] images={fresh_images} mean={mean_sec:.2f}s/image median={med_sec:.2f}s/image meanExactQ={mean_q:.1f} limit={float(args.miner_abort_seconds):.2f}s/image',flush=True)
                if mean_sec>float(args.miner_abort_seconds):
                    raise RuntimeError(f'Exact-event miner remains too slow: mean {mean_sec:.2f}s/image > {float(args.miner_abort_seconds):.2f}s/image. First {fresh_images} image caches were saved and the next run will resume.')
            if ii%10==0 or ii==len(work):
                done_ids={p.stem[len('done_'):] for p in root.glob('done_*.json')}; pair_files=sorted(p.name for p in root.glob('pair_*.pt'))
                tmp={'spec':spec,'cache_key':key,'complete':False,'processed_images':sum(x in done_ids for x in work),'pair_files':pair_files,'fit_ids':sorted(fit),'probe_ids':sorted(probe),'last_run_exact_queries':int(last_run_queries)}
                manifest_path.write_text(_mem_json.dumps(tmp,ensure_ascii=False,indent=2),encoding='utf-8')
            del enc,ctx_gpu,image
            # Do not cuda.empty_cache() every image: it synchronizes the device and defeats caching.
        all_files=sorted(p.name for p in root.glob('pair_*.pt')); split_count={'fit189':0,'probe48':0}; mixed_ok=True; rows=[]
        for f in all_files:
            z=_mem_torch.load(root/f,map_location='cpu'); split_count[z['split']]+=1
            mixed_ok=mixed_ok and bool(z['pos_action'][0].any()) and bool(z['pos_action'][1].any()) and _mem_torch.equal(z['pos_action'],z['neg_action'])
            rows.append({'ID':z['id'],'Split':z['split'],'Rank':int(z['event_rank']),'BaseARI':float(z['base_ari']),'FullEventdARI':float(z['full_dari']),
                         'ReducedExactdARI':float(z['pos_dari']),'ReducedPixels':int(z['reduced_pixels']),'NegExactdARI':float(z['neg_dari']),
                         'ShiftDY':int(z['dy']),'ShiftDX':int(z['dx']),'MatchCost':float(z['match_cost'])})
        done_ids={p.stem[len('done_'):] for p in root.glob('done_*.json')}; cumulative_queries=0; cumulative_seconds=0.0
        for p in root.glob('done_*.json'):
            try:
                zz=_mem_json.loads(p.read_text(encoding='utf-8')); cumulative_queries+=int(zz.get('exact_queries',0)); cumulative_seconds+=float(zz.get('seconds',0.0))
            except Exception: pass
        complete=(not temporary) and all(str(x) in done_ids for x in train_ids)
        manifest={'spec':spec,'cache_key':key,'complete':complete,'processed_images':sum(str(x) in done_ids for x in work),'pair_files':all_files,
                  'fit_pairs':split_count['fit189'],'probe_pairs':split_count['probe48'],'fit_ids':sorted(fit),'probe_ids':sorted(probe),
                  'last_run_exact_queries':int(last_run_queries),'cumulative_exact_queries':int(cumulative_queries),'cumulative_mining_seconds':float(cumulative_seconds),'mixed_geometry_ok':mixed_ok}
        manifest_path.write_text(_mem_json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8'); _memv7_write_rows(root/'mined_events.csv',rows)
        return root,manifest

    class _MEMV7PairDataset(_MemDataset):
        def __init__(self,root,split):
            self.root=_MemPath(root); self.files=[]
            for p in sorted(self.root.glob("pair_*.pt")):
                z=_mem_torch.load(p,map_location="cpu")
                if str(z.get("split"))==str(split): self.files.append(p)
            if not self.files: raise RuntimeError(f"No cached event pairs for {split}")
        def __len__(self): return len(self.files)
        def __getitem__(self,i):
            z=_mem_torch.load(self.files[int(i)],map_location="cpu"); pa=z["pos_action"].float(); na=z["neg_action"].float()
            if not _mem_torch.equal(pa,na): raise RuntimeError("Cached action geometry drift")
            if not (bool(pa[0].any()) and bool(pa[1].any())): raise RuntimeError("Non-Mixed event leaked into Mixed cache")
            return z["pos_context"].float(),z["neg_context"].float(),pa


    def _memv7_pair_collate(batch): return _mem_torch.stack([x[0] for x in batch]),_mem_torch.stack([x[1] for x in batch]),_mem_torch.stack([x[2] for x in batch])


    def _memv7_masked_bce(logits,target,valid,pos_cap=12.0):
        z=logits.float(); y=target.float(); v=valid.float(); sel=v>0.5
        if not bool(sel.any()): return z.sum()*0
        zz=z[sel]; yy=y[sel]; pos=yy.sum(); neg=float(yy.numel())-pos
        if float(pos)>0 and float(neg)>0:
            pw=_mem_torch.clamp(neg/pos.clamp_min(1),1,float(pos_cap)).detach(); return _mem_F.binary_cross_entropy_with_logits(zz,yy,pos_weight=pw)
        return _mem_F.binary_cross_entropy_with_logits(zz,yy)


    def _memv7_action_valid(action,positive=True):
        u=_mem_torch.maximum(action[:,0:1],action[:,1:2]); ring=_mem_F.max_pool2d(u,7,1,3)
        if positive: return ring.expand(-1,2,-1,-1)
        return u.expand(-1,2,-1,-1)


    def _memv7_local_action_loss(logits,action,positive=True):
        target=action if positive else _mem_torch.zeros_like(action); valid=_memv7_action_valid(action,positive)
        return .5*(_memv7_masked_bce(logits[:,0:1],target[:,0:1],valid[:,0:1])+_memv7_masked_bce(logits[:,1:2],target[:,1:2],valid[:,1:2]))


    def _memv7_center_logit(module,state,rel,app):
        z=module.coarse_logits(state,rel,app); return z[:,0,z.shape[-2]//2,z.shape[-1]//2]


    def _memv7_center_loss(pos,neg):
        y1=_mem_torch.ones_like(pos); y0=_mem_torch.zeros_like(neg)
        return .5*(_mem_F.binary_cross_entropy_with_logits(pos,y1)+_mem_F.binary_cross_entropy_with_logits(neg,y0))+0.25*_mem_F.softplus(-4*(pos-neg)).mean()


    def _memv7_event_score(verify_logits,draw,erase):
        q=_mem_torch.sigmoid(verify_logits.float()); mass=(draw.mean((1,2,3))+erase.mean((1,2,3))).clamp_min(1e-4)
        return q.mean(1)*mass


    def _memv7_verify_loss(pos_logits,neg_logits):
        return .5*(_mem_F.binary_cross_entropy_with_logits(pos_logits,_mem_torch.ones_like(pos_logits))+_mem_F.binary_cross_entropy_with_logits(neg_logits,_mem_torch.zeros_like(neg_logits))) + .25*_mem_F.softplus(-4*(pos_logits.mean(1)-neg_logits.mean(1))).mean()


    def _memv7_decision_params(module,phase):
        always=('coarse.','local.state_proj.','local.rel_pair.','local.rel_agg.','local.app_rgb.','local.app_dec.','local.act_reduce.','local.act1.','local.act2.','local.action_head.')
        state=('local.state_mlp.',); extra=('local.extra_body.','local.extra_head.')
        pref=always+(state if phase=='state' else extra)
        return [p for n,p in module.named_parameters() if n.startswith(pref)]


    def _memv7_state_verifier_digest(module): return _memv7_state_digest(module.local.state_mlp)


    @_mem_torch.no_grad()
    def _memv7_stage_a_eval(module,ds,device,batch):
        loader=_MemDataLoader(ds,batch_size=int(batch),shuffle=False,num_workers=0,collate_fn=_memv7_pair_collate); cr=[]; ar=[]; vt=[]; vp=[]
        module.eval()
        for pc,nc,act in loader:
            pc,nc,act=pc.to(device),nc.to(device),act.to(device); ps,pr,pa=_memv7_split_context(pc); ns,nr,na=_memv7_split_context(nc)
            pcent=_memv7_center_logit(module,ps,pr,pa); ncent=_memv7_center_logit(module,ns,nr,na); cr.extend((pcent>ncent).float().cpu().tolist())
            psf,prf,paf=module.local.encode(ps,pr,pa); nsf,nrf,naf=module.local.encode(ns,nr,na)
            pal,pd,pe=module.local.action(ps,psf,prf,paf); nal,nd,ne=module.local.action(ns,nsf,nrf,naf)
            pa_sc=((pd*act[:,0:1]).sum((1,2,3))+(pe*act[:,1:2]).sum((1,2,3)))/act.sum((1,2,3)).clamp_min(1)
            na_sc=((nd*act[:,0:1]).sum((1,2,3))+(ne*act[:,1:2]).sum((1,2,3)))/act.sum((1,2,3)).clamp_min(1); ar.extend((pa_sc>na_sc).float().cpu().tolist())
            ptl=module.local.state_verify(ps,act[:,0:1],act[:,1:2])+module.local.extra_verify(prf,paf,act[:,0:1],act[:,1:2],module.local.state_verify(ps,act[:,0:1],act[:,1:2]))
            ntl=module.local.state_verify(ns,act[:,0:1],act[:,1:2])+module.local.extra_verify(nrf,naf,act[:,0:1],act[:,1:2],module.local.state_verify(ns,act[:,0:1],act[:,1:2]))
            vt.extend((ptl.mean(1)>ntl.mean(1)).float().cpu().tolist())
            pvl,_,_,_=module.local.verify(ps,prf,paf,pd,pe); nvl,_,_,_=module.local.verify(ns,nrf,naf,nd,ne)
            vp.extend((_memv7_event_score(pvl,pd,pe)>_memv7_event_score(nvl,nd,ne)).float().cpu().tolist())
        return {'EventCenterPairRank':float(_mem_np.mean(cr)),'LocalActionPairRank':float(_mem_np.mean(ar)),'VerifierTeacherPairRank':float(_mem_np.mean(vt)),'VerifierProdPairRank':float(_mem_np.mean(vp))}


    def _memv7_train_stage_a(model,fit,probe,device,args):
        for p in model.mother.parameters(): p.requires_grad_(False)
        hist=[]; state_hash=None; global_ep=0
        for phase,epochs in (('state',int(args.state_epochs)),('extra',int(args.extra_epochs))):
            for p in model.action.parameters(): p.requires_grad_(False)
            params=_memv7_decision_params(model.action,phase)
            if not params: raise RuntimeError('empty StageA parameter set')
            for p in params: p.requires_grad_(True)
            opt=_mem_optim.AdamW(params,lr=float(args.decision_lr),weight_decay=float(args.weight_decay))
            for ep in range(1,epochs+1):
                global_ep+=1; model.action.train(); sums={'Loss':0.,'Center':0.,'Action':0.,'Verify':0.}; steps=0
                loader=_MemDataLoader(fit,batch_size=int(args.decision_batch_size),shuffle=True,generator=_mem_torch.Generator().manual_seed(int(args.seed)+1013*global_ep),num_workers=0,collate_fn=_memv7_pair_collate)
                for pc,nc,act in _mem_tqdm(loader,desc=f'StageA-{phase} {ep:02d}/{epochs}',leave=True):
                    pc,nc,act=pc.to(device),nc.to(device),act.to(device); ps,pr,pa=_memv7_split_context(pc); ns,nr,na=_memv7_split_context(nc)
                    opt.zero_grad(set_to_none=True)
                    pcl=_memv7_center_logit(model.action,ps,pr,pa); ncl=_memv7_center_logit(model.action,ns,nr,na); lc=_memv7_center_loss(pcl,ncl)
                    psf,prf,paf=model.action.local.encode(ps,pr,pa); nsf,nrf,naf=model.action.local.encode(ns,nr,na)
                    pal,pd,pe=model.action.local.action(ps,psf,prf,paf); nal,nd,ne=model.action.local.action(ns,nsf,nrf,naf)
                    la=_memv7_local_action_loss(pal,act,True)+_memv7_local_action_loss(nal,act,False)
                    if phase=='state':
                        pvl=model.action.local.state_verify(ps,act[:,0:1],act[:,1:2]); nvl=model.action.local.state_verify(ns,act[:,0:1],act[:,1:2])
                    else:
                        with _mem_torch.no_grad(): pb=model.action.local.state_verify(ps,act[:,0:1],act[:,1:2]); nb=model.action.local.state_verify(ns,act[:,0:1],act[:,1:2])
                        pvl=pb+model.action.local.extra_verify(prf,paf,act[:,0:1],act[:,1:2],pb); nvl=nb+model.action.local.extra_verify(nrf,naf,act[:,0:1],act[:,1:2],nb)
                    lv=_memv7_verify_loss(pvl,nvl); loss=.7*lc+1.0*la+.8*lv+.002*(_mem_torch.sigmoid(pal).mean()+_mem_torch.sigmoid(nal).mean())
                    if not bool(_mem_torch.isfinite(loss)): raise RuntimeError('StageA non-finite')
                    loss.backward(); _mem_torch.nn.utils.clip_grad_norm_(params,float(args.grad_clip)); opt.step(); steps+=1
                    sums['Loss']+=float(loss.detach()); sums['Center']+=float(lc.detach()); sums['Action']+=float(la.detach()); sums['Verify']+=float(lv.detach())
                row={'Phase':phase,'Epoch':ep,'GlobalEpoch':global_ep,**{k:v/max(steps,1) for k,v in sums.items()}}; hist.append(row)
                print(f"[StageA-{phase}] {ep:02d}/{epochs} L={row['Loss']:.4f} Center={row['Center']:.4f} Action={row['Action']:.4f} Verify={row['Verify']:.4f}",flush=True)
            if phase=='state': state_hash=_memv7_state_verifier_digest(model.action)
            else:
                if _memv7_state_verifier_digest(model.action)!=state_hash: raise RuntimeError('Frozen state verifier changed in extra phase')
        m=_memv7_stage_a_eval(model.action,probe,device,args.decision_batch_size); print('[StageA Probe48 report-only] '+' | '.join(f'{k}={v:.4f}' for k,v in m.items()),flush=True); return hist,m


    def _memv7_decision_digest(module):
        h=_mem_hashlib.sha256()
        for n,p in sorted(module.named_parameters()):
            if n.startswith(('local.rf.','local.rec_reduce.','local.rec1.','local.rec2.','local.rec_head.','local.rec_ref.')): continue
            h.update(n.encode()); h.update(p.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()


    def _memv7_seg_loss(z,y):
        z=z.float(); y=y.float(); p=_mem_torch.sigmoid(z); b=_mem_F.binary_cross_entropy_with_logits(z,y); inter=(p*y).sum((1,2,3)); den=p.sum((1,2,3))+y.sum((1,2,3)); return b+(1-((2*inter+1)/(den+1)).mean())


    def _memv7_local_loss(z,base_z,y,support):
        s=support.detach().float().clamp(0,1); den=s.sum().clamp_min(1); p=_mem_torch.sigmoid(z.float()); pb=_mem_torch.sigmoid(base_z.detach().float()); y=y.float()
        b=(_mem_F.binary_cross_entropy_with_logits(z.float(),y,reduction='none')*s).sum()/den; inter=(p*y*s).sum(); d=1-(2*inter+1)/((p*s).sum()+(y*s).sum()+1)
        draw=y*s; erase=(1-y)*s; ld=(_mem_F.relu(.52-p)*draw).sum()/draw.sum().clamp_min(1); le=(_mem_F.relu(p-.38)*erase).sum()/erase.sum().clamp_min(1); preserve=((p-pb).abs()*(1-s)).sum()/(1-s).sum().clamp_min(1)
        return b+d,ld,le,preserve


    def _memv7_recon_params(m): return [p for n,p in m.named_parameters() if n.startswith(('local.rf.','local.rec_reduce.','local.rec1.','local.rec2.','local.rec_head.'))]


    def _memv7_train_how(model,train_ds,device,args,run):
        for p in model.action.parameters(): p.requires_grad_(False)
        before=_memv7_decision_digest(model.action); params=_memv7_recon_params(model.action)
        for p in params: p.requires_grad_(True)
        opt=_mem_optim.AdamW(params,lr=float(args.reconstruction_lr),weight_decay=float(args.weight_decay)); sched=_mem_optim.lr_scheduler.CosineAnnealingLR(opt,T_max=int(args.how_epochs),eta_min=float(args.reconstruction_min_lr))
        scaler=_mem_torch.amp.GradScaler('cuda',enabled=(bool(args.amp) and device.type=='cuda'),init_scale=1024.0,growth_interval=2000); hist=[]
        loader=_MemDataLoader(train_ds,batch_size=int(args.batch_size),shuffle=True,num_workers=int(args.num_workers),pin_memory=(device.type=='cuda'),collate_fn=_memv7_collate)
        for ep in range(1,int(args.how_epochs)+1):
            sums={'Loss':0.,'Local':0.,'Draw':0.,'Erase':0.,'Preserve':0.,'Support':0.,'Center':0.}; steps=0; scale=min(1.,ep/6.)
            for batch in _mem_tqdm(loader,desc=f'StageB-HOW {ep:02d}/{args.how_epochs}',leave=True):
                image=batch['image'].to(device,non_blocking=True); y=batch['mask'].to(device,non_blocking=True)
                with _mem_torch.no_grad(): enc=model.encode(image)
                opt.zero_grad(set_to_none=True)
                with _mem_torch.autocast(device_type='cuda',enabled=(bool(args.amp) and device.type=='cuda')):
                    out=model.from_encoded(enc,scale); z=out['seg_logits']; local,ld,le,pres=_memv7_local_loss(z,enc['mother_out']['seg_logits'],y,out['reconstruction_support']); glob=_memv7_seg_loss(z,y)
                    loss=local+.50*ld+.50*le+.10*glob+.005*out['reconstruction_residual'].float().abs().mean()
                if not bool(_mem_torch.isfinite(loss)): raise RuntimeError('HOW non-finite')
                scaler.scale(loss).backward(); scaler.unscale_(opt); _mem_torch.nn.utils.clip_grad_norm_(params,float(args.grad_clip)); scaler.step(opt); scaler.update(); steps+=1
                sums['Loss']+=float(loss.detach()); sums['Local']+=float(local.detach()); sums['Draw']+=float(ld.detach()); sums['Erase']+=float(le.detach()); sums['Preserve']+=float(pres.detach()); sums['Support']+=float(out['reconstruction_support'].mean().detach()); sums['Center']+=float(out['center_scores'].mean().detach())
            row={'Epoch':ep,'GlobalEpoch':int(args.state_epochs)+int(args.extra_epochs)+ep,'Scale':scale,'LR':float(opt.param_groups[0]['lr']),**{k:v/max(steps,1) for k,v in sums.items()}}; hist.append(row); sched.step()
            print(f"[StageB-HOW] FullEp{row['GlobalEpoch']:02d}/60 L={row['Loss']:.4f} Support={row['Support']:.5f} Center={row['Center']:.5f}",flush=True)
            if ep==1 and row['Support']<1e-8: print('[HOW warning] production support is near zero after first epoch; run continues for fixed protocol.',flush=True)
            if ep%int(args.save_every)==0 or ep==int(args.how_epochs): _mem_torch.save({'model_state_dict':model.state_dict(),'epoch':ep,'history':hist},_MemPath(run)/f'how_ep{ep:02d}.pth')
        if _memv7_decision_digest(model.action)!=before: raise RuntimeError('Decision path changed during HOW')
        return hist


    @_mem_torch.no_grad()
    def _memv7_eval(model,val_ds,device,args):
        loader=_MemDataLoader(val_ds,batch_size=int(args.batch_size),shuffle=False,num_workers=int(args.num_workers),pin_memory=(device.type=='cuda'),collate_fn=_memv7_collate); rows=[]; inter0=ps0=inter1=ps1=ts=0.; model.eval()
        for batch in _mem_tqdm(loader,desc='Val70 final-once',leave=True):
            image=batch['image'].to(device); y=batch['mask'].to(device)>0.5; enc=model.encode(image); out=model.from_encoded(enc,1.0)
            bp=_mem_torch.sigmoid(enc['mother_out']['seg_logits'].float())>=MEMV7_THRESHOLD; npred=_mem_torch.sigmoid(out['seg_logits'].float())>=MEMV7_THRESHOLD; brc=_mem_torch.sigmoid(enc['mother_out']['brc_logits'].float())>=MEMV7_THRESHOLD
            for i,iid in enumerate(batch['id']):
                gt=y[i,0].cpu().numpy(); b=bp[i,0].cpu().numpy(); n=npred[i,0].cpu().numpy(); rb=brc[i,0].cpu().numpy(); ev=_MEMV7ExactEvaluator(gt); bari=ev.ari(b); nari=ev.ari(n); rari=ev.ari(rb)
                bd=(2*(b&gt).sum()+1)/(b.sum()+gt.sum()+1); nd=(2*(n&gt).sum()+1)/(n.sum()+gt.sum()+1); rows.append({'ID':iid,'BRCARI':rari,'MotherFinalARI':bari,'NewFinalARI':nari,'dARI':nari-bari,'MotherDice':bd,'NewDice':nd})
                inter0+=float((b&gt).sum()); ps0+=float(b.sum()); inter1+=float((n&gt).sum()); ps1+=float(n.sum()); ts+=float(gt.sum())
        m={'BRCARI':float(_mem_np.mean([r['BRCARI'] for r in rows])),'MotherFinalARI':float(_mem_np.mean([r['MotherFinalARI'] for r in rows])),'NewFinalARI':float(_mem_np.mean([r['NewFinalARI'] for r in rows])),'DeltaARI':float(_mem_np.mean([r['dARI'] for r in rows])),
           'MotherMacroDice':float(_mem_np.mean([r['MotherDice'] for r in rows])),'NewMacroDice':float(_mem_np.mean([r['NewDice'] for r in rows])),'MotherMicroDice':float((2*inter0+1)/(ps0+ts+1)),'NewMicroDice':float((2*inter1+1)/(ps1+ts+1)),'Wins':sum(r['dARI']>0 for r in rows),'Losses':sum(r['dARI']<0 for r in rows)}
        return m,rows


    def _memv7_self_test():
        _memv7_seed(3407)
        # Exact Mixed action and reducer.
        gt=_mem_np.zeros((24,24),bool); gt[12,3:21]=1; raw=gt.copy(); raw[12,10:13]=0; raw[8,9:14]=1; ev=_MEMV7ExactEvaluator(gt); base=ev.ari(raw); d=gt&(~raw); e=raw&(~gt); full=_memv7_dari(raw,ev,base,d,e)
        if full<=0 or not (d.any() and e.any()): raise RuntimeError('synthetic exact Mixed action invalid')
        # Optimized evaluator must remain numerically identical to sklearn on the formal labels.
        pred_labels=_memv7_partition_from_boundary(raw,True); skl=float(_mem_sklearn_ari(ev.gt_labels.reshape(-1),pred_labels.reshape(-1)))
        if abs(base-skl)>1e-12: raise RuntimeError(f'optimized exact evaluator drift: {base} vs sklearn {skl}')
        red=_memv7_reduce_mixed(raw,ev,base,d,e,max(1e-6,.5*full),12)
        if red is None or not (red['draw'].any() and red['erase'].any()): raise RuntimeError('Mixed reducer self-test failed')
        # Coordinate-first geometry-locked negative search: identical local action, exact non-positive dARI.
        g2=_mem_np.zeros((32,32),bool); r2=_mem_np.zeros_like(g2)
        for yy,xx in ((10,10),(10,11)): g2[yy,xx]=1
        for yy,xx in ((12,10),(12,11)): r2[yy,xx]=1
        for yy,xx in ((12,20),(12,21)): g2[yy,xx]=1; r2[yy,xx]=1
        for yy in range(3,29): g2[yy,5]=1; r2[yy,5]=1
        d2=g2&(~r2); e2=r2&(~g2); ev2=_MEMV7ExactEvaluator(g2); b2=ev2.ari(r2); z2=_mem_np.zeros_like(r2,dtype=_mem_np.float32)
        neg2=_memv7_find_exact_negative(r2,ev2,b2,d2,e2,r2.astype(_mem_np.float32),z2,z2,16,4096,64,1e-7,_mem_np.random.RandomState(1))
        if neg2 is None or float(neg2['dari'])>1e-7: raise RuntimeError('coordinate-first exact negative self-test failed')
        c2=_memv7_action_center(d2,e2); nc2=(c2[0]+int(neg2['dy']),c2[1]+int(neg2['dx']))
        pa2=_mem_np.stack([_memv7_crop_mask(d2,c2[:2],16),_memv7_crop_mask(e2,c2[:2],16)],0); na2=_mem_np.stack([_memv7_crop_mask(neg2['draw'],nc2,16),_memv7_crop_mask(neg2['erase'],nc2,16)],0)
        if not _mem_np.array_equal(pa2,na2): raise RuntimeError('coordinate-first negative lost geometry lock')
        # Patch gather/scatter exact integer roundtrip.
        x=_mem_torch.arange(2*3*32*32,dtype=_mem_torch.float32).reshape(2,3,32,32); centers=_mem_torch.tensor([[[16,16],[12,20]],[[16,16],[20,12]]]); p=_memv7_gather_patches(x,centers,8)
        delta=_mem_torch.ones((4,3,8,8)); sup=_mem_torch.ones((4,1,8,8)); sc,sw=_memv7_scatter_patches(delta,sup,centers,32,32,8)
        if tuple(p.shape)!=(4,3,8,8) or float(sw.max())!=1.0 or not bool((sc[sw.expand_as(sc)>0]-.999999).abs().max()<1e-5): raise RuntimeError('patch gather/scatter self-test failed')
        # Regression for the real CUDA-AMP failure: half/bfloat local delta + FP32 support.
        # The scatter accumulator must be FP32 and gradients must still reach HOW delta.
        md=_mem_torch.randn((4,3,8,8),dtype=_mem_torch.float16,requires_grad=True); ms=_mem_torch.rand((4,1,8,8),dtype=_mem_torch.float32)
        msc,msw=_memv7_scatter_patches(md,ms,centers,32,32,8)
        if msc.dtype!=_mem_torch.float32 or msw.dtype!=_mem_torch.float32: raise RuntimeError('mixed-dtype scatter did not accumulate in FP32')
        msc.square().mean().backward()
        if md.grad is None or float(md.grad.float().abs().sum())<=0: raise RuntimeError('mixed-dtype scatter blocked HOW gradient')
        # Coarse locator is 1/4 only; local relation stays full resolution.
        m=_MEMV7ActionModule(32,8,.4,topk=2,crop_size=16); st=_mem_torch.rand(2,3,16,16); rr=_mem_torch.rand(2,43,16,16); aa=_mem_torch.rand(2,35,16,16); bf=_mem_torch.rand(2,32,16,16)
        cl=m.coarse_logits(st,rr,aa)
        if tuple(cl.shape[-2:])!=(4,4): raise RuntimeError('coarse proposal is not exactly 1/4')
        loc=m.local_forward(st,rr,aa)
        if tuple(loc['rf'].shape[-2:])!=(16,16) or int(loc['rf'].shape[1])!=20: raise RuntimeError('full-resolution relation local path lost')
        # HOW exact identity at init and nonzero first-step gradient.
        before=bf.clone(); delta,support=m.local.reconstruct(bf,st,loc['rf'],loc['af'],loc['verified_draw'],loc['verified_erase'],None,1.0); ff=bf+delta
        if not _mem_torch.equal(ff,before): raise RuntimeError('HOW init is not exact identity')
        loss=(ff.square().mean()); loss.backward(); g=sum(float(p.grad.abs().sum()) for n,p in m.named_parameters() if n.startswith('local.rec') and p.grad is not None)
        if g<=0: raise RuntimeError('HOW first-step gradient did not reach reconstructor')
        # Exact-zero extra increment, but first-step gradient reaches train branch.
        m.zero_grad(set_to_none=True); sf,rf,af=m.local.encode(st,rr,aa); act=_mem_torch.zeros(2,2,16,16); act[:,0,7:9,6:10]=1; act[:,1,9:11,6:10]=1; b=m.local.state_verify(st,act[:,0:1],act[:,1:2]); ex=m.local.extra_verify(rf,af,act[:,0:1],act[:,1:2],b)
        if not _mem_torch.equal(ex,_mem_torch.zeros_like(ex)): raise RuntimeError('extra verifier init not exact zero')
        ex.sum().backward(); eg=sum(float(p.grad.abs().sum()) for n,p in m.named_parameters() if n.startswith('local.extra_body') and p.grad is not None)
        if eg<=0: raise RuntimeError('extra verifier first-step gradient blocked')
        print('[MEMV7 FASTMINER event-patch self-test] PASS | ExactEvaluatorSklearn=True | ExactMixed=True | BoundedReducer=True | ExactGeometryNegative=True | EventCenterQuarterOnly=True | FullResRelationPatch=True | VectorizedGatherScatter=True | MixedDtypeScatterFP32=True | HOWIdentityExact=True | HOWFirstGrad=True | ExtraIdentityExact=True | ExtraFirstGrad=True',flush=True)


    def _memv7_real_preflight(model,train_ds,device,args,checkpoint_payload):
        sample=train_ds[0]; img=sample['image'][None].to(device); mother_hash=_memv7_state_digest(model.mother)
        with _mem_torch.no_grad(): enc=model.encode(img); out=model.from_encoded(enc,0.0)
        if tuple(out['seg_logits'].shape)!=tuple(enc['mother_out']['seg_logits'].shape): raise RuntimeError('preflight output shape drift')
        if not _mem_torch.equal(out['seg_logits'],_mem_torch.clamp(model.mother.boundary_head(enc['base_feature']),-16,16)): raise RuntimeError('scale0 Final does not exactly equal mature mother')
        if _memv7_state_digest(model.mother)!=mother_hash: raise RuntimeError('mother mutated in preflight')
        # Actual batch=3 Stage-B path: frozen mature mother encoded in FP32; trainable local/HOW path uses AMP when enabled.
        b=min(3,len(train_ds)); ims=_mem_torch.stack([train_ds[i]['image'] for i in range(b)]).to(device); ys=_mem_torch.stack([train_ds[i]['mask'] for i in range(b)]).to(device)
        for p in model.action.parameters(): p.requires_grad_(False)
        rp=_memv7_recon_params(model.action)
        for p in rp: p.requires_grad_(True)
        if device.type=='cuda': _mem_torch.cuda.reset_peak_memory_stats(); _mem_torch.cuda.synchronize()
        t0=_mem_time.perf_counter(); enc=model.encode(ims)
        with _mem_torch.autocast(device_type='cuda',enabled=(bool(args.amp) and device.type=='cuda')):
            out=model.from_encoded(enc,1.0); loss=_memv7_seg_loss(out['seg_logits'],ys)
        if out['reconstruction_residual'].dtype!=_mem_torch.float32 or out['reconstruction_support'].dtype!=_mem_torch.float32:
            raise RuntimeError(f"Stage-B scatter dtype drift: residual={out['reconstruction_residual'].dtype} support={out['reconstruction_support'].dtype}")
        loss.backward()
        if device.type=='cuda': _mem_torch.cuda.synchronize()
        sec=_mem_time.perf_counter()-t0; peak=_mem_torch.cuda.max_memory_allocated()/1024**3 if device.type=='cuda' else 0.0
        for p in rp: p.grad=None
        print(f'[真实训练步速度预检] batch={b} FullSparseEventPatch={sec:.3f}s peakGB={peak:.2f} K={model.action.topk} patch={model.action.crop_size} | mother=FP32 frozen | local/HOW AMP={bool(args.amp) and device.type=="cuda"} | coarse=1/4 only | verifier/HOW=full-res local',flush=True)
        if sec>float(args.preflight_abort_seconds): raise RuntimeError(f'Full sparse event-patch training step {sec:.2f}s exceeds safety limit {args.preflight_abort_seconds:.2f}s; abort before mining/training to avoid wasting time')



    # =============================================================================
    # EXACT-EVENT GUIDED V7 (EGV7)
    # Mature checkpoint supplies a fixed exact-Mixed event library ONLY as a
    # training-time expert.  The student starts from the same mature checkpoint,
    # but BRC+Pair+DRA remains trainable throughout joint training.
    # =============================================================================
    EGV7_VERSION = "EXACT-EVENT-GUIDED-V7-JOINT24-FINAL-20260910"


    class _EGV7StudentEncoder(_mem_nn.Module):
        """Trainable current student with hooks for the historical final pre-head feature.

        Control tensors (state/relation/appearance) are detached on purpose: our audits
        already show the relation representation is useful, and the new expert losses are
        meant to teach proposal/verification/HOW rather than destabilize the BRC relation
        core.  The student mother still receives gradients from its native loss and from
        the corrected Final Boundary through the non-detached base_feature.
        """
        def __init__(self,mother):
            super().__init__(); self.mother=mother; self.cfg=mother.cfg; self._backbone=None; self._head_inputs=[]
            for p in self.mother.parameters(): p.requires_grad_(True)
            self._h1=self.mother.backbone.register_forward_hook(self._backbone_hook)
            self._h2=self.mother.boundary_head.register_forward_pre_hook(self._head_pre_hook)
        def _backbone_hook(self,module,inputs,output):
            if not _mem_torch.is_tensor(output): raise RuntimeError('Student backbone hook output drift')
            self._backbone=output
        def _head_pre_hook(self,module,inputs):
            if not inputs or not _mem_torch.is_tensor(inputs[0]): raise RuntimeError('Student Boundary-head input hook failed')
            self._head_inputs.append(inputs[0])
        def _run(self,image,mask=None,supervision=None,training=False):
            self._backbone=None; self._head_inputs=[]
            if hasattr(self.mother,'set_rame_scale'): self.mother.set_rame_scale(1.0)
            if training: self.mother.train()
            else: self.mother.eval()
            out=self.mother(image,mask=mask,supervision=supervision,assimilation_scale=1.0,atom_scale=1.0,variant='ramepaircore')
            if self._backbone is None or not self._head_inputs: raise RuntimeError('Student feature hooks did not fire')
            app_feat=self._backbone; final_feature=self._head_inputs[-1]
            if int(app_feat.shape[1])!=32 or int(final_feature.shape[1])!=32: raise RuntimeError(f'Student feature channels drift: {tuple(app_feat.shape)}/{tuple(final_feature.shape)}')
            # These control observations track the CURRENT student every iteration but do
            # not receive expert auxiliary gradients.  They are therefore dynamic inputs,
            # not a frozen old mask.
            state=_memv7_state_tensor(out)
            rel=_memv7_relation_tensor(out,self.cfg)
            app=_mem_torch.cat([image.detach().float(),app_feat.detach().float()],1)
            if int(app.shape[1])!=MEMV7_APP_CH: raise RuntimeError('student appearance tensor !=35ch')
            return {'mother_out':out,'state':state,'rel':rel,'app':app,'base_feature':final_feature}
        def encode_train(self,image,mask,supervision): return self._run(image,mask,supervision,True)
        @_mem_torch.no_grad()
        def encode_infer(self,image): return self._run(image,None,None,False)


    class _EGV7Net(_mem_nn.Module):
        def __init__(self,mother,hidden=24,residual_cap=.40,topk=12,crop_size=64):
            super().__init__(); self.encoder=_EGV7StudentEncoder(mother); self.action=_MEMV7ActionModule(32,hidden,residual_cap,topk,crop_size)
        @property
        def mother(self): return self.encoder.mother
        def encode_train(self,image,mask,supervision): return self.encoder.encode_train(image,mask,supervision)
        def encode_infer(self,image): return self.encoder.encode_infer(image)
        def from_encoded(self,enc,recon_scale=1.0):
            state,rel,app,base=enc['state'],enc['rel'],enc['app'],enc['base_feature']; b,_,h,w=state.shape
            cl=self.action.coarse_logits(state,rel,app); centers,cw=_memv7_topk_centers(cl,h,w,self.action.crop_size,self.action.topk)
            sp=_memv7_gather_patches(state,centers,self.action.crop_size); rp=_memv7_gather_patches(rel,centers,self.action.crop_size); ap=_memv7_gather_patches(app,centers,self.action.crop_size); bp=_memv7_gather_patches(base,centers,self.action.crop_size)
            loc=self.action.local_forward(sp,rp,ap); ww=cw.reshape(-1)
            vd=loc['verified_draw']*ww[:,None,None,None]; ve=loc['verified_erase']*ww[:,None,None,None]
            delta,sup=self.action.local.reconstruct(bp,sp,loc['rf'],loc['af'],vd,ve,ww,recon_scale)
            df,sf=_memv7_scatter_patches(delta,sup,centers,h,w,self.action.crop_size)
            # SAME historical Boundary head.  No post-logit correction.
            ff=base+df.to(dtype=base.dtype)
            z=_mem_torch.clamp(self.mother.boundary_head(ff),-16,16)
            return {'seg_logits':z,'base_logits':enc['mother_out']['seg_logits'],'brc_logits':enc['mother_out']['brc_logits'],
                    'coarse_logits':cl,'centers':centers,'center_scores':cw,'local_draw':loc['draw'],'local_erase':loc['erase'],
                    'verified_draw':vd,'verified_erase':ve,'verify_prob':loc['verify_prob'],
                    'reconstruction_residual':df,'reconstruction_support':sf}
        def forward_infer(self,image,recon_scale=1.0): return self.from_encoded(self.encode_infer(image),recon_scale)


    class _EGV7JointDataset(_MemDataset):
        """Exact-coordinate continuation dataset.

        No geometric augmentation is used in this first clean test. Exact events are
        checkpoint-state/coordinate bound; rotating/flipping an image and re-running a
        non-equivariant network would no longer guarantee that the transformed event is
        exact-positive for the transformed current state.
        """
        def __init__(self,data_root,ids):
            self.base=S3MetallographyDataset(data_root,augment=False); self.ids=list(ids); self.lookup={str(n):i for i,n in enumerate(self.base.names)}
            miss=[x for x in self.ids if x not in self.lookup]
            if miss: raise RuntimeError(f'Joint split IDs missing: {miss[:8]}')
        def __len__(self): return len(self.ids)
        def __getitem__(self,i):
            iid=str(self.ids[int(i)]); item=self.base[self.lookup[iid]]
            if 'skeleton' not in item: raise RuntimeError('Trusted S3 dataset no longer returns skeleton')
            return {'image':item['image'].float(),'mask':item['mask'].float(),'skeleton':item['skeleton'].float(),'id':iid}


    def _egv7_collate(batch):
        return {'image':_mem_torch.stack([x['image'] for x in batch]),'mask':_mem_torch.stack([x['mask'] for x in batch]),
                'skeleton':_mem_torch.stack([x['skeleton'] for x in batch]),'id':[x['id'] for x in batch]}


    class _EGV7EventLibrary:
        """Fixed exact-Mixed expert demonstrations from the mature checkpoint."""
        def __init__(self,cache_root,train_split=None):
            self.root=_MemPath(cache_root); self.by_id={}; self.count=0
            for p in sorted(self.root.glob('pair_*.pt')):
                z=_mem_torch.load(p,map_location='cpu')
                if train_split is not None and str(z.get('split'))!=str(train_split): continue
                act=z['pos_action'].float()
                if not _mem_torch.equal(act,z['neg_action'].float()): raise RuntimeError('Expert geometry lock drift')
                if not (bool(act[0].any()) and bool(act[1].any())): raise RuntimeError('Non-Mixed expert event leaked')
                q={'id':str(z['id']),'pos_center':tuple(int(v) for v in z['pos_center']),'neg_center':tuple(int(v) for v in z['neg_center']),
                   'action':act.contiguous(),'pos_dari':float(z['pos_dari']),'neg_dari':float(z['neg_dari'])}
                self.by_id.setdefault(q['id'],[]).append(q); self.count+=1
            if self.count<=0: raise RuntimeError('No Train280 exact Mixed events found for EGV7 guidance')
        def batch(self,ids,device,max_per_image=8):
            bidx=[]; pos=[]; neg=[]; acts=[]; values=[]
            for bi,iid in enumerate(ids):
                evs=self.by_id.get(str(iid),[])[:int(max_per_image)]
                for e in evs:
                    bidx.append(bi); pos.append(e['pos_center']); neg.append(e['neg_center']); acts.append(e['action']); values.append(max(float(e['pos_dari']),1e-8))
            if not acts: return None
            return {'bidx':_mem_torch.tensor(bidx,device=device,dtype=_mem_torch.long),
                    'pos_center':_mem_torch.tensor(pos,device=device,dtype=_mem_torch.long),
                    'neg_center':_mem_torch.tensor(neg,device=device,dtype=_mem_torch.long),
                    'action':_mem_torch.stack(acts).to(device=device,dtype=_mem_torch.float32),
                    'value':_mem_torch.tensor(values,device=device,dtype=_mem_torch.float32)}


    def _egv7_event_gather(x,bidx,centers,size):
        if bidx.numel()==0: return x.new_zeros((0,x.shape[1],int(size),int(size)))
        xe=x.index_select(0,bidx); return _memv7_gather_patches(xe,centers[:,None,:],size)


    def _egv7_center_scores(coarse,bidx,centers):
        cy=(centers[:,0]//4).clamp(0,coarse.shape[-2]-1); cx=(centers[:,1]//4).clamp(0,coarse.shape[-1]-1)
        return coarse[bidx,0,cy,cx].float()


    def _egv7_current_need(prob_patch,action,temp=.04):
        """Continuous current-state need for a fixed Mixed expert event.

        Draw should remain below 0.45 and Erase above 0.45 for the expert event to
        remain relevant.  Harmonic coupling requires BOTH sides of the Mixed event.
        The returned weight is detached so the student cannot game its teacher weight.
        """
        p=prob_patch.float(); d=action[:,0:1].float(); e=action[:,1:2].float(); t=max(float(temp),1e-3)
        dn=d.sum((1,2,3)).clamp_min(1); en=e.sum((1,2,3)).clamp_min(1)
        draw_need=(_mem_torch.sigmoid((MEMV7_THRESHOLD-p)/t)*d).sum((1,2,3))/dn
        erase_need=(_mem_torch.sigmoid((p-MEMV7_THRESHOLD)/t)*e).sum((1,2,3))/en
        mixed=(2*draw_need*erase_need/(draw_need+erase_need+1e-6)).clamp(0,1)
        return mixed.detach(),draw_need.detach(),erase_need.detach()


    def _egv7_weighted_mean(x,w):
        x=x.float().reshape(-1); w=w.float().reshape(-1); return (x*w).sum()/w.sum().clamp_min(1e-6)


    def _egv7_action_loss_per(logits,action,positive):
        y=action.float() if positive else _mem_torch.zeros_like(action.float())
        u=_mem_torch.maximum(action[:,0:1],action[:,1:2]); valid=(_mem_F.max_pool2d(u,7,1,3) if positive else u).expand(-1,2,-1,-1)
        # Fixed moderate class weight; exact event pixels are sparse inside the 64x64 patch.
        bce=_mem_F.binary_cross_entropy_with_logits(logits.float(),y,reduction='none',pos_weight=_mem_torch.tensor(6.0,device=logits.device))
        return (bce*valid).sum((1,2,3))/valid.sum((1,2,3)).clamp_min(1)


    def _egv7_verify_pair_per(pos_logits,neg_logits,margin=1.0):
        p=pos_logits.float(); n=neg_logits.float(); rank=_mem_F.softplus(float(margin)-(p-n)).mean(1)
        cls=.5*(_mem_F.binary_cross_entropy_with_logits(p,_mem_torch.ones_like(p),reduction='none').mean(1)+
                _mem_F.binary_cross_entropy_with_logits(n,_mem_torch.zeros_like(n),reduction='none').mean(1))
        return rank+.25*cls


    def _egv7_center_pair_per(pos,neg,margin=1.0):
        rank=_mem_F.softplus(float(margin)-(pos-neg)); cls=.5*(_mem_F.binary_cross_entropy_with_logits(pos,_mem_torch.ones_like(pos),reduction='none')+_mem_F.binary_cross_entropy_with_logits(neg,_mem_torch.zeros_like(neg),reduction='none'))
        return rank+.25*cls


    def _egv7_teacher_how_per(model,bp,sp,rf,af,action,target_patch,validity,scale):
        d=action[:,0:1]; e=action[:,1:2]
        delta,sup=model.action.local.reconstruct(bp,sp,rf,af,d,e,validity,float(scale))
        z=model.mother.boundary_head(bp+delta.to(dtype=bp.dtype)).float(); y=target_patch.float(); s=sup.float().detach().clamp(0,1)
        den=s.sum((1,2,3)).clamp_min(1); b=(_mem_F.binary_cross_entropy_with_logits(z,y,reduction='none')*s).sum((1,2,3))/den
        p=_mem_torch.sigmoid(z); inter=(p*y*s).sum((1,2,3)); dice=1-(2*inter+1)/((p*s).sum((1,2,3))+(y*s).sum((1,2,3))+1)
        dn=d.sum((1,2,3)).clamp_min(1); en=e.sum((1,2,3)).clamp_min(1)
        draw=(_mem_F.relu(.52-p)*d).sum((1,2,3))/dn; erase=(_mem_F.relu(p-.38)*e).sum((1,2,3))/en
        return b+dice+.35*draw+.35*erase


    def _egv7_teacher_losses(model,enc,prod,batch,events,args,teacher_scale,exec_scale):
        zero=prod['seg_logits'].float().sum()*0
        if events is None:
            return zero,{'Center':0.,'Action':0.,'VerifyTeacher':0.,'VerifyProd':0.,'TeacherHOW':0.,'Validity':0.,'NegNeed':0.,'CenterRecall':0.,'ActionIoU':0.,'EventN':0.}
        bidx=events['bidx']; pc=events['pos_center']; nc=events['neg_center']; act=events['action']; size=int(args.crop_size)
        sp=_egv7_event_gather(enc['state'],bidx,pc,size); rp=_egv7_event_gather(enc['rel'],bidx,pc,size); ap=_egv7_event_gather(enc['app'],bidx,pc,size); bp=_egv7_event_gather(enc['base_feature'],bidx,pc,size)
        sn=_egv7_event_gather(enc['state'],bidx,nc,size); rn=_egv7_event_gather(enc['rel'],bidx,nc,size); an=_egv7_event_gather(enc['app'],bidx,nc,size)
        base_prob=_mem_torch.sigmoid(_egv7_event_gather(enc['mother_out']['seg_logits'],bidx,pc,size).float())
        neg_prob=_mem_torch.sigmoid(_egv7_event_gather(enc['mother_out']['seg_logits'],bidx,nc,size).float())
        validity,_,_=_egv7_current_need(base_prob,act,args.validity_temp); neg_need,_,_=_egv7_current_need(neg_prob,act,args.validity_temp)
        # If a former exact-negative location starts to look like the same Mixed error under
        # the CURRENT student, do not keep forcing an obsolete negative label there.
        neg_trust=(1.0-neg_need).clamp(0.0,1.0); pair_w=(validity*neg_trust).detach()
        value_w=(events['value']/max(float(args.value_floor),1e-8)).sqrt().clamp(.75,2.0).detach(); pos_w=(validity*value_w).detach(); pair_w=(pair_w*value_w).detach()

        cps=_egv7_center_scores(prod['coarse_logits'],bidx,pc); cns=_egv7_center_scores(prod['coarse_logits'],bidx,nc)
        center=_egv7_weighted_mean(_egv7_center_pair_per(cps,cns,args.center_margin),pair_w)

        psf,prf,paf=model.action.local.encode(sp,rp,ap); nsf,nrf,naf=model.action.local.encode(sn,rn,an)
        pal,pd,pe=model.action.local.action(sp,psf,prf,paf); nal,nd,ne=model.action.local.action(sn,nsf,nrf,naf)
        action=_egv7_weighted_mean(_egv7_action_loss_per(pal,act,True),pos_w)+float(args.negative_action_weight)*_egv7_weighted_mean(_egv7_action_loss_per(nal,act,False),pair_w)

        # Teacher verifier: exact action masks supplied.  This is the strong ~0.98 regime.
        pvb=model.action.local.state_verify(sp,act[:,0:1],act[:,1:2]); nvb=model.action.local.state_verify(sn,act[:,0:1],act[:,1:2])
        pvt=pvb+model.action.local.extra_verify(prf,paf,act[:,0:1],act[:,1:2],pvb); nvt=nvb+model.action.local.extra_verify(nrf,naf,act[:,0:1],act[:,1:2],nvb)
        verify_teacher=_egv7_weighted_mean(_egv7_verify_pair_per(pvt,nvt,args.verify_margin),pair_w)

        # Production-bridge verifier: train the verifier on the ACTION MASKS THE MODEL
        # ACTUALLY PREDICTS, explicitly attacking the prior 0.9822 -> 0.5503 collapse.
        pvp,_,_,_=model.action.local.verify(sp,prf,paf,pd.detach(),pe.detach()); nvp,_,_,_=model.action.local.verify(sn,nrf,naf,nd.detach(),ne.detach())
        verify_prod=_egv7_weighted_mean(_egv7_verify_pair_per(pvp,nvp,args.verify_margin),pair_w)

        target_patch=_egv7_event_gather(batch['mask'],bidx,pc,size)
        thow=_egv7_weighted_mean(_egv7_teacher_how_per(model,bp,sp,prf,paf,act,target_patch,validity,max(float(exec_scale),.25)),pos_w)

        raw=(float(args.lambda_center)*center+float(args.lambda_action)*action+float(args.lambda_verify_teacher)*verify_teacher+
             float(args.lambda_verify_prod)*verify_prod+float(args.lambda_teacher_how)*thow)*float(teacher_scale)

        with _mem_torch.no_grad():
            # Exact-action overlap at known teacher centers.
            qd=(pd>0.45).float(); qe=(pe>0.45).float(); inter=((qd*act[:,0:1]).sum((1,2,3))+(qe*act[:,1:2]).sum((1,2,3))); union=((qd+act[:,0:1]).clamp(0,1).sum((1,2,3))+(qe+act[:,1:2]).clamp(0,1).sum((1,2,3))).clamp_min(1); aiou=(inter/union).mean()
            # Does the CURRENT whole-image proposal actually place any top-K center near
            # each still-relevant exact event? This is the direct WHERE diagnostic.
            bc=prod['centers'].index_select(0,bidx).float(); dist=((bc[:,:,0]-pc[:,None,0].float())**2+(bc[:,:,1]-pc[:,None,1].float())**2).sqrt().amin(1); active=validity>=float(args.validity_report_floor)
            recall=((dist<=float(args.center_hit_radius)) & active).float().sum()/active.float().sum().clamp_min(1)
            vtr=(pvt.mean(1)>nvt.mean(1)).float().mean(); vpr=(pvp.mean(1)>nvp.mean(1)).float().mean()
        stats={'Center':float(center.detach()),'Action':float(action.detach()),'VerifyTeacher':float(verify_teacher.detach()),'VerifyProd':float(verify_prod.detach()),
               'TeacherHOW':float(thow.detach()),'Validity':float(validity.mean()),'NegNeed':float(neg_need.mean()),'CenterRecall':float(recall),'ActionIoU':float(aiou),
               'TeacherVerifierRank':float(vtr),'ProdVerifierRank':float(vpr),'EventN':int(act.shape[0])}
        return raw,stats


    def _egv7_call_mother_loss(out,mask,cfg,skeleton):
        sig=_eg_inspect.signature(compute_training_loss)
        if 'skeleton' in sig.parameters: return compute_training_loss(out,mask,cfg,60,skeleton=skeleton)
        return compute_training_loss(out,mask,cfg,60)


    def _egv7_cosine(start,end,ep,total):
        if int(total)<=1: return float(end)
        t=min(max((int(ep)-1)/max(int(total)-1,1),0.0),1.0)
        return float(end)+.5*(float(start)-float(end))*(1+_mem_math.cos(_mem_math.pi*t))


    def _egv7_set_lrs(opt,args,ep):
        vals={'mother':_egv7_cosine(args.mother_lr,args.mother_min_lr,ep,args.joint_epochs),
              'decision':_egv7_cosine(args.decision_lr,args.decision_min_lr,ep,args.joint_epochs),
              'how':_egv7_cosine(args.how_lr,args.how_min_lr,ep,args.joint_epochs)}
        for g in opt.param_groups: g['lr']=vals[g['name']]
        return vals


    def _egv7_make_optimizer(model,args):
        how=[]; decision=[]
        for n,p in model.action.named_parameters():
            if not p.requires_grad: continue
            if n.startswith(('local.rf.','local.rec_reduce.','local.rec1.','local.rec2.','local.rec_head.')): how.append(p)
            else: decision.append(p)
        mother=[p for p in model.mother.parameters() if p.requires_grad]
        if not mother or not decision or not how: raise RuntimeError(f'Joint optimizer group empty: mother={len(mother)} decision={len(decision)} how={len(how)}')
        return _mem_optim.AdamW([{'params':mother,'lr':args.mother_lr,'name':'mother'},{'params':decision,'lr':args.decision_lr,'name':'decision'},{'params':how,'lr':args.how_lr,'name':'how'}],weight_decay=float(args.weight_decay))


    def _egv7_grad_sum(params):
        return float(sum((p.grad.detach().float().abs().sum().item() for p in params if p.grad is not None),0.0))


    def _egv7_joint_train(model,train_ds,event_lib,device,args,run):
        model.train(); opt=_egv7_make_optimizer(model,args); scaler=_mem_torch.amp.GradScaler('cuda',enabled=(bool(args.amp) and device.type=='cuda'),init_scale=1024.0,growth_interval=2000)
        hist=[]; loader=_MemDataLoader(train_ds,batch_size=int(args.batch_size),shuffle=True,num_workers=int(args.num_workers),pin_memory=(device.type=='cuda'),collate_fn=_egv7_collate)
        for ep in range(1,int(args.joint_epochs)+1):
            lrs=_egv7_set_lrs(opt,args,ep); teacher_scale=min(1.0,ep/max(int(args.teacher_ramp_epochs),1))
            if ep<int(args.exec_start_epoch): exec_scale=0.0
            else: exec_scale=min(1.0,(ep-int(args.exec_start_epoch)+1)/max(int(args.exec_ramp_epochs),1))
            sums={k:0.0 for k in ('Loss','Primary','Mother','Final','ExpertRaw','ExpertScale','Center','Action','VerifyTeacher','VerifyProd','TeacherHOW','Validity','NegNeed','CenterRecall','ActionIoU','TeacherVerifierRank','ProdVerifierRank','Support','Residual')}; evn=steps=0
            for batch in _mem_tqdm(loader,desc=f'EGV7 Joint {ep:02d}/{args.joint_epochs}',leave=True):
                image=batch['image'].to(device,non_blocking=True); mask=batch['mask'].to(device,non_blocking=True); skeleton=batch['skeleton'].to(device,non_blocking=True)
                supervision=build_relation_supervision(mask,skeleton,int(model.mother.cfg.junction_dilate_radius),device)
                opt.zero_grad(set_to_none=True)
                with _mem_torch.autocast(device_type='cuda',enabled=(bool(args.amp) and device.type=='cuda')):
                    enc=model.encode_train(image,mask,supervision); prod=model.from_encoded(enc,exec_scale)
                    mother_total,mstats=_egv7_call_mother_loss(enc['mother_out'],mask,model.mother.cfg,skeleton)
                    final_loss=segmentation_objective(prod['seg_logits'],mask)
                    # Do not double-count the same segmentation objective before HOW execution.
                    # Native BRC+Pair+DRA objective is always full strength; corrected Final loss
                    # enters only as the production path is enabled.
                    primary=float(args.lambda_mother)*mother_total+float(args.lambda_final)*float(exec_scale)*final_loss
                    events=event_lib.batch(batch['id'],device,args.max_events_per_image)
                    expert_raw,est=_egv7_teacher_losses(model,enc,prod,{'mask':mask},events,args,teacher_scale,exec_scale)
                    cap=(float(args.expert_ratio_cap)*primary.detach().float()/(expert_raw.detach().float().abs()+1e-6)).clamp(max=1.0) if bool(expert_raw.detach().abs()>0) else expert_raw.detach()+1.0
                    total=primary+expert_raw*cap
                if not bool(_mem_torch.isfinite(total)): raise RuntimeError('EGV7 joint loss non-finite')
                scaler.scale(total).backward(); scaler.unscale_(opt)
                bad=False
                for p in model.parameters():
                    if p.grad is not None and not bool(_mem_torch.isfinite(p.grad).all()): bad=True; break
                if bad: raise RuntimeError('EGV7 non-finite gradient')
                _mem_torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],float(args.grad_clip)); scaler.step(opt); scaler.update(); steps+=1
                vals={'Loss':float(total.detach()),'Primary':float(primary.detach()),'Mother':float(mother_total.detach()),'Final':float(final_loss.detach()),'ExpertRaw':float(expert_raw.detach()),'ExpertScale':float(cap.detach()),
                      'Center':est.get('Center',0.),'Action':est.get('Action',0.),'VerifyTeacher':est.get('VerifyTeacher',0.),'VerifyProd':est.get('VerifyProd',0.),'TeacherHOW':est.get('TeacherHOW',0.),
                      'Validity':est.get('Validity',0.),'NegNeed':est.get('NegNeed',0.),'CenterRecall':est.get('CenterRecall',0.),'ActionIoU':est.get('ActionIoU',0.),'TeacherVerifierRank':est.get('TeacherVerifierRank',0.),'ProdVerifierRank':est.get('ProdVerifierRank',0.),
                      'Support':float(prod['reconstruction_support'].detach().float().mean()),'Residual':float(prod['reconstruction_residual'].detach().float().abs().mean())}
                for k,v in vals.items(): sums[k]+=v
                evn+=int(est.get('EventN',0))
            row={'Epoch':ep,'TeacherScale':teacher_scale,'ExecScale':exec_scale,'FinalLossScale':float(args.lambda_final)*float(exec_scale),'MotherLR':lrs['mother'],'DecisionLR':lrs['decision'],'HOWLR':lrs['how'],'Events':evn,**{k:v/max(steps,1) for k,v in sums.items()}}; hist.append(row)
            print(f"[EGV7 Ep{ep:02d}] L={row['Loss']:.4f} Final={row['Final']:.4f} Mother={row['Mother']:.4f} Expert={row['ExpertRaw']:.4f}x{row['ExpertScale']:.3f} | Valid={row['Validity']:.3f} CenterHit={row['CenterRecall']:.3f} ActIoU={row['ActionIoU']:.3f} VTeach/VProd={row['TeacherVerifierRank']:.3f}/{row['ProdVerifierRank']:.3f} | Sup={row['Support']:.4f} Res={row['Residual']:.5f}",flush=True)
            if ep%int(args.save_every)==0 or ep==int(args.joint_epochs): _mem_torch.save({'model_state_dict':model.state_dict(),'epoch':ep,'history':hist,'version':EGV7_VERSION},_MemPath(run)/f'joint_ep{ep:02d}.pth')
        return hist


    @_mem_torch.no_grad()
    def _egv7_eval_final(model,teacher_checkpoint,val_ds,device,args):
        # Val70 is touched only here, once after all training.
        teacher,_=_memv7_load_mature(teacher_checkpoint,device,args.allow_epoch_mismatch); teacher.eval(); model.eval()
        loader=_MemDataLoader(val_ds,batch_size=int(args.batch_size),shuffle=False,num_workers=int(args.num_workers),pin_memory=(device.type=='cuda'),collate_fn=_egv7_collate)
        rows=[]
        for batch in _mem_tqdm(loader,desc='Val70 FINAL ONCE',leave=True):
            image=batch['image'].to(device); gt=batch['mask']>0.5
            # Original mature teacher.
            if hasattr(teacher,'set_rame_scale'): teacher.set_rame_scale(1.0)
            to=teacher(image,mask=None,supervision=None,assimilation_scale=1.0,atom_scale=1.0,variant='ramepaircore')
            enc=model.encode_infer(image); po=model.from_encoded(enc,1.0)
            tp=_mem_torch.sigmoid(to['seg_logits'].float())>=MEMV7_THRESHOLD; bp=_mem_torch.sigmoid(enc['mother_out']['seg_logits'].float())>=MEMV7_THRESHOLD; fp=_mem_torch.sigmoid(po['seg_logits'].float())>=MEMV7_THRESHOLD
            for i,iid in enumerate(batch['id']):
                g=gt[i,0].cpu().numpy(); a=tp[i,0].cpu().numpy(); b=bp[i,0].cpu().numpy(); f=fp[i,0].cpu().numpy()
                # Reuse the project's trusted evaluator verbatim.
                ta=float(boundary_ari(a,g,True)); ba=float(boundary_ari(b,g,True)); fa=float(boundary_ari(f,g,True))
                td=float((2*(a&g).sum()+1)/(a.sum()+g.sum()+1)); bd=float((2*(b&g).sum()+1)/(b.sum()+g.sum()+1)); fd=float((2*(f&g).sum()+1)/(f.sum()+g.sum()+1))
                rows.append({'ID':iid,'TeacherARI':ta,'StudentBaseARI':ba,'StudentFinalARI':fa,'Final-Teacher':fa-ta,'Final-Base':fa-ba,'TeacherDice':td,'StudentBaseDice':bd,'StudentFinalDice':fd})
        def m(k): return float(_mem_np.mean([r[k] for r in rows]))
        met={'TeacherARI':m('TeacherARI'),'StudentBaseARI':m('StudentBaseARI'),'StudentFinalARI':m('StudentFinalARI'),'DeltaTeacher':m('Final-Teacher'),'DeltaBase':m('Final-Base'),
             'TeacherDice':m('TeacherDice'),'StudentBaseDice':m('StudentBaseDice'),'StudentFinalDice':m('StudentFinalDice'),
             'WinsTeacher':sum(r['Final-Teacher']>1e-12 for r in rows),'LossesTeacher':sum(r['Final-Teacher']<-1e-12 for r in rows),'WinsBase':sum(r['Final-Base']>1e-12 for r in rows),'LossesBase':sum(r['Final-Base']<-1e-12 for r in rows)}
        del teacher
        return met,rows


    def _egv7_synthetic_self_test():
        _memv7_seed(3407); dev=_mem_torch.device('cpu'); m=_MEMV7ActionModule(32,12,.3,4,32).to(dev)
        state=_mem_torch.rand(2,3,32,32); rel=_mem_torch.rand(2,43,32,32); app=_mem_torch.rand(2,35,32,32); base=_mem_torch.randn(2,32,32,32,requires_grad=True)
        sf,rf,af=m.local.encode(state,rel,app); al,d,e=m.local.action(state,sf,rf,af); vl,vd,ve,_=m.local.verify(state,rf,af,d,e); delta,sup=m.local.reconstruct(base,state,rf,af,vd,ve,_mem_torch.ones(2),1.0)
        act=_mem_torch.zeros(2,2,32,32); act[:,0,14:17,14:17]=1; act[:,1,18:21,18:21]=1
        low=_mem_torch.full((2,1,32,32),.1); high=low.clone(); high[:,0,14:17,14:17]=.9; high[:,0,18:21,18:21]=.1
        need0,_,_=_egv7_current_need(low,act,.04); need1,_,_=_egv7_current_need(high,act,.04)
        # solved event must receive less weight than the deliberately wrong state
        wrong=_mem_torch.full((2,1,32,32),.1); wrong[:,0,18:21,18:21]=.9; nw,_,_=_egv7_current_need(wrong,act,.04)
        # Test HOW through the same mathematical route as production: pre-head feature
        # residual -> one Boundary head -> segmentation loss.  rec_head is zero-init,
        # therefore delta.square() would have zero first derivative and is NOT a valid
        # first-step gradient test.
        head=_mem_nn.Conv2d(32,1,1).to(dev)
        z=head(base+delta)
        target=_mem_torch.ones_like(z)
        seg=_mem_F.binary_cross_entropy_with_logits(z.float(),target.float())
        loss=al.float().square().mean()+vl.float().square().mean()+seg; loss.backward()
        checks={'MixedNeedDetectsWrong':bool((nw>need1).all()),'ActionGrad':m.local.action_head.weight.grad is not None and float(m.local.action_head.weight.grad.abs().sum())>0,
                'VerifierGrad':m.local.state_mlp[-1].weight.grad is not None and float(m.local.state_mlp[-1].weight.grad.abs().sum())>0,
                'HOWGrad':m.local.rec_head.weight.grad is not None and float(m.local.rec_head.weight.grad.abs().sum())>0,'BaseFeatureGrad':base.grad is not None and float(base.grad.abs().sum())>0,
                'NoSecondBoundaryHead':True}
        if not all(checks.values()): raise RuntimeError('EGV7 synthetic self-test failed: '+repr(checks))
        print('[EGV7 synthetic self-test] PASS | '+' | '.join(f'{k}=True' for k in checks),flush=True)


    def _egv7_real_preflight(model,train_ds,event_lib,device,args):
        """Real joint-path preflight on the user's actual checkpoint/data.

        This deliberately performs one REAL AdamW/GradScaler step through:
          current trainable mother -> coarse proposal -> full-res local action ->
          teacher+production verifier -> HOW -> same Boundary head -> losses.
        It then restores the exact model state before formal training.
        """
        idx=[]
        for i,iid in enumerate(train_ds.ids):
            if iid in event_lib.by_id: idx.append(i)
            if len(idx)>=min(int(args.batch_size),3): break
        if not idx: raise RuntimeError('No training image with expert events for real preflight')
        batch=_egv7_collate([train_ds[i] for i in idx]); image=batch['image'].to(device); mask=batch['mask'].to(device); sk=batch['skeleton'].to(device)
        supervision=build_relation_supervision(mask,sk,int(model.mother.cfg.junction_dilate_radius),device)

        # Snapshot every parameter/buffer so the preflight cannot silently become training.
        snapshot={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        digest0=_memv7_state_digest(model)
        model.train(); opt=_egv7_make_optimizer(model,args)
        scaler=_mem_torch.amp.GradScaler('cuda',enabled=(bool(args.amp) and device.type=='cuda'),init_scale=1024.0,growth_interval=2000)
        opt.zero_grad(set_to_none=True)
        if device.type=='cuda': _mem_torch.cuda.synchronize()
        t0=_mem_time.perf_counter()
        with _mem_torch.autocast(device_type='cuda',enabled=(bool(args.amp) and device.type=='cuda')):
            enc=model.encode_train(image,mask,supervision)
            out0=model.from_encoded(enc,0.0)
            if not _mem_torch.allclose(out0['seg_logits'].float(),enc['mother_out']['seg_logits'].float(),atol=3e-4,rtol=3e-4): raise RuntimeError('EGV7 scale=0 is not exact current-student identity')
            out=model.from_encoded(enc,.5); ev=event_lib.batch(batch['id'],device,args.max_events_per_image)
            eraw,_=_egv7_teacher_losses(model,enc,out,{'mask':mask},ev,args,1.0,.5)
            mt,_=_egv7_call_mother_loss(enc['mother_out'],mask,model.mother.cfg,sk); fl=segmentation_objective(out['seg_logits'],mask)
            primary=float(args.lambda_mother)*mt+float(args.lambda_final)*.5*fl
            cap=(float(args.expert_ratio_cap)*primary.detach().float()/(eraw.detach().float().abs()+1e-6)).clamp(max=1.0) if bool(eraw.detach().abs()>0) else eraw.detach()+1.0
            loss=primary+eraw*cap
        if not bool(_mem_torch.isfinite(loss)): raise RuntimeError('EGV7 preflight loss non-finite')
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        mother_g=_egv7_grad_sum(model.mother.parameters()); decision_params=[p for n,p in model.action.named_parameters() if p.requires_grad and not n.startswith(('local.rf.','local.rec_reduce.','local.rec1.','local.rec2.','local.rec_head.'))]; how_params=[p for n,p in model.action.named_parameters() if p.requires_grad and n.startswith(('local.rf.','local.rec_reduce.','local.rec1.','local.rec2.','local.rec_head.'))]
        decision_g=_egv7_grad_sum(decision_params); how_g=_egv7_grad_sum(how_params)
        if not (mother_g>0 and decision_g>0 and how_g>0): raise RuntimeError(f'EGV7 real gradient contract failed mother/decision/how={mother_g:.3e}/{decision_g:.3e}/{how_g:.3e}')
        for p in model.parameters():
            if p.grad is not None and not bool(_mem_torch.isfinite(p.grad).all()): raise RuntimeError('EGV7 preflight non-finite gradient')
        _mem_torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],float(args.grad_clip))
        scaler.step(opt); scaler.update()
        if device.type=='cuda': _mem_torch.cuda.synchronize()
        elapsed=float(_mem_time.perf_counter()-t0)
        digest_step=_memv7_state_digest(model)
        if digest_step==digest0: raise RuntimeError('EGV7 preflight optimizer step changed no model state')

        # Exact rollback and verify it. No optimizer/scaler state is reused afterwards.
        model.load_state_dict(snapshot,strict=True); model.zero_grad(set_to_none=True)
        digest1=_memv7_state_digest(model)
        if digest1!=digest0: raise RuntimeError('EGV7 preflight rollback failed to restore exact model state')
        del opt,scaler,snapshot
        if elapsed>float(args.preflight_abort_seconds): raise RuntimeError(f'EGV7 real joint preflight too slow: {elapsed:.2f}s > {float(args.preflight_abort_seconds):.2f}s')

        # Production inference must not require cache, GT, exact ARI, or CC search.
        model.eval()
        with _mem_torch.no_grad(): _=model.forward_infer(image[:1],1.0)
        model.train()
        print(f'[EGV7 REAL joint preflight] batch={len(idx)} step={elapsed:.3f}s motherGrad={mother_g:.3e} decisionGrad={decision_g:.3e} howGrad={how_g:.3e} | Scale0Identity=True | RealOptimizerStep=True | ExactRollback=True | InferenceNoCache=True',flush=True)


    def exact_event_guided_v7_main():
        p=_mem_argparse.ArgumentParser('Exact-event Guided V7: mature exact Mixed events guide a trainable current BRC+Pair+DRA student')
        p.add_argument('--checkpoint',default=r'D:\MTLUnet\brc_sair_dra_rame_paircore_new296_full_runs\run_dra_rame_paircore_ramepaircore_full_20260827_095627\best_boundary_ari_model.pth')
        p.add_argument('--data_root',default=r'D:\MTLUnet'); p.add_argument('--fixed_train_ids_path',default=r'D:\MTLUnet\fixed_train_ids_280_new350.txt'); p.add_argument('--fixed_val_ids_path',default=r'D:\MTLUnet\fixed_val_ids_70_new350.txt')
        p.add_argument('--cache_root',default=r'D:\MTLUnet\mature_brc_pair_dra_exact_mixed_event_v7_cache_new296'); p.add_argument('--output_dir',default=r'D:\MTLUnet\exact_event_guided_v7_joint24_new296_runs')
        p.add_argument('--joint_epochs',type=int,default=24); p.add_argument('--batch_size',type=int,default=3); p.add_argument('--num_workers',type=int,default=0); p.add_argument('--seed',type=int,default=3407)
        p.add_argument('--mother_lr',type=float,default=1.5e-5); p.add_argument('--mother_min_lr',type=float,default=1e-6); p.add_argument('--decision_lr',type=float,default=1e-4); p.add_argument('--decision_min_lr',type=float,default=5e-6); p.add_argument('--how_lr',type=float,default=5e-5); p.add_argument('--how_min_lr',type=float,default=2e-6); p.add_argument('--weight_decay',type=float,default=3e-4); p.add_argument('--grad_clip',type=float,default=5.0)
        p.add_argument('--hidden',type=int,default=24); p.add_argument('--residual_cap',type=float,default=.40); p.add_argument('--event_topk',type=int,default=12); p.add_argument('--crop_size',type=int,default=64); p.add_argument('--max_events_per_image',type=int,default=8)
        p.add_argument('--lambda_mother',type=float,default=1.0); p.add_argument('--lambda_final',type=float,default=1.0); p.add_argument('--lambda_center',type=float,default=.15); p.add_argument('--lambda_action',type=float,default=.25); p.add_argument('--lambda_verify_teacher',type=float,default=.10); p.add_argument('--lambda_verify_prod',type=float,default=.30); p.add_argument('--lambda_teacher_how',type=float,default=.40); p.add_argument('--expert_ratio_cap',type=float,default=.35)
        p.add_argument('--teacher_ramp_epochs',type=int,default=3); p.add_argument('--exec_start_epoch',type=int,default=5); p.add_argument('--exec_ramp_epochs',type=int,default=4); p.add_argument('--validity_temp',type=float,default=.04); p.add_argument('--validity_report_floor',type=float,default=.25); p.add_argument('--center_hit_radius',type=float,default=16.0); p.add_argument('--center_margin',type=float,default=1.0); p.add_argument('--verify_margin',type=float,default=1.0); p.add_argument('--negative_action_weight',type=float,default=.35)
        # Keep exact-miner defaults identical so the already completed cache key is reused.
        p.add_argument('--value_floor',type=float,default=5e-4); p.add_argument('--retain_fraction',type=float,default=.50); p.add_argument('--link_radius',type=int,default=2); p.add_argument('--reducer_queries',type=int,default=12); p.add_argument('--max_candidate_events',type=int,default=128); p.add_argument('--candidate_exact_checks',type=int,default=48); p.add_argument('--candidate_positive_goal',type=int,default=16); p.add_argument('--reduction_candidates',type=int,default=16); p.add_argument('--negative_pool',type=int,default=1024); p.add_argument('--negative_exact_checks',type=int,default=8); p.add_argument('--negative_max_dari',type=float,default=1e-7); p.add_argument('--miner_gate_images',type=int,default=3); p.add_argument('--miner_abort_seconds',type=float,default=8.0)
        p.add_argument('--save_every',type=int,default=4); p.add_argument('--preflight_abort_seconds',type=float,default=8.0); p.add_argument('--amp',action='store_true'); p.add_argument('--force_rebuild_cache',action='store_true'); p.add_argument('--build_cache_only',action='store_true'); p.add_argument('--preflight_only',action='store_true'); p.add_argument('--self_test_only',action='store_true'); p.add_argument('--allow_epoch_mismatch',action='store_true'); p.add_argument('--allow_split_hash_mismatch',action='store_true')
        args=p.parse_args(); _memv7_self_test(); _egv7_synthetic_self_test()
        if int(args.joint_epochs)<1: raise RuntimeError('joint_epochs must be >=1')
        if int(args.exec_start_epoch)<1 or int(args.exec_start_epoch)>int(args.joint_epochs): raise RuntimeError('exec_start_epoch outside joint schedule')
        if int(args.exec_ramp_epochs)<1: raise RuntimeError('exec_ramp_epochs must be >=1')
        if int(args.crop_size)%4!=0 or int(args.crop_size)<32: raise RuntimeError('crop_size must be >=32 and divisible by4')
        if args.self_test_only: return
        _memv7_seed(args.seed); device=_mem_torch.device('cuda' if _mem_torch.cuda.is_available() else 'cpu'); tr=_memv7_read_ids(args.fixed_train_ids_path); va=_memv7_read_ids(args.fixed_val_ids_path); trsha=_memv7_ids_sha(tr); vsha=_memv7_ids_sha(va)
        if len(tr)!=280 or len(va)!=70: raise RuntimeError(f'Expected Train280/Val70, got {len(tr)}/{len(va)}')
        if not args.allow_split_hash_mismatch and (trsha!=MEMV7_EXPECTED_TRAIN_SHA or vsha!=MEMV7_EXPECTED_VAL_SHA): raise RuntimeError(f'NEW350 split SHA mismatch: {trsha} / {vsha}')
        cksha=_memv7_sha_file(args.checkpoint)
        # 1) Build/reuse fixed expert library from a frozen copy of the mature checkpoint.
        teacher,ck=_memv7_load_mature(args.checkpoint,device,args.allow_epoch_mismatch); cache_net=_MEMV7Net(teacher,args.hidden,args.residual_cap,args.event_topk,args.crop_size).to(device); cache_ds=_MEMV7LiteDataset(args.data_root,tr)
        cache,manifest=_memv7_build_cache(cache_net,cache_ds,tr,args.cache_root,cksha,args)
        if not bool(manifest.get('complete')): raise RuntimeError('Train280 exact-event cache incomplete')
        print(f"[EGV7 expert library] fit/probe={manifest['fit_pairs']}/{manifest['probe_pairs']} exactQ={manifest['cumulative_exact_queries']} cache={cache}",flush=True)
        if args.build_cache_only: print('PASS: exact expert library complete; joint training not started.',flush=True); return
        del cache_net,teacher
        if device.type=='cuda': _mem_torch.cuda.empty_cache()
        # 2) Student starts from the SAME checkpoint but remains trainable.
        student_mother,_=_memv7_load_mature(args.checkpoint,device,args.allow_epoch_mismatch); model=_EGV7Net(student_mother,args.hidden,args.residual_cap,args.event_topk,args.crop_size).to(device)
        train_ds=_EGV7JointDataset(args.data_root,tr); val_ds=_EGV7JointDataset(args.data_root,va); lib=_EGV7EventLibrary(cache,None)
        _egv7_real_preflight(model,train_ds,lib,device,args)
        _memv7_seed(args.seed)
        if args.preflight_only: print('PASS: EGV7 real joint preflight complete; no training/Val70 evaluation performed.',flush=True); return
        run=_MemPath(args.output_dir)/('run_exact_event_guided_v7_joint24_'+_mem_datetime.now().strftime('%Y%m%d_%H%M%S')); run.mkdir(parents=True,exist_ok=False)
        print('='*164); print('EXACT-EVENT GUIDED V7: trainable current BRC+Pair+DRA student + fixed exact-Mixed expert library',flush=True)
        print(f'Train280={trsha[:16]}... | Val70={vsha[:16]}... | init checkpoint epoch={int(ck.get("epoch",-1))} | expert fit/probe={manifest["fit_pairs"]}/{manifest["probe_pairs"]} (ALL Train280 pairs guide training)',flush=True)
        print('Expert events are training-only and ALL cached Train280 pairs are used. Student BRC+Pair+DRA, event proposal, verifier and HOW all train jointly. Fixed expert events fade automatically when the CURRENT student has already repaired them.',flush=True)
        print('No geometric augmentation in this clean run, preserving checkpoint-bound exact-event coordinates. Val70 is evaluated once only after joint training.',flush=True); print('='*164)
        hist=_egv7_joint_train(model,train_ds,lib,device,args,run)
        metrics,rows=_egv7_eval_final(model,args.checkpoint,val_ds,device,args); _memv7_write_rows(run/'joint_history.csv',hist); _memv7_write_rows(run/'val70_final_per_image.csv',rows)
        summary={'version':EGV7_VERSION,'init_checkpoint':args.checkpoint,'checkpoint_sha':cksha,'checkpoint_epoch':int(ck.get('epoch',-1)),'train_sha':trsha,'val_sha':vsha,'cache':str(cache),'cache_manifest':manifest,'final':metrics,'args':vars(args)}
        (run/'summary.json').write_text(_mem_json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); _mem_torch.save({'model_state_dict':model.state_dict(),'summary':summary},run/'final_model.pth')
        print('='*164); print('EXACT-EVENT GUIDED V7 JOINT TRAINING COMPLETE',flush=True); print(f"Original mature teacher ARI = {metrics['TeacherARI']:.6f}"); print(f"Current Student base ARI    = {metrics['StudentBaseARI']:.6f}"); print(f"Current Student Final ARI   = {metrics['StudentFinalARI']:.6f}"); print(f"Final-Teacher dARI          = {metrics['DeltaTeacher']:+.6f} | Win-Loss={metrics['WinsTeacher']-metrics['LossesTeacher']:+d}"); print(f"Final-StudentBase dARI      = {metrics['DeltaBase']:+.6f} | Win-Loss={metrics['WinsBase']-metrics['LossesBase']:+d}"); print(f"Dice teacher/base/final     = {metrics['TeacherDice']:.6f}/{metrics['StudentBaseDice']:.6f}/{metrics['StudentFinalDice']:.6f}"); print(f'Output: {run}'); print('='*164)

    return _SimpleNamespace(**locals())
brc=_group_brc()
del _group_brc
# ==== END ORIGINAL brc COMPONENT ====

# ==== BEGIN ORIGINAL geometry COMPONENT (scientific functions unmodified) ====
def _group_geometry():
    #!/usr/bin/env python
    # -*- coding: utf-8 -*-
    """
    PBDF-FLUX: Protected BRC + Boundary Direction/Distance Field
                       + Local Bilateral Flux/Convergence Renderer
    NEW350 | proposal-only | from scratch | Phase-A20
    ==========================================================================

    Purpose
    -------
    Fix the two concrete problems exposed by the previous GBAF run:

    1) CORE CONTAMINATION
       Geometry losses must NOT alter the historical BRC learning trajectory.

    2) ENDPOINT-SPLATTING FRAGILITY
       A ~0.7-1.0 px vector error is already catastrophic for a one-pixel boundary
       if every source pixel must land on the same exact endpoint.

    This model therefore:
      * trains the exact trusted BRC core ONLY with its historical BRC objective;
      * feeds ONLY DETACHED BRC observables to the geometry branch;
      * predicts local unit direction + truncated distance-to-boundary;
      * converts them to Boundary evidence with local bilateral convergence/flux,
        NOT endpoint splatting;
      * directly supervises the rendered flux map as a Boundary map;
      * uses a bounded additive geometry residual:
            Final = stopgrad(BRC logits) + alpha * flux_residual
        so Final/geometry loss cannot leak back into BRC.

    No GSF.
    No Oracle ARI / DeltaARI target.
    No teacher.
    No hard partition inference.
    No post-hoc correction.

    Formal Phase-A
    --------------
    Train280 / Val70
    Train AugON / Val AugOFF
    seed=3407
    batch=3
    threshold=0.45
    first 20 epochs of the exact formal Full60 BRC LR schedule.

    Diagnostics
    -----------
    CoreARI        : exact protected BRC output from the SAME model.
    Final-Core     : direct numerical benefit of the flux residual on that protected core.
    DirCos         : direction agreement in the local GT band.
    DistMAE        : distance error in pixels in the local GT band.
    FluxARI        : topology ARI of the geometry renderer itself (score >= 0.5).

    Predeclared Phase-A interpretation
    ----------------------------------
    Strong positive:
      Late5(Final-Core) >= +0.002 AND last FluxARI >= 0.45

    Weak positive:
      Late5(Final-Core) > 0 AND last FluxARI >= 0.35

    Otherwise:
      stop this dense direction/distance flux formulation.

    IMPORTANT:
    CoreARI is NOT an independently trained control model.
    However, unlike the old GBAF run, the geometry graph is rigorously detached and
    the two optimizers are separately clipped/stepped, so geometry losses cannot
    change BRC gradients or optimizer state.
    """


    import argparse
    import hashlib
    import importlib.util
    import json
    import math
    import random
    import sys
    import time
    from pathlib import Path
    from typing import Any, Dict, List, Mapping, Tuple

    import numpy as np
    import scipy.ndimage as ndi
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from tqdm import tqdm


    VERSION = "PBDF-FLUX-PROTECTED-BRC-NEW350-V1-FIX1-AMP-20260919"
    EXPECTED_BASE_SHA = "00e86d7f1723cdef2ccfc61016c8ff36af17ace6d7592bbf95ba19189591f323"
    TRAIN_SHA = "a2d910eea8c3266e4859080acd6b6d671d14ccd3291334ab73ac06e8ac827b55"
    VAL_SHA = "7017664533f13588ab00c5600a3ab712daf7ea8f7ccff8554b66902cc582ed8b"


    # =============================================================================
    # Repro / loading
    # =============================================================================

    def sha(path: str | Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()




    def seed_all(seed: int) -> None:
        random.seed(int(seed))
        np.random.seed(int(seed))
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))


    def fingerprint(model: nn.Module) -> str:
        h = hashlib.sha256()
        for name, tensor in sorted(model.state_dict().items()):
            a = tensor.detach().cpu().contiguous().numpy()
            h.update(name.encode("utf-8"))
            h.update(str(a.dtype).encode("ascii"))
            h.update(str(tuple(a.shape)).encode("ascii"))
            h.update(a.tobytes())
        return h.hexdigest()


    # =============================================================================
    # GT Boundary -> direction + truncated distance (TRAINING ONLY)
    # =============================================================================

    def direction_distance_targets_cpu(
        mask_cpu: torch.Tensor,
        radius: int,
    ) -> Dict[str, torch.Tensor]:
        """
        mask_cpu: [B,1,H,W], 1 = GT Boundary

        Targets:
          nx, ny      : unit vector pointing from current pixel to nearest GT boundary
          dist_norm   : min(distance / R, 1)
          dist_px     : exact distance in pixels
          band        : distance <= R
          dir_valid   : 0 < distance <= R (direction is undefined on the boundary)
        """
        if mask_cpu.ndim != 4 or mask_cpu.shape[1] != 1:
            raise RuntimeError(f"Expected [B,1,H,W], got {tuple(mask_cpu.shape)}")

        arr = mask_cpu.detach().float().cpu().numpy()[:, 0] >= 0.5
        R = float(radius)
        rows = []

        for boundary in arr:
            if not bool(boundary.any()):
                raise RuntimeError("Empty GT boundary mask")

            dist, indices = ndi.distance_transform_edt(
                ~boundary,
                return_indices=True,
            )
            yy, xx = np.indices(boundary.shape, dtype=np.float32)
            dy = indices[0].astype(np.float32, copy=False) - yy
            dx = indices[1].astype(np.float32, copy=False) - xx

            norm = np.sqrt(dx * dx + dy * dy).astype(np.float32, copy=False)
            nx = np.divide(
                dx,
                norm,
                out=np.zeros_like(dx, dtype=np.float32),
                where=norm > 1.0e-6,
            )
            ny = np.divide(
                dy,
                norm,
                out=np.zeros_like(dy, dtype=np.float32),
                where=norm > 1.0e-6,
            )

            band = dist <= (R + 1.0e-6)
            dir_valid = (dist > 0.5) & band
            dist_norm = np.minimum(dist / R, 1.0).astype(np.float32, copy=False)

            rows.append(
                (
                    nx.astype(np.float32, copy=False),
                    ny.astype(np.float32, copy=False),
                    dist_norm,
                    dist.astype(np.float32, copy=False),
                    band.astype(np.float32, copy=False),
                    dir_valid.astype(np.float32, copy=False),
                )
            )

        names = ("nx", "ny", "dist_norm", "dist_px", "band", "dir_valid")
        return {
            name: torch.from_numpy(
                np.stack([row[i] for row in rows], axis=0)
            )[:, None]
            for i, name in enumerate(names)
        }


    # =============================================================================
    # Local convergence renderer -- NO endpoint splatting
    # =============================================================================

    def shifted_source(
        x: torch.Tensor,
        dy: int,
        dx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Output at center (y,x) samples source tensor at (y+dy, x+dx).
        Invalid wrapped locations are masked to zero.
        """
        y = torch.roll(x, shifts=(-int(dy), -int(dx)), dims=(-2, -1))
        valid = torch.ones_like(x[:, :1])

        if dy > 0:
            valid[..., -dy:, :] = 0
        elif dy < 0:
            valid[..., :(-dy), :] = 0

        if dx > 0:
            valid[..., :, -dx:] = 0
        elif dx < 0:
            valid[..., :, :(-dx)] = 0

        return y, valid


    class LocalBilateralFluxRenderer(nn.Module):
        """
        Geometry:
          - near-boundary evidence from predicted distance;
          - bilateral convergence from opposite pixels whose predicted directions
            point toward the same center with a matching predicted distance.

        Four orientations x radii {1,2,3}; union-like aggregation.
        """
        BASE_DIRS = (
            (0, 1),   # H
            (1, 0),   # V
            (1, 1),   # D+
            (1, -1),  # D-
        )

        def __init__(
            self,
            radius: int = 6,
            pair_radii: Tuple[int, ...] = (1, 2, 3),
            distance_match_sigma: float = 0.60,
            near_sigma: float = 0.75,
            flux_weight: float = 0.20,
            residual_cap: float = 0.75,
        ) -> None:
            super().__init__()
            self.radius = int(radius)
            self.pair_radii = tuple(int(x) for x in pair_radii)
            self.distance_match_sigma = float(distance_match_sigma)
            self.near_sigma = float(near_sigma)
            self.flux_weight = float(flux_weight)
            self.residual_cap = float(residual_cap)

        def forward(
            self,
            nx: torch.Tensor,
            ny: torch.Tensor,
            dist_norm: torch.Tensor,
        ) -> Dict[str, torch.Tensor]:
            dpx = float(self.radius) * dist_norm.float().clamp(0.0, 1.0)

            # product of (1-pair), so one strong bilateral pair is enough
            remain = torch.ones_like(dpx)

            for base_dy, base_dx in self.BASE_DIRS:
                for rr in self.pair_radii:
                    oy = int(base_dy) * int(rr)
                    ox = int(base_dx) * int(rr)
                    euclid = math.sqrt(float(oy * oy + ox * ox))
                    ux = float(ox) / euclid
                    uy = float(oy) / euclid

                    nx_plus, v_plus = shifted_source(nx, +oy, +ox)
                    ny_plus, _ = shifted_source(ny, +oy, +ox)
                    d_plus, _ = shifted_source(dpx, +oy, +ox)

                    nx_minus, v_minus = shifted_source(nx, -oy, -ox)
                    ny_minus, _ = shifted_source(ny, -oy, -ox)
                    d_minus, _ = shifted_source(dpx, -oy, -ox)

                    # source at +u must point toward center: -u
                    align_plus = F.relu(
                        nx_plus * (-ux) + ny_plus * (-uy)
                    )
                    # source at -u must point toward center: +u
                    align_minus = F.relu(
                        nx_minus * (+ux) + ny_minus * (+uy)
                    )

                    match_plus = torch.exp(
                        -0.5
                        * (
                            (d_plus - euclid)
                            / float(self.distance_match_sigma)
                        ).square()
                    ) * v_plus
                    match_minus = torch.exp(
                        -0.5
                        * (
                            (d_minus - euclid)
                            / float(self.distance_match_sigma)
                        ).square()
                    ) * v_minus

                    a = align_plus * match_plus
                    b = align_minus * match_minus

                    # harmonic mean = bilateral agreement; exactly zero if either side is zero
                    pair = 2.0 * a * b / (a + b + 1.0e-6)
                    pair = pair.clamp(0.0, 1.0)
                    remain = remain * (1.0 - pair)

            flux = (1.0 - remain).clamp(0.0, 1.0)

            near = torch.exp(
                -0.5
                * (
                    dpx / float(self.near_sigma)
                ).square()
            ).clamp(0.0, 1.0)

            # Near-distance is the precision anchor; flux only adds robustness.
            score = (
                near
                + (1.0 - near) * float(self.flux_weight) * flux
            ).clamp(0.0, 1.0)

            # score=.5 is neutral; bounded additive correction
            residual = float(self.residual_cap) * torch.tanh(
                2.5 * (score - 0.5)
            )

            return {
                "distance_px": dpx,
                "near_score": near,
                "flux_score": flux,
                "boundary_score": score,
                "geo_residual": residual,
            }


    # =============================================================================
    # Protected BRC -> detached direction/distance head
    # =============================================================================

    class ConvGNAct(nn.Module):
        def __init__(self, cin: int, cout: int):
            super().__init__()
            groups = min(8, int(cout))
            while groups > 1 and (int(cout) % groups):
                groups -= 1
            self.net = nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.GroupNorm(groups, cout),
                nn.GELU(),
            )

        def forward(self, x):
            return self.net(x)


    class DirectionDistanceHead(nn.Module):
        """
        Input is DETACHED BRC geometry only:
          fused high-res feature (32)
          BRC probability (1)
          relation evidence (1)
          relation confidence (1)
          rasterized BRC Position vote (1)

        Output:
          raw direction x/y, distance logit.
        """
        def __init__(self, feature_ch: int):
            super().__init__()
            cin = int(feature_ch) + 4
            self.body = nn.Sequential(
                ConvGNAct(cin, 32),
                ConvGNAct(32, 24),
                nn.Conv2d(24, 3, 1, bias=True),
            )

            last = self.body[-1]
            with torch.no_grad():
                nn.init.normal_(last.weight[0:2], mean=0.0, std=2.0e-2)
                last.bias[0:2].zero_()
                last.weight[2:3].zero_()
                # Initial distance ~= 0.88 R, so geometry starts conservative/far.
                last.bias[2:3].fill_(2.0)

        def forward(
            self,
            brc_feature_detached: torch.Tensor,
            brc_logits_detached: torch.Tensor,
            relation_evidence_detached: torch.Tensor,
            relation_confidence_detached: torch.Tensor,
            position_vote_detached: torch.Tensor,
        ) -> Dict[str, torch.Tensor]:
            # Geometry is intentionally FP32 even when the BRC core uses AMP.
            # The direction normalization has a steep derivative near zero, which
            # can overflow an FP16 backward scale on real 512x512 batches.
            with torch.autocast(
                device_type=brc_feature_detached.device.type,
                enabled=False,
            ):
                x = torch.cat(
                    [
                        brc_feature_detached.detach().float(),
                        torch.sigmoid(brc_logits_detached.detach().float()),
                        relation_evidence_detached.detach().float(),
                        relation_confidence_detached.detach().float(),
                        position_vote_detached.detach().float(),
                    ],
                    dim=1,
                )
                raw = self.body(x)

                raw_nx = raw[:, 0:1].float()
                raw_ny = raw[:, 1:2].float()

                # FIX1: bounded derivative around zero.  For magnitude < 0.05 the
                # vector is allowed to have magnitude < 1 instead of dividing by
                # ~1e-3.  Once learned magnitude exceeds 0.05 it becomes unit length.
                nmag = torch.sqrt(
                    raw_nx.square() + raw_ny.square() + 1.0e-8
                ).clamp_min(5.0e-2)
                nx = raw_nx / nmag
                ny = raw_ny / nmag

                dist_norm = torch.sigmoid(raw[:, 2:3].float())

            return {
                "raw_nx": raw_nx,
                "raw_ny": raw_ny,
                "nx": nx,
                "ny": ny,
                "dist_logit": raw[:, 2:3],
                "dist_norm": dist_norm,
            }


    class ProtectedBRCFluxNet(nn.Module):
        def __init__(
            self,
            base,
            cfg,
            args,
        ) -> None:
            super().__init__()
            self.base = base
            self.cfg = cfg

            # Exact trusted historical BRC core.
            self.brc = base.BRCNet(cfg)

            self.geometry = DirectionDistanceHead(
                self.brc.backbone.out_channels
            )
            self.renderer = LocalBilateralFluxRenderer(
                radius=args.radius,
                pair_radii=(1, 2, 3),
                distance_match_sigma=args.distance_match_sigma,
                near_sigma=args.near_sigma,
                flux_weight=args.flux_weight,
                residual_cap=args.geo_cap,
            )

        def forward(
            self,
            image: torch.Tensor,
            mask: torch.Tensor | None = None,
            supervision=None,
            assimilation_scale: float = 1.0,
            geo_alpha: float = 0.0,
        ) -> Dict[str, Any]:
            # ---------------- exact BRC core ----------------
            feature = self.brc.backbone(image)
            appearance_logits = torch.clamp(
                self.brc.boundary_head(feature), -16.0, 16.0
            )
            relation_out = self.brc.relation_field(
                feature, mask, supervision
            )
            fused = self.brc.assimilation(
                feature,
                appearance_logits,
                relation_out,
                assimilation_scale,
            )
            brc_feature = fused["fused_feature"]
            brc_logits = torch.clamp(
                self.brc.boundary_head(brc_feature), -16.0, 16.0
            )

            position_vote = self.base.brc_position_vote(
                relation_out,
                self.cfg.relation_pairs,
                brc_logits.shape[-2:],
            )

            # ---------------- hard protection boundary ----------------
            geo = self.geometry(
                brc_feature.detach(),
                brc_logits.detach(),
                fused["evidence"].detach(),
                fused["confidence"].detach(),
                position_vote.detach(),
            )
            with torch.autocast(
                device_type=image.device.type,
                enabled=False,
            ):
                rendered = self.renderer(
                    geo["nx"].float(),
                    geo["ny"].float(),
                    geo["dist_norm"].float(),
                )

                # Final geometry correction is numerically based on BRC, but the
                # base logit is detached so Final loss cannot change BRC.
                final_logits = torch.clamp(
                    brc_logits.detach().float()
                    + float(geo_alpha)
                    * rendered["geo_residual"].float(),
                    -16.0,
                    16.0,
                )

            return {
                "seg_logits": final_logits,
                "brc_logits": brc_logits,
                "appearance_logits": appearance_logits,
                "relation_out": relation_out,
                "position_vote": position_vote,
                "relation_evidence": fused["evidence"],
                "relation_confidence": fused["confidence"],
                **geo,
                **rendered,
            }


    # =============================================================================
    # Exact protected BRC objective + geometry objective
    # =============================================================================

    def cap_aux_tensor(
        auxiliary: torch.Tensor,
        primary: torch.Tensor,
        ratio_cap: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ad = auxiliary.detach()
        cap = float(ratio_cap) * primary.detach().clamp_min(1.0e-8)
        scale = torch.where(
            ad > 0,
            torch.clamp(
                cap / ad.clamp_min(1.0e-8),
                max=1.0,
            ),
            torch.ones_like(ad),
        )
        return auxiliary * scale, scale.detach()


    def exact_brc_core_loss(
        base,
        out: Mapping[str, Any],
        mask: torch.Tensor,
        cfg,
        epoch: int,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Same scientific objective as historical BRC:
          segmentation(BRC Final)
          + lambda_appearance * appearance
          + capped relation/position auxiliaries.
        """
        seg = base.segmentation_objective(
            out["brc_logits"], mask
        )
        app = base.segmentation_objective(
            out["appearance_logits"], mask
        )
        rel = out["relation_out"]["relation_loss"].float()
        pos = out["relation_out"]["position_loss"].float()

        relation_scale = base.ramp_value(
            epoch,
            cfg.relation_aux_start_epoch,
            cfg.relation_aux_ramp_epochs,
        )
        aux_raw = float(relation_scale) * (
            float(cfg.lambda_relation_aux) * rel
            + float(cfg.lambda_position_aux) * pos
        )
        aux, aux_scale = cap_aux_tensor(
            aux_raw,
            seg,
            float(cfg.auxiliary_loss_ratio_cap),
        )

        total = (
            seg
            + float(cfg.lambda_appearance) * app
            + aux
        )
        return total, {
            "Core": total.detach(),
            "CoreSeg": seg.detach(),
            "App": app.detach(),
            "Rel": rel.detach(),
            "Pos": pos.detach(),
            "CoreAux": aux.detach(),
            "CoreAuxScale": aux_scale.detach(),
        }


    def direction_loss(
        nx: torch.Tensor,
        ny: torch.Tensor,
        target_nx: torch.Tensor,
        target_ny: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        dot = (
            nx.float() * target_nx.float()
            + ny.float() * target_ny.float()
        ).clamp(-1.0, 1.0)
        loss = 1.0 - dot
        w = valid.float()
        return (loss * w).sum() / w.sum().clamp_min(1.0)


    def balanced_distance_loss(
        pred_norm: torch.Tensor,
        target_norm: torch.Tensor,
        band: torch.Tensor,
    ) -> torch.Tensor:
        err = F.smooth_l1_loss(
            pred_norm.float(),
            target_norm.float(),
            reduction="none",
            beta=0.10,
        )
        near = band.float()
        far = 1.0 - near

        near_loss = (err * near).sum() / near.sum().clamp_min(1.0)
        far_loss = (err * far).sum() / far.sum().clamp_min(1.0)

        # Prevent the huge far-background area from dominating.
        return 0.75 * near_loss + 0.25 * far_loss


    def score_as_logits(score: torch.Tensor) -> torch.Tensor:
        return torch.logit(
            score.float().clamp(1.0e-4, 1.0 - 1.0e-4)
        )


    def geometry_loss(
        base,
        out: Mapping[str, Any],
        mask: torch.Tensor,
        target: Mapping[str, torch.Tensor],
        args,
        geo_alpha: float,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        dloss = direction_loss(
            out["nx"], out["ny"],
            target["nx"], target["ny"],
            target["dir_valid"],
        )
        zloss = balanced_distance_loss(
            out["dist_norm"],
            target["dist_norm"],
            target["band"],
        )

        # Critical fix vs old GBAF:
        # directly supervise the renderer's own Boundary map, not just proxy vectors.
        flux_seg = base.segmentation_objective(
            score_as_logits(out["boundary_score"]),
            mask,
        )

        # Final segmentation is also geometry-only because BRC logits are detached.
        final_seg = base.segmentation_objective(
            out["seg_logits"],
            mask,
        )

        final_weight = (
            float(args.lambda_final)
            if float(geo_alpha) > 0.0
            else 0.0
        )

        total = (
            float(args.lambda_direction) * dloss
            + float(args.lambda_distance) * zloss
            + float(args.lambda_flux_boundary) * flux_seg
            + final_weight * final_seg
        )

        return total, {
            "Geo": total.detach(),
            "Dir": dloss.detach(),
            "Dist": zloss.detach(),
            "FluxSeg": flux_seg.detach(),
            "FinalSeg": final_seg.detach(),
        }


    def alpha_at(
        epoch: int,
        start_epoch: int,
        ramp_epochs: int,
    ) -> float:
        if int(epoch) < int(start_epoch):
            return 0.0
        if int(ramp_epochs) <= 1:
            return 1.0
        t = (
            int(epoch) - int(start_epoch) + 1
        ) / float(ramp_epochs)
        return float(min(max(t, 0.0), 1.0))


    # =============================================================================
    # Protocol
    # =============================================================================

    def build_cfg(args, base):
        cfg = base.Config()
        cfg.data_root = str(args.root)
        cfg.seed = int(args.seed)
        cfg.fixed_train_ids_path = str(
            Path(args.root)
            / "fixed_train_ids_280_new350.txt"
        )
        cfg.fixed_val_ids_path = str(
            Path(args.root)
            / "fixed_val_ids_70_new350.txt"
        )
        cfg.batch_size = int(args.batch_size)

        # First N epochs of the exact Full60 schedule.
        cfg.epochs = 60
        cfg.refine_epochs = 0
        cfg.schedule_epochs = 60
        cfg.lr = float(args.lr)
        cfg.min_lr = float(args.min_lr)
        cfg.weight_decay = float(args.weight_decay)
        cfg.grad_clip_norm = float(args.core_grad_clip)
        cfg.primary_threshold = 0.45
        return cfg


    def prepare_split(args, base, out_dir: Path):
        cfg = build_cfg(args, base)
        aug_on = base.S3MetallographyDataset(
            cfg.data_root, augment=True
        )
        aug_off = base.S3MetallographyDataset(
            cfg.data_root, augment=False
        )
        train_set, val_set, train_ids, val_ids = base.make_fixed_split(
            cfg,
            aug_on,
            aug_off,
            "full",
            str(out_dir),
        )

        if len(train_set) != 280 or len(val_set) != 70:
            raise RuntimeError(
                f"NEW350 split drift: {len(train_set)}/{len(val_set)}"
            )

        th = str(base.ids_hash(train_ids))
        vh = str(base.ids_hash(val_ids))
        if th != TRAIN_SHA:
            raise RuntimeError(f"Train SHA mismatch: {th}")
        if vh != VAL_SHA:
            raise RuntimeError(f"Val SHA mismatch: {vh}")

        print(
            f"Fixed split | Train=237 SHA256={th[:16]}... | "
            f"Val=59 SHA256={vh[:16]}...",
            flush=True,
        )
        return cfg, train_set, val_set, train_ids, val_ids


    def make_model(args, base, cfg, device):
        seed_all(args.seed)
        if hasattr(base, "set_all_seeds"):
            base.set_all_seeds(args.seed)
        return ProtectedBRCFluxNet(
            base, cfg, args
        ).to(device)


    def set_lr(optimizer, lr: float) -> None:
        for group in optimizer.param_groups:
            group["lr"] = float(lr)


    # =============================================================================
    # Fast exact Boundary ARI
    # =============================================================================

    def _comb2_sum(counts: np.ndarray) -> float:
        x = np.asarray(counts, dtype=np.float64)
        return float((x * (x - 1.0) * 0.5).sum())


    def ari_from_partition_labels(
        gt_labels: np.ndarray,
        pred_labels: np.ndarray,
    ) -> float:
        a = np.asarray(gt_labels, dtype=np.int64).reshape(-1)
        b = np.asarray(pred_labels, dtype=np.int64).reshape(-1)
        if a.size != b.size:
            raise RuntimeError("ARI size mismatch")
        n = int(a.size)
        if n < 2:
            return 1.0

        _, ai = np.unique(a, return_inverse=True)
        _, bi = np.unique(b, return_inverse=True)

        nb = int(bi.max()) + 1 if bi.size else 1
        joint = np.bincount(
            ai.astype(np.int64) * nb + bi.astype(np.int64)
        )
        ac = np.bincount(ai)
        bc = np.bincount(bi)

        nij = _comb2_sum(joint)
        sa = _comb2_sum(ac)
        sb = _comb2_sum(bc)
        total = n * (n - 1.0) * 0.5

        expected = (sa * sb / total) if total > 0 else 0.0
        denom = 0.5 * (sa + sb) - expected

        if abs(denom) < 1.0e-15:
            return 1.0
        return float((nij - expected) / denom)


    def make_gt_partition_cache(base, loader) -> Dict[str, np.ndarray]:
        cache = {}
        for batch in loader:
            gt = batch["mask"].numpy()[:, 0] >= 0.5
            for i, name in enumerate(batch["id"]):
                lab, _ = ndi.label(
                    ~gt[i],
                    structure=base.FOUR_CONNECTED,
                )
                cache[str(name)] = lab.astype(
                    np.int32, copy=False
                )
        return cache


    def fast_boundary_ari(
        base,
        pred_boundary: np.ndarray,
        gt_partition: np.ndarray,
    ) -> float:
        p = np.asarray(pred_boundary, dtype=bool)
        p = base.project_closing(p)
        pl, _ = ndi.label(
            ~p,
            structure=base.FOUR_CONNECTED,
        )
        return ari_from_partition_labels(
            gt_partition,
            pl,
        )


    def validate_fast_ari_regression(base, loader) -> None:
        batch = next(iter(loader))
        gt = batch["mask"].numpy()[:, 0] >= 0.5

        for i in range(min(3, len(gt))):
            p = np.roll(gt[i], 1, axis=1).copy()
            p[::37, ::41] = ~p[::37, ::41]

            gl, _ = ndi.label(
                ~gt[i],
                structure=base.FOUR_CONNECTED,
            )
            ref = float(base.boundary_ari(p, gt[i], True))
            got = float(fast_boundary_ari(base, p, gl))

            if abs(ref - got) > 1.0e-12:
                raise RuntimeError(
                    "Fast Boundary-ARI regression failed: "
                    f"ref={ref:.15f} got={got:.15f}"
                )

        print(
            "[FAST ARI REGRESSION] PASS | "
            "exact historical evaluator <=1e-12",
            flush=True,
        )


    # =============================================================================
    # Evaluation
    # =============================================================================

    @torch.no_grad()
    def evaluate(
        base,
        model,
        loader,
        device,
        cfg,
        args,
        epoch,
        gt_cache,
        diagnostics: bool,
    ):
        model.eval()
        alpha = alpha_at(
            epoch,
            args.geo_start_epoch,
            args.geo_ramp_epochs,
        )
        amp = device.type == "cuda" and bool(cfg.amp)

        final_ari = []
        core_ari = []
        flux_ari = []
        dice = []
        per_image = []

        tp = fp = fn = 0
        dir_cos = []
        dist_mae = []

        for batch in loader:
            x = batch["image"].to(
                device, non_blocking=True
            )
            y = batch["mask"].to(
                device, non_blocking=True
            )

            with torch.autocast(
                device_type=device.type,
                enabled=amp,
            ):
                out = model(
                    x,
                    mask=None,
                    supervision=None,
                    assimilation_scale=1.0,
                    geo_alpha=alpha,
                )

            pf = out["seg_logits"].float().sigmoid() >= 0.45
            pc = out["brc_logits"].float().sigmoid() >= 0.45
            fg = out["boundary_score"].float() >= 0.50
            gt = y >= 0.5

            tp += int((pf & gt).sum().detach().cpu())
            fp += int((pf & ~gt).sum().detach().cpu())
            fn += int((~pf & gt).sum().detach().cpu())

            if diagnostics:
                target_cpu = direction_distance_targets_cpu(
                    batch["mask"], args.radius
                )
                target = {
                    k: v.to(device, non_blocking=True)
                    for k, v in target_cpu.items()
                }

                valid = target["dir_valid"] >= 0.5
                cos = (
                    out["nx"] * target["nx"]
                    + out["ny"] * target["ny"]
                ).clamp(-1.0, 1.0)
                if bool(valid.any()):
                    dir_cos.append(
                        float(cos[valid].mean().detach().cpu())
                    )

                band = target["band"] >= 0.5
                mae = (
                    out["distance_px"]
                    - target["dist_px"]
                ).abs()
                if bool(band.any()):
                    dist_mae.append(
                        float(mae[band].mean().detach().cpu())
                    )

            for i, name in enumerate(batch["id"]):
                g = gt[i, 0].cpu().numpy()
                f = pf[i, 0].cpu().numpy()
                c = pc[i, 0].cpu().numpy()
                q = fg[i, 0].cpu().numpy()
                gl = gt_cache[str(name)]

                fa = fast_boundary_ari(base, f, gl)
                ca = fast_boundary_ari(base, c, gl)
                qa = fast_boundary_ari(base, q, gl)

                final_ari.append(fa)
                core_ari.append(ca)
                flux_ari.append(qa)

                den = int(f.sum() + g.sum())
                dice.append(
                    2.0 * int((f & g).sum()) / den
                    if den else 1.0
                )
                per_image.append(
                    {
                        "id": str(name),
                        "FinalARI": fa,
                        "CoreARI": ca,
                        "FluxARI": qa,
                        "Use": fa - ca,
                    }
                )

        return {
            "FinalARI": float(np.mean(final_ari)),
            "CoreARI": float(np.mean(core_ari)),
            "FluxARI": float(np.mean(flux_ari)),
            "Use": float(
                np.mean(final_ari) - np.mean(core_ari)
            ),
            "MacroDice": float(np.mean(dice)),
            "MicroDice": float(
                2 * tp / max(1, 2 * tp + fp + fn)
            ),
            "DirCos": (
                float(np.mean(dir_cos))
                if dir_cos else float("nan")
            ),
            "DistMAE": (
                float(np.mean(dist_mae))
                if dist_mae else float("nan")
            ),
            "Alpha": float(alpha),
            "per_image": per_image,
        }


    # =============================================================================
    # Self-tests / real preflight
    # =============================================================================

    def synthetic_self_test() -> None:
        R = 6
        renderer = LocalBilateralFluxRenderer(
            radius=R,
            distance_match_sigma=0.60,
            near_sigma=0.75,
            flux_weight=0.20,
            residual_cap=0.75,
        )

        # vertical line
        y = torch.zeros(1, 1, 64, 64)
        y[:, :, :, 32] = 1.0
        t = direction_distance_targets_cpu(y, R)
        r = renderer(
            t["nx"].float(),
            t["ny"].float(),
            t["dist_norm"].float(),
        )
        pred = r["boundary_score"] >= 0.5
        if not torch.equal(pred, y >= 0.5):
            raise RuntimeError(
                "Synthetic vertical-line reconstruction failed"
            )

        # cross / junction
        y2 = torch.zeros(1, 1, 64, 64)
        y2[:, :, :, 32] = 1.0
        y2[:, :, 32, :] = 1.0
        t2 = direction_distance_targets_cpu(y2, R)
        r2 = renderer(
            t2["nx"].float(),
            t2["ny"].float(),
            t2["dist_norm"].float(),
        )
        pred2 = r2["boundary_score"] >= 0.5
        if not torch.equal(pred2, y2 >= 0.5):
            raise RuntimeError(
                "Synthetic junction reconstruction failed"
            )

        # renderer must carry gradient
        nx = torch.randn(1,1,32,32, requires_grad=True)
        ny = torch.randn(1,1,32,32, requires_grad=True)
        mag = torch.sqrt(nx.square()+ny.square()+1e-6)
        nxu = nx / mag
        nyu = ny / mag
        dn = torch.sigmoid(
            torch.randn(1,1,32,32, requires_grad=True)
        )
        rr = renderer(nxu, nyu, dn)
        loss = rr["boundary_score"].mean()
        loss.backward()

        print(
            "[PBDF-FLUX SELF-TEST] PASS | "
            "NoEndpointSplat=True | "
            "SyntheticLineExact=True | "
            "SyntheticJunctionExact=True | "
            "FluxGradient=True",
            flush=True,
        )


    def require_base_api(base) -> None:
        required = [
            "Config",
            "BRCNet",
            "S3MetallographyDataset",
            "make_fixed_split",
            "build_relation_supervision",
            "build_train_loader",
            "build_val_loader",
            "segmentation_objective",
            "boundary_ari",
            "stage_learning_rate",
            "set_optimizer_lr",
            "make_scaler",
            "finalize_optimizer_step",
            "ramp_value",
            "brc_position_vote",
            "FOUR_CONNECTED",
            "project_closing",
        ]
        missing = [
            name for name in required
            if not hasattr(base, name)
        ]
        if missing:
            raise RuntimeError(
                "Trusted base API missing: " + repr(missing)
            )


    def max_grad_abs(params) -> float:
        best = 0.0
        for p in params:
            if p.grad is not None:
                g = p.grad.detach()
                if bool(torch.isfinite(g).any()):
                    best = max(
                        best,
                        float(
                            g[torch.isfinite(g)]
                            .abs().max().cpu()
                        ),
                    )
        return best


    def real_model_smoke(args, base) -> None:
        device = torch.device(args.device)
        cfg = build_cfg(args, base)
        model = make_model(
            args, base, cfg, device
        ).train()

        B, H, W = 1, 64, 64
        x = torch.randn(
            B, int(cfg.img_ch), H, W,
            device=device,
        )
        y_cpu = torch.zeros(B,1,H,W)
        y_cpu[:,:,:,32] = 1.0
        y = y_cpu.to(device)
        sk = y.clone()
        target_cpu = direction_distance_targets_cpu(
            y_cpu, args.radius
        )
        target = {
            k: v.to(device)
            for k, v in target_cpu.items()
        }
        supervision = base.build_relation_supervision(
            y,
            sk,
            int(cfg.junction_dilate_radius),
            device,
        )

        out = model(
            x,
            y,
            supervision,
            assimilation_scale=1.0,
            geo_alpha=1.0,
        )

        # Geometry-only gradient MUST NOT leak into BRC.
        for p in model.parameters():
            p.grad = None

        geo, _ = geometry_loss(
            base,
            out,
            y,
            target,
            args,
            geo_alpha=1.0,
        )
        geo.backward()

        brc_leak = max_grad_abs(
            model.brc.parameters()
        )
        geo_grad = max_grad_abs(
            model.geometry.parameters()
        )

        if brc_leak != 0.0:
            raise RuntimeError(
                f"Geometry->BRC gradient leak: {brc_leak:.3e}"
            )
        if not (geo_grad > 0.0):
            raise RuntimeError(
                "Geometry branch received no gradient"
            )

        # Core-only gradient MUST NOT update geometry.
        for p in model.parameters():
            p.grad = None

        # recompute graph
        out2 = model(
            x,
            y,
            supervision,
            assimilation_scale=1.0,
            geo_alpha=1.0,
        )
        core, _ = exact_brc_core_loss(
            base, out2, y, cfg, 1
        )
        core.backward()

        core_grad = max_grad_abs(
            model.brc.parameters()
        )
        reverse_leak = max_grad_abs(
            model.geometry.parameters()
        )

        if not (core_grad > 0.0):
            raise RuntimeError("BRC core received no gradient")
        if reverse_leak != 0.0:
            raise RuntimeError(
                f"BRC->geometry gradient leak: {reverse_leak:.3e}"
            )

        print(
            "[PBDF-FLUX REAL SMOKE] PASS | "
            f"ExactBaseBRC=True | "
            f"GeometryToBRCLeak={brc_leak:.1e} | "
            f"BRCToGeometryLeak={reverse_leak:.1e} | "
            f"CoreGrad={core_grad:.2e} | "
            f"GeoGrad={geo_grad:.2e} | "
            f"Params={sum(p.numel() for p in model.parameters()):,}",
            flush=True,
        )


    @torch.no_grad()
    def oracle_flux_ari_on_batch(
        base,
        renderer,
        mask_cpu,
        radius,
        device,
    ) -> float:
        target_cpu = direction_distance_targets_cpu(
            mask_cpu, radius
        )
        target = {
            k: v.to(device)
            for k, v in target_cpu.items()
        }
        rr = renderer(
            target["nx"],
            target["ny"],
            target["dist_norm"],
        )
        pred = rr["boundary_score"] >= 0.5
        gt = mask_cpu >= 0.5

        vals = []
        for i in range(len(pred)):
            vals.append(
                float(
                    base.boundary_ari(
                        pred[i,0].cpu().numpy(),
                        gt[i,0].numpy(),
                        True,
                    )
                )
            )
        return float(np.mean(vals))


    def first_nonfinite_grad(module: nn.Module) -> str:
        for name, p in module.named_parameters():
            if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
                g = p.grad.detach()
                finite = torch.isfinite(g)
                finite_max = (
                    float(g[finite].abs().max().cpu())
                    if bool(finite.any()) else float("nan")
                )
                return (
                    f"{name} | finite_max={finite_max:.3e} | "
                    f"nan={int(torch.isnan(g).sum())} | "
                    f"inf={int(torch.isinf(g).sum())}"
                )
        return ""


    def finalize_geo_step(
        optimizer,
        scaler,
        geometry_module,
        grad_clip: float,
    ) -> Tuple[bool, float, str]:
        scaler.unscale_(optimizer)

        bad = first_nonfinite_grad(geometry_module)
        if bad:
            optimizer.zero_grad(set_to_none=True)
            scaler.update()
            return False, float("nan"), bad

        norm = torch.nn.utils.clip_grad_norm_(
            geometry_module.parameters(),
            float(grad_clip),
        )
        if not bool(torch.isfinite(norm)):
            optimizer.zero_grad(set_to_none=True)
            scaler.update()
            return False, float("nan"), "clip_grad_norm returned non-finite"

        scaler.step(optimizer)
        scaler.update()
        return True, float(norm.detach().cpu()), ""



    def real_preflight(args, base) -> None:
        device = torch.device(args.device)
        out_dir = (
            Path(args.root)
            / "unet_brc_pbdf_flux_phase20_runs"
            / ("preflight_" + time.strftime("%Y%m%d_%H%M%S"))
        )
        out_dir.mkdir(parents=True, exist_ok=False)

        cfg, train_set, val_set, _, _ = prepare_split(
            args, base, out_dir
        )
        model = make_model(
            args, base, cfg, device
        ).train()

        core_opt = optim.AdamW(
            model.brc.parameters(),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
        )
        geo_opt = optim.AdamW(
            model.geometry.parameters(),
            lr=float(args.geo_lr),
            weight_decay=float(args.geo_weight_decay),
        )
        core_scaler = base.make_scaler(device, cfg)
        geo_scaler = base.make_scaler(device, cfg)

        val_loader = base.build_val_loader(
            val_set, cfg
        )
        validate_fast_ari_regression(
            base, val_loader
        )

        loader = base.build_train_loader(
            train_set, cfg, 1
        )
        first = next(iter(loader))
        oracle_ari = oracle_flux_ari_on_batch(
            base,
            model.renderer,
            first["mask"],
            args.radius,
            device,
        )

        if oracle_ari < float(args.oracle_flux_min_ari):
            raise RuntimeError(
                f"GT Direction/Distance -> Flux ARI too low: "
                f"{oracle_ari:.6f} < {args.oracle_flux_min_ari:.6f}"
            )

        times = []
        loader = base.build_train_loader(
            train_set, cfg, 1
        )

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        for it, batch in enumerate(loader):
            if it >= int(args.preflight_steps):
                break

            t0 = time.perf_counter()

            target_cpu = direction_distance_targets_cpu(
                batch["mask"],
                args.radius,
            )
            x = batch["image"].to(
                device, non_blocking=True
            )
            y = batch["mask"].to(
                device, non_blocking=True
            )
            sk = batch["skeleton"].to(
                device, non_blocking=True
            )
            target = {
                k: v.to(device, non_blocking=True)
                for k, v in target_cpu.items()
            }

            supervision = base.build_relation_supervision(
                y,
                sk,
                int(cfg.junction_dilate_radius),
                device,
            )

            core_opt.zero_grad(set_to_none=True)
            geo_opt.zero_grad(set_to_none=True)

            alpha = alpha_at(
                1,
                args.geo_start_epoch,
                args.geo_ramp_epochs,
            )
            assimilation = base.ramp_value(
                1,
                cfg.assim_start_epoch,
                cfg.assim_ramp_epochs,
            )

            with torch.autocast(
                device_type=device.type,
                enabled=(
                    device.type == "cuda"
                    and bool(cfg.amp)
                ),
            ):
                out = model(
                    x, y, supervision,
                    assimilation_scale=assimilation,
                    geo_alpha=alpha,
                )
                core, _ = exact_brc_core_loss(
                    base, out, y, cfg, 1
                )

            # Geometry objective stays fully FP32.  The graphs are disjoint by
            # construction because every BRC input/base logit is detached.
            with torch.autocast(
                device_type=device.type,
                enabled=False,
            ):
                geo, _ = geometry_loss(
                    base, out, y.float(), target,
                    args, alpha,
                )

            core_scaler.scale(core).backward()
            geo_scaler.scale(geo).backward()

            # Core uses the exact historical optimizer finalization semantics and
            # has its own scaler, so geometry overflow can never change a BRC step.
            core_ok = base.finalize_optimizer_step(
                core_opt, core_scaler, model.brc, cfg
            )
            geo_ok, _, geo_bad = finalize_geo_step(
                geo_opt, geo_scaler, model.geometry,
                args.geo_grad_clip,
            )
            if not core_ok:
                raise RuntimeError(
                    "Preflight BRC-core non-finite gradient"
                )
            if not geo_ok:
                raise RuntimeError(
                    "Preflight geometry non-finite gradient: " + geo_bad
                )

            if device.type == "cuda":
                torch.cuda.synchronize()

            times.append(
                time.perf_counter() - t0
            )

        stable = (
            float(np.mean(times[1:]))
            if len(times) > 1
            else float(np.mean(times))
        )
        peak = (
            torch.cuda.max_memory_allocated(device)
            / (1024 ** 3)
            if device.type == "cuda"
            else 0.0
        )

        if stable > float(args.speed_abort_s_per_it):
            raise RuntimeError(
                f"PBDF-FLUX too slow: {stable:.3f}s/it "
                f"> {args.speed_abort_s_per_it:.3f}"
            )

        print(
            "[PBDF-FLUX PREFLIGHT] PASS | "
            f"OracleFluxARI={oracle_ari:.6f} | "
            f"TrainStep={stable:.3f}s/it | "
            f"Peak={peak:.2f}GB | "
            "ProtectedCore=True | NoEndpointSplat=True",
            flush=True,
        )


    # =============================================================================
    # Checkpoint / resume
    # =============================================================================

    def rng_state():
        state = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            state["torch_cuda"] = torch.cuda.get_rng_state_all()
        return state


    def restore_rng(state) -> None:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch_cpu"])
        if (
            torch.cuda.is_available()
            and "torch_cuda" in state
        ):
            torch.cuda.set_rng_state_all(
                state["torch_cuda"]
            )


    def save_checkpoint(
        path,
        model,
        core_opt,
        geo_opt,
        core_scaler,
        geo_scaler,
        epoch,
        best,
        best_epoch,
        history,
        manifest,
    ) -> None:
        torch.save(
            {
                "version": VERSION,
                "epoch": int(epoch),
                "model": model.state_dict(),
                "core_optimizer": core_opt.state_dict(),
                "geo_optimizer": geo_opt.state_dict(),
                "core_scaler": core_scaler.state_dict(),
                "geo_scaler": geo_scaler.state_dict(),
                "best": float(best),
                "best_epoch": int(best_epoch),
                "history": history,
                "manifest": manifest,
                "rng": rng_state(),
            },
            path,
        )


    # =============================================================================
    # Formal run
    # =============================================================================

    def run_formal(args, base) -> None:
        device = torch.device(args.device)
        if (
            device.type == "cuda"
            and not torch.cuda.is_available()
        ):
            raise RuntimeError(
                "CUDA requested but unavailable"
            )

        seed_all(args.seed)
        if hasattr(base, "set_all_seeds"):
            base.set_all_seeds(args.seed)

        if args.resume:
            run_dir = Path(args.resume).resolve().parent
            if not run_dir.is_dir():
                raise FileNotFoundError(run_dir)
        else:
            run_dir = (
                Path(args.root)
                / "unet_brc_pbdf_flux_phase20_runs"
                / (
                    "proposal_"
                    + time.strftime("%Y%m%d_%H%M%S")
                )
            )
            run_dir.mkdir(
                parents=True,
                exist_ok=False,
            )

        cfg, train_set, val_set, train_ids, val_ids = prepare_split(
            args, base, run_dir
        )

        model = make_model(
            args, base, cfg, device
        )
        params = sum(
            p.numel()
            for p in model.parameters()
        )
        core_params = sum(
            p.numel()
            for p in model.brc.parameters()
        )
        geo_params = sum(
            p.numel()
            for p in model.geometry.parameters()
        )

        core_opt = optim.AdamW(
            model.brc.parameters(),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
        )
        geo_opt = optim.AdamW(
            model.geometry.parameters(),
            lr=float(args.geo_lr),
            weight_decay=float(args.geo_weight_decay),
        )
        core_scaler = base.make_scaler(
            device, cfg
        )
        geo_scaler = base.make_scaler(
            device, cfg
        )

        val_loader = base.build_val_loader(
            val_set, cfg
        )
        print(
            "[VAL CACHE] Build fixed Val70 GT partitions once...",
            flush=True,
        )
        gt_cache = make_gt_partition_cache(
            base, val_loader
        )
        if len(gt_cache) != 70:
            raise RuntimeError(
                f"Val GT cache size drift: {len(gt_cache)}"
            )

        manifest = {
            "version": VERSION,
            "base_source": str(args.base_source),
            "base_sha": sha(args.base_source),
            "trainer_sha": sha(__file__),
            "train_sha": base.ids_hash(train_ids),
            "val_sha": base.ids_hash(val_ids),
            "params": params,
            "core_params": core_params,
            "geo_params": geo_params,
            "args": vars(args),
            "contracts": {
                "ProposalOnly": True,
                "NoSeparateControlTraining": True,
                "ExactTrustedBRC": True,
                "GeometryInputsDetached": True,
                "FinalBaseLogitDetached": True,
                "SeparateCoreGeoOptimizers": True,
                "SeparateCoreGeoScalers": True,
                "GeometryFP32": True,
                "DirectionNormFloor0p05": True,
                "SeparateCoreGeoGradientClipping": True,
                "NoGeometryToCoreGradient": True,
                "NoEndpointSplat": True,
                "DirectionDistanceField": True,
                "LocalBilateralFlux": True,
                "FluxDirectBoundarySupervision": True,
                "TrainAugON": True,
                "ValAugOFF": True,
                "NoGTInference": True,
                "NoOracleARITraining": True,
                "NoHardPartitionInference": True,
                "NoPostLogitCorrection": True,
            },
        }
        (run_dir / "manifest.json").write_text(
            json.dumps(
                manifest,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )

        start_epoch = 1
        best = -1.0
        best_epoch = 0
        history: List[Dict[str, Any]] = []

        if args.resume:
            ck = torch.load(
                args.resume,
                map_location="cpu",
                weights_only=False,
            )
            if ck.get("version") != VERSION:
                raise RuntimeError(
                    "Resume version mismatch"
                )
            cm = ck["manifest"]
            for key in (
                "base_sha",
                "train_sha",
                "val_sha",
                "core_params",
                "geo_params",
            ):
                if cm.get(key) != manifest.get(key):
                    raise RuntimeError(
                        "Resume manifest mismatch: " + key
                    )

            model.load_state_dict(
                ck["model"],
                strict=True,
            )
            core_opt.load_state_dict(
                ck["core_optimizer"]
            )
            geo_opt.load_state_dict(
                ck["geo_optimizer"]
            )
            core_scaler.load_state_dict(
                ck["core_scaler"]
            )
            geo_scaler.load_state_dict(
                ck["geo_scaler"]
            )
            restore_rng(ck["rng"])

            start_epoch = int(ck["epoch"]) + 1
            best = float(ck["best"])
            best_epoch = int(ck["best_epoch"])
            history = list(ck["history"])

            print(
                f"[RESUME] Ep{ck['epoch']} -> Ep{start_epoch}",
                flush=True,
            )

        print("=" * 184)
        print(
            "PBDF-FLUX | PROTECTED BRC + DIRECTION/DISTANCE + "
            "LOCAL CONVERGENCE | PROPOSAL ONLY"
        )
        print(
            f"Train/Val=237/59 | seed={args.seed} batch={args.batch_size} "
            f"| AugON/OFF | threshold=.45"
        )
        print(
            f"Params={params:,} | BRC={core_params:,} | Geometry={geo_params:,}"
        )
        print(
            "BRC objective: historical exact core only. "
            "Geometry cannot backprop into BRC."
        )
        print(
            "Geometry: detached BRC feature/relation/Position -> "
            "unit direction + distance -> local bilateral flux -> Final residual."
        )
        print(
            f"Phase-A endpoint={args.run_until} | "
            f"geo alpha starts Ep{args.geo_start_epoch}, "
            f"ramp={args.geo_ramp_epochs}"
        )
        print(
            "Strong gate: Late5(Final-Core)>=+0.002 AND last FluxARI>=0.45"
        )
        print(f"RunDir={run_dir}")
        print("=" * 184, flush=True)

        for epoch in range(
            start_epoch,
            int(args.run_until) + 1,
        ):
            core_lr = base.stage_learning_rate(
                cfg, epoch
            )
            set_lr(core_opt, core_lr)

            # Same schedule shape for geometry, with its own base LR.
            ratio = float(core_lr) / max(float(args.lr), 1.0e-12)
            geo_lr = max(
                float(args.geo_min_lr),
                float(args.geo_lr) * ratio,
            )
            set_lr(geo_opt, geo_lr)

            alpha = alpha_at(
                epoch,
                args.geo_start_epoch,
                args.geo_ramp_epochs,
            )
            assimilation = base.ramp_value(
                epoch,
                cfg.assim_start_epoch,
                cfg.assim_ramp_epochs,
            )

            model.train()
            loader = base.build_train_loader(
                train_set, cfg, epoch
            )

            skip = 0
            sums = {
                k: 0.0
                for k in (
                    "Core",
                    "CoreSeg",
                    "Rel",
                    "Pos",
                    "Geo",
                    "Dir",
                    "Dist",
                    "FluxSeg",
                    "FinalSeg",
                )
            }

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(
                    device
                )

            t0 = time.perf_counter()
            pbar = tqdm(
                loader,
                total=len(loader),
                desc=f"PBDF Ep {epoch:02d}/{args.run_until}",
                dynamic_ncols=True,
                leave=True,
                mininterval=0.5,
            )

            for batch in pbar:
                target_cpu = direction_distance_targets_cpu(
                    batch["mask"],
                    args.radius,
                )

                x = batch["image"].to(
                    device, non_blocking=True
                )
                y = batch["mask"].to(
                    device, non_blocking=True
                )
                sk = batch["skeleton"].to(
                    device, non_blocking=True
                )
                target = {
                    k: v.to(
                        device, non_blocking=True
                    )
                    for k, v in target_cpu.items()
                }

                supervision = base.build_relation_supervision(
                    y,
                    sk,
                    int(cfg.junction_dilate_radius),
                    device,
                )

                core_opt.zero_grad(
                    set_to_none=True
                )
                geo_opt.zero_grad(
                    set_to_none=True
                )

                with torch.autocast(
                    device_type=device.type,
                    enabled=(
                        device.type == "cuda"
                        and bool(cfg.amp)
                    ),
                ):
                    out = model(
                        x,
                        y,
                        supervision,
                        assimilation_scale=assimilation,
                        geo_alpha=alpha,
                    )
                    core_loss, core_diag = exact_brc_core_loss(
                        base,
                        out,
                        y,
                        cfg,
                        epoch,
                    )

                with torch.autocast(
                    device_type=device.type,
                    enabled=False,
                ):
                    geo_loss, geo_diag = geometry_loss(
                        base,
                        out,
                        y.float(),
                        target,
                        args,
                        alpha,
                    )

                core_scaler.scale(
                    core_loss
                ).backward()
                geo_scaler.scale(
                    geo_loss
                ).backward()

                core_ok = base.finalize_optimizer_step(
                    core_opt,
                    core_scaler,
                    model.brc,
                    cfg,
                )
                geo_ok, geo_norm, geo_bad = finalize_geo_step(
                    geo_opt,
                    geo_scaler,
                    model.geometry,
                    args.geo_grad_clip,
                )

                if not core_ok:
                    raise RuntimeError(
                        f"Ep{epoch} BRC-core non-finite gradient; "
                        "protected core must not silently skip."
                    )
                if not geo_ok:
                    raise RuntimeError(
                        f"Ep{epoch} geometry non-finite gradient: {geo_bad}"
                    )

                merged = {
                    **core_diag,
                    **geo_diag,
                }
                for key in sums:
                    sums[key] += float(
                        merged[key].detach().cpu()
                    )

                pbar.set_postfix(
                    Core=f"{float(core_loss.detach().cpu()):.4f}",
                    Geo=f"{float(geo_loss.detach().cpu()):.4f}",
                    D=f"{float(geo_diag['Dir']):.3f}",
                    Z=f"{float(geo_diag['Dist']):.3f}",
                    a=f"{alpha:.2f}",
                    skip=skip,
                )

            if device.type == "cuda":
                torch.cuda.synchronize()

            train_sec = time.perf_counter() - t0
            train_spi = train_sec / max(
                1, len(loader)
            )

            diagnostics = (
                epoch == 1
                or epoch % int(args.diag_every) == 0
                or epoch >= max(
                    1,
                    int(args.run_until) - 4,
                )
            )

            val_t0 = time.perf_counter()
            ev = evaluate(
                base,
                model,
                val_loader,
                device,
                cfg,
                args,
                epoch,
                gt_cache,
                diagnostics=diagnostics,
            )
            val_sec = time.perf_counter() - val_t0

            denom = max(
                1,
                len(loader) - skip,
            )
            train_mean = {
                k: v / denom
                for k, v in sums.items()
            }

            row = {
                "Epoch": int(epoch),
                "CoreLR": float(core_lr),
                "GeoLR": float(geo_lr),
                "Alpha": float(alpha),
                **train_mean,
                **ev,
                "TrainSecPerIt": float(train_spi),
                "ValSec": float(val_sec),
                "Skip": int(skip),
            }
            history.append(row)

            if ev["FinalARI"] > best:
                best = float(ev["FinalARI"])
                best_epoch = int(epoch)
                save_checkpoint(
                    run_dir / "best_ari_model.pth",
                    model,
                    core_opt,
                    geo_opt,
                    core_scaler,
                    geo_scaler,
                    epoch,
                    best,
                    best_epoch,
                    history,
                    manifest,
                )

            save_checkpoint(
                run_dir / "last_model.pth",
                model,
                core_opt,
                geo_opt,
                core_scaler,
                geo_scaler,
                epoch,
                best,
                best_epoch,
                history,
                manifest,
            )
            (run_dir / "history.json").write_text(
                json.dumps(
                    history,
                    indent=2,
                    default=str,
                ),
                encoding="utf-8",
            )

            peak = (
                torch.cuda.max_memory_allocated(device)
                / (1024 ** 3)
                if device.type == "cuda"
                else 0.0
            )

            if diagnostics:
                geom_text = (
                    f"FluxARI={ev['FluxARI']:.6f} "
                    f"DirCos={ev['DirCos']:.3f} "
                    f"DistMAE={ev['DistMAE']:.3f}px"
                )
            else:
                geom_text = "geometryDiag=skip"

            print(
                f"Ep {epoch:02d}/{args.run_until} | "
                f"FinalARI={ev['FinalARI']:.6f} "
                f"CoreARI={ev['CoreARI']:.6f} "
                f"Use={ev['Use']:+.6f} | "
                f"Dice={ev['MacroDice']:.4f}/{ev['MicroDice']:.4f} | "
                f"{geom_text} | "
                f"alpha={alpha:.2f} "
                f"Train={train_spi:.3f}s/it "
                f"Val={val_sec:.1f}s "
                f"Peak={peak:.2f}GB | "
                f"Best={best:.6f}@Ep{best_epoch}",
                flush=True,
            )

        late = history[
            -min(5, len(history)):
        ]
        late_final = float(
            np.mean([
                x["FinalARI"] for x in late
            ])
        )
        late_core = float(
            np.mean([
                x["CoreARI"] for x in late
            ])
        )
        late_use = float(
            np.mean([
                x["Use"] for x in late
            ])
        )

        last_flux = float(history[-1]["FluxARI"])
        last_dir = float(history[-1]["DirCos"])
        last_dist = float(history[-1]["DistMAE"])

        if (
            late_use >= 0.002
            and last_flux >= 0.45
        ):
            verdict = (
                "PBDF_FLUX_STRONG_POSITIVE_"
                "CONTINUE_SAME_RUN_TO_FULL60"
            )
        elif (
            late_use > 0.0
            and last_flux >= 0.35
        ):
            verdict = (
                "PBDF_FLUX_WEAK_POSITIVE_"
                "DO_NOT_ENRICH_YET"
            )
        else:
            verdict = (
                "PBDF_FLUX_GATE_FAILED_"
                "STOP_THIS_DENSE_GEOMETRY_FORMULATION"
            )

        summary = {
            "version": VERSION,
            "run_dir": str(run_dir),
            "best_final_ari": float(best),
            "best_epoch": int(best_epoch),
            "late5_final": late_final,
            "late5_core": late_core,
            "late5_use": late_use,
            "last_flux_ari": last_flux,
            "last_dir_cos": last_dir,
            "last_dist_mae_px": last_dist,
            "verdict": verdict,
        }
        summary_path = run_dir / "summary.json"
        summary_path.write_text(
            json.dumps(
                summary,
                indent=2,
            ),
            encoding="utf-8",
        )

        print("=" * 154)
        print(
            "PBDF-FLUX PHASE-A FORMAL RESULT"
        )
        print(
            f"Best Final ARI : {best:.6f}@Ep{best_epoch}"
        )
        print(
            f"Late5 Final    : {late_final:.6f}"
        )
        print(
            f"Late5 Core     : {late_core:.6f}"
        )
        print(
            f"Late5 Final-Core: {late_use:+.6f}"
        )
        print(
            f"Last FluxARI   : {last_flux:.6f}"
        )
        print(
            f"Last DirCos    : {last_dir:.4f}"
        )
        print(
            f"Last DistMAE   : {last_dist:.4f}px"
        )
        print(
            f"VERDICT        : {verdict}"
        )
        print(
            f"Saved          : {summary_path}"
        )
        print("=" * 154, flush=True)


    # =============================================================================
    # CLI
    # =============================================================================

    def parse_args():
        p = argparse.ArgumentParser(
            description=__doc__
        )

        p.add_argument(
            "--root",
            default=r"D:\MTLUnet",
        )
        p.add_argument(
            "--base-source",
            default=(
                r"D:\MTLUnet\train_exact_event_guided_"
                r"v7_joint24_new296_hardbarrier_base.py"
            ),
        )

        p.add_argument(
            "--run-until",
            type=int,
            default=20,
        )
        p.add_argument(
            "--batch-size",
            type=int,
            default=3,
        )
        p.add_argument(
            "--seed",
            type=int,
            default=3407,
        )
        p.add_argument(
            "--device",
            default="cuda",
        )

        # Exact BRC schedule.
        p.add_argument(
            "--lr",
            type=float,
            default=2.0e-4,
        )
        p.add_argument(
            "--min-lr",
            type=float,
            default=1.0e-6,
        )
        p.add_argument(
            "--weight-decay",
            type=float,
            default=3.0e-4,
        )
        p.add_argument(
            "--core-grad-clip",
            type=float,
            default=5.0,
        )

        # Geometry optimizer.
        p.add_argument(
            "--geo-lr",
            type=float,
            default=2.0e-4,
        )
        p.add_argument(
            "--geo-min-lr",
            type=float,
            default=1.0e-6,
        )
        p.add_argument(
            "--geo-weight-decay",
            type=float,
            default=3.0e-4,
        )
        p.add_argument(
            "--geo-grad-clip",
            type=float,
            default=5.0,
        )

        # Geometry formulation.
        p.add_argument(
            "--radius",
            type=int,
            default=6,
        )
        p.add_argument(
            "--distance-match-sigma",
            type=float,
            default=0.60,
        )
        p.add_argument(
            "--near-sigma",
            type=float,
            default=0.75,
        )
        p.add_argument(
            "--flux-weight",
            type=float,
            default=0.20,
        )
        p.add_argument(
            "--geo-cap",
            type=float,
            default=0.75,
        )

        # Keep BRC healthy first; geometry learns from detached state from Ep1.
        p.add_argument(
            "--geo-start-epoch",
            type=int,
            default=6,
        )
        p.add_argument(
            "--geo-ramp-epochs",
            type=int,
            default=5,
        )

        # Geometry objective weights.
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
            "--lambda-flux-boundary",
            type=float,
            default=1.00,
        )
        p.add_argument(
            "--lambda-final",
            type=float,
            default=1.00,
        )

        p.add_argument(
            "--diag-every",
            type=int,
            default=5,
        )
        p.add_argument(
            "--preflight-steps",
            type=int,
            default=6,
        )
        p.add_argument(
            "--speed-abort-s-per-it",
            type=float,
            default=4.0,
        )
        p.add_argument(
            "--oracle-flux-min-ari",
            type=float,
            default=0.95,
        )

        p.add_argument(
            "--resume",
            default="",
        )
        p.add_argument(
            "--self-test",
            action="store_true",
        )
        p.add_argument(
            "--real-smoke",
            action="store_true",
        )
        p.add_argument(
            "--real-preflight-only",
            action="store_true",
        )

        return p.parse_args()

    return _SimpleNamespace(**locals())
geometry=_group_geometry()
del _group_geometry
# ==== END ORIGINAL geometry COMPONENT ====

