# -*- coding: utf-8 -*-
r"""
Pure U-Net baseline for the NEW350 split
========================================

Scientific purpose
------------------
This is a SINGLE-FILE, SELF-CONTAINED pure U-Net control for the current
Segment NEW350 experiment.

It is designed to match the current DRA-RAME Pair-Core run on the factors that
must stay fixed for a fair comparison:

- same dataset root: images/ + masks/
- same fixed train / validation ID files
- same 512x512 input resolution
- same U-Net backbone:
    base channels = 32
    Conv2d + GroupNorm + GELU
    channels 32/64/128/256/512
    transposed-convolution decoder
    dropout = 0.08
- one 1x1 Boundary Head only
- BCE + Dice segmentation objective only
- AdamW, lr=2e-4, min_lr=1e-6, weight_decay=3e-4
- 3-epoch linear warmup + cosine schedule to epoch 60
- batch size 3
- seed 3407
- AMP optional
- activation checkpointing optional
- fixed threshold = 0.45
- Boundary ARI:
    threshold -> 3x3 closing -> invert -> 4-connected CC
    -> sklearn adjusted_rand_score

There are NO:
- BRC relation modules
- Same/Cross heads
- interface-position heads
- Pair / soft-atom modules
- DRA / RAME modules
- graph / watershed / RAG / Union-Find
- post-logit correction
- second segmentation head
- local project imports

The optional --shared_initial_state loader extracts ONLY backbone.* and
boundary_head.* tensors from the current shared initialization checkpoint.
This gives the pure U-Net the same backbone/head initialization whenever that
checkpoint contains those tensors.

Recommended full run:
    D:\anaconda\envs\unet0\python.exe ^
      D:\MTLUnet\train_unet_pure_new296_standalone.py ^
      --stage full ^
      --data_root D:\MTLUnet ^
      --fixed_train_ids_path D:\MTLUnet\fixed_train_ids_280_new350.txt ^
      --fixed_val_ids_path D:\MTLUnet\fixed_val_ids_70_new350.txt ^
      --shared_initial_state D:\MTLUnet\brc_sair_shared_init_seed3407.pth ^
      --epochs 60 ^
      --schedule_epochs 60 ^
      --warmup_epochs 3 ^
      --batch_size 3 ^
      --num_workers 0 ^
      --seed 3407 ^
      --lr 2e-4 ^
      --min_lr 1e-6 ^
      --weight_decay 3e-4 ^
      --grad_clip_norm 5.0 ^
      --primary_threshold 0.45 ^
      --activation_checkpointing ^
      --amp ^
      --output_dir D:\MTLUnet\unet_pure_new296_full_runs
"""

from __future__ import annotations

import argparse
import ast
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
from skimage.morphology import closing, footprint_rectangle
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from torch.utils.data import DataLoader, Dataset, Subset

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable: Iterable[Any], **_: Any) -> Iterable[Any]:
        return iterable


# =============================================================================
# Standalone / reproducibility
# =============================================================================

ALLOWED_TOP_LEVEL_IMPORTS = {
    "__future__", "argparse", "ast", "csv", "hashlib", "json", "math", "os",
    "platform", "random", "shutil", "sys", "time", "datetime", "pathlib",
    "typing", "cv2", "numpy", "torch", "scipy", "sklearn", "skimage", "tqdm",
}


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
            if top not in ALLOWED_TOP_LEVEL_IMPORTS:
                bad.append(name)
    bad = sorted(set(bad))
    if bad:
        raise RuntimeError("Standalone audit failed: " + ", ".join(bad))
    return bad


def source_sha256(path: Optional[str] = None) -> str:
    source = Path(path or __file__).resolve()
    return hashlib.sha256(source.read_bytes()).hexdigest()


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


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def ids_hash(values: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def tensor_state_sha256(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        arr = tensor.detach().cpu().contiguous().numpy()
        digest.update(str(arr.dtype).encode("ascii"))
        digest.update(str(tuple(arr.shape)).encode("ascii"))
        digest.update(arr.tobytes(order="C"))
    return digest.hexdigest()


def require_finite(name: str, tensor: torch.Tensor) -> None:
    if not bool(torch.isfinite(tensor).all()):
        raise FloatingPointError(f"Non-finite tensor: {name}")


# =============================================================================
# Exact current project metrics
# =============================================================================

FOUR_CONNECTED = np.asarray(
    [[0, 1, 0],
     [1, 1, 1],
     [0, 1, 0]],
    dtype=np.uint8,
)


def binary_dice(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)
    inter = float(np.logical_and(prediction, target).sum())
    return float(
        (2.0 * inter + 1.0)
        / (float(prediction.sum()) + float(target.sum()) + 1.0)
    )


def binary_iou(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)
    inter = float(np.logical_and(prediction, target).sum())
    union = float(np.logical_or(prediction, target).sum())
    return float((inter + 1.0) / (union + 1.0))


def binary_miou(prediction: np.ndarray, target: np.ndarray) -> float:
    fg = binary_iou(prediction, target)
    bg = binary_iou(~np.asarray(prediction, dtype=bool), ~np.asarray(target, dtype=bool))
    return float(0.5 * (fg + bg))


def boundary_ari(
    prediction: np.ndarray,
    target: np.ndarray,
    apply_closing: bool = True,
) -> float:
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)

    if apply_closing:
        prediction = closing(prediction, footprint_rectangle((3, 3)))

    pred_labels, _ = ndi.label(~prediction, structure=FOUR_CONNECTED)
    gt_labels, _ = ndi.label(~target, structure=FOUR_CONNECTED)

    return float(
        adjusted_rand_score(
            gt_labels.reshape(-1),
            pred_labels.reshape(-1),
        )
    )


def harmonic3(a: float, b: float, c: float) -> float:
    if min(float(a), float(b), float(c)) <= 0.0:
        return 0.0
    eps = 1.0e-12
    return float(
        3.0 / (
            1.0 / (float(a) + eps)
            + 1.0 / (float(b) + eps)
            + 1.0 / (float(c) + eps)
        )
    )


# =============================================================================
# Dataset
# =============================================================================

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def find_file_without_ext(folder: str, name: str) -> Optional[str]:
    for extension in IMAGE_EXTENSIONS:
        path = os.path.join(folder, name + extension)
        if os.path.isfile(path):
            return path
    return None


class S3MetallographyDataset(Dataset):
    def __init__(
        self,
        root: str,
        augment: bool,
        target_size: Tuple[int, int] = (512, 512),
    ) -> None:
        self.root = str(root)
        self.img_dir = os.path.join(self.root, "images")
        self.mask_dir = os.path.join(self.root, "masks")
        self.augment = bool(augment)
        self.target_size = tuple(int(v) for v in target_size)

        if not os.path.isdir(self.img_dir) or not os.path.isdir(self.mask_dir):
            raise RuntimeError(f"Expected images/ and masks/ under {self.root}")

        names: List[str] = []
        for filename in os.listdir(self.img_dir):
            stem, ext = os.path.splitext(filename)
            if ext.lower() in IMAGE_EXTENSIONS:
                if find_file_without_ext(self.mask_dir, stem) is not None:
                    names.append(stem)

        self.names = sorted(set(names))
        if not self.names:
            raise RuntimeError("No paired images/masks found")

    def __len__(self) -> int:
        return len(self.names)

    def _load(self, name: str) -> Tuple[np.ndarray, np.ndarray]:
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
        return image, mask

    @staticmethod
    def _augment(
        image: np.ndarray,
        mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if np.random.rand() < 0.5:
            image = np.flip(image, 0).copy()
            mask = np.flip(mask, 0).copy()

        if np.random.rand() < 0.5:
            image = np.flip(image, 1).copy()
            mask = np.flip(mask, 1).copy()

        if np.random.rand() < 0.5:
            k = int(np.random.randint(0, 4))
            if k:
                image = np.rot90(image, k, axes=(0, 1)).copy()
                mask = np.rot90(mask, k, axes=(0, 1)).copy()

        return image, mask

    def __getitem__(self, index: int) -> Dict[str, Any]:
        name = self.names[int(index)]
        image, mask = self._load(name)

        if self.augment:
            image, mask = self._augment(image, mask)

        return {
            "image": torch.from_numpy(image.transpose(2, 0, 1)).float(),
            "mask": torch.from_numpy(mask[None]).float(),
            "id": name,
        }


def collate_fn(batch: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    return {
        "image": torch.stack([item["image"] for item in batch]),
        "mask": torch.stack([item["mask"] for item in batch]),
        "id": [str(item["id"]) for item in batch],
    }


def read_ids(path: str) -> List[str]:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    values = [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    if len(values) != len(set(values)):
        raise RuntimeError(f"Duplicate IDs in {path}")

    return values


def make_fixed_split(
    train_base: S3MetallographyDataset,
    val_base: S3MetallographyDataset,
    train_ids_path: str,
    val_ids_path: str,
    stage: str,
    run_dir: str,
) -> Tuple[Subset, Subset, List[str], List[str]]:

    train_ids_all = read_ids(train_ids_path)
    val_ids_all = read_ids(val_ids_path)

    all_names = set(train_base.names)
    requested = set(train_ids_all) | set(val_ids_all)

    missing = sorted(requested - all_names)
    if missing:
        raise RuntimeError(f"IDs absent from dataset: {missing[:8]}")

    overlap = sorted(set(train_ids_all) & set(val_ids_all))
    if overlap:
        raise RuntimeError(f"Train/Val overlap: {overlap[:8]}")

    if stage == "smoke":
        train_ids = train_ids_all[:16]
        val_ids = val_ids_all[:8]
    else:
        train_ids = list(train_ids_all)
        val_ids = list(val_ids_all)

    train_lookup = {name: i for i, name in enumerate(train_base.names)}
    val_lookup = {name: i for i, name in enumerate(val_base.names)}

    train_set = Subset(
        train_base,
        [train_lookup[name] for name in train_ids],
    )
    val_set = Subset(
        val_base,
        [val_lookup[name] for name in val_ids],
    )

    Path(run_dir, "train_ids.txt").write_text(
        "\n".join(train_ids) + "\n",
        encoding="utf-8",
    )
    Path(run_dir, "val_ids.txt").write_text(
        "\n".join(val_ids) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "train_count": len(train_ids),
        "val_count": len(val_ids),
        "train_sha256": ids_hash(train_ids),
        "val_sha256": ids_hash(val_ids),
    }
    Path(run_dir, "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        f"Fixed split | Train={len(train_ids)} "
        f"SHA256={ids_hash(train_ids)[:16]}... | "
        f"Val={len(val_ids)} "
        f"SHA256={ids_hash(val_ids)[:16]}..."
    )

    return train_set, val_set, train_ids, val_ids


# =============================================================================
# Exact current U-Net backbone
# =============================================================================


def valid_groups(channels: int, preferred: int = 8) -> int:
    groups = min(int(preferred), int(channels))
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return max(groups, 1)


class ConvGNAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        layers: List[nn.Module] = [
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                bias=False,
            ),
            nn.GroupNorm(valid_groups(out_ch), out_ch),
            nn.GELU(),
        ]

        if float(dropout) > 0.0:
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


def checkpoint_module(
    module: nn.Module,
    x: torch.Tensor,
    enabled: bool,
) -> torch.Tensor:
    if bool(enabled) and module.training and x.requires_grad:
        return torch_checkpoint(module, x, use_reentrant=False)
    return module(x)


class UNetFeatureBackbone(nn.Module):
    def __init__(
        self,
        in_ch: int = 3,
        base_ch: int = 32,
        dropout: float = 0.08,
        activation_checkpointing: bool = False,
    ) -> None:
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
            up = F.interpolate(
                up,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        return torch.cat([up, skip], dim=1)

    def _run(self, module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return checkpoint_module(
            module,
            x,
            self.activation_checkpointing,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self._run(self.enc1, x)
        e2 = self._run(self.enc2, self.pool(e1))
        e3 = self._run(self.enc3, self.pool(e2))
        e4 = self._run(self.enc4, self.pool(e3))

        bottleneck = self._run(
            self.bottleneck,
            self.pool(e4),
        )

        d4 = self._run(
            self.dec4,
            self._cat(self.up4(bottleneck), e4),
        )
        d3 = self._run(
            self.dec3,
            self._cat(self.up3(d4), e3),
        )
        d2 = self._run(
            self.dec2,
            self._cat(self.up2(d3), e2),
        )
        d1 = self._run(
            self.dec1,
            self._cat(self.up1(d2), e1),
        )

        return d1


class PureUNet(nn.Module):
    def __init__(
        self,
        in_ch: int = 3,
        base_ch: int = 32,
        dropout: float = 0.08,
        activation_checkpointing: bool = False,
    ) -> None:
        super().__init__()

        self.backbone = UNetFeatureBackbone(
            in_ch=in_ch,
            base_ch=base_ch,
            dropout=dropout,
            activation_checkpointing=activation_checkpointing,
        )

        self.boundary_head = nn.Conv2d(
            self.backbone.out_channels,
            1,
            1,
        )
        nn.init.zeros_(self.boundary_head.bias)

    def forward(self, image: torch.Tensor) -> Dict[str, torch.Tensor]:
        feature = self.backbone(image)
        logits = torch.clamp(
            self.boundary_head(feature),
            -16.0,
            16.0,
        )
        require_finite("seg_logits", logits)
        return {
            "seg_logits": logits,
            "feature": feature,
        }


# =============================================================================
# Shared initialization loader
# =============================================================================


def torch_load_compat(path: str) -> Any:
    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        return torch.load(
            path,
            map_location="cpu",
        )


def extract_state_dict(payload: Any) -> Mapping[str, torch.Tensor]:
    if isinstance(payload, Mapping):
        for key in (
            "model_state_dict",
            "model",
            "model_state",
            "state_dict",
        ):
            value = payload.get(key)
            if isinstance(value, Mapping):
                return value

        if payload and all(torch.is_tensor(v) for v in payload.values()):
            return payload  # type: ignore[return-value]

    raise RuntimeError("Could not locate model state dict in checkpoint")


def load_shared_initialization(
    model: PureUNet,
    path: str,
) -> Dict[str, Any]:
    if not path:
        return {
            "used": False,
            "loaded": 0,
            "total": len(model.state_dict()),
        }

    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    payload = torch_load_compat(path)
    raw_state = extract_state_dict(payload)

    state: Dict[str, torch.Tensor] = {}
    for key, value in raw_state.items():
        clean = str(key)
        if clean.startswith("module."):
            clean = clean[len("module."):]
        state[clean] = value

    current = model.state_dict()
    loaded: Dict[str, torch.Tensor] = {}
    source_key_for_target: Dict[str, str] = {}

    for target_key, target_value in current.items():
        candidates: List[Tuple[str, torch.Tensor]] = []

        direct_candidates = (
            target_key,
            "model." + target_key,
            "brc." + target_key,
            "core." + target_key,
        )

        for candidate in direct_candidates:
            if candidate in state:
                value = state[candidate]
                if tuple(value.shape) == tuple(target_value.shape):
                    candidates.append((candidate, value))

        if not candidates:
            suffix = "." + target_key
            for source_key, value in state.items():
                if source_key.endswith(suffix):
                    if tuple(value.shape) == tuple(target_value.shape):
                        candidates.append((source_key, value))

        # Deduplicate candidate keys.
        unique: Dict[str, torch.Tensor] = {}
        for source_key, value in candidates:
            unique[source_key] = value

        candidates = list(unique.items())

        if len(candidates) == 1:
            source_key, value = candidates[0]
            loaded[target_key] = value
            source_key_for_target[target_key] = source_key
        elif len(candidates) > 1:
            raise RuntimeError(
                f"Ambiguous shared-init tensor for {target_key}: "
                f"{[key for key, _ in candidates]}"
            )

    missing = sorted(set(current.keys()) - set(loaded.keys()))
    if missing:
        raise RuntimeError(
            "Shared initialization does not contain the complete pure U-Net "
            "backbone + boundary head. Missing examples: "
            + ", ".join(missing[:10])
        )

    model.load_state_dict(loaded, strict=True)

    info = {
        "used": True,
        "path": str(path),
        "checkpoint_epoch": (
            int(payload.get("epoch", -1))
            if isinstance(payload, Mapping)
            else -1
        ),
        "loaded": len(loaded),
        "total": len(current),
        "model_sha256_after_load": tensor_state_sha256(model),
        "source_mapping": source_key_for_target,
    }

    return info


# =============================================================================
# Loss / LR
# =============================================================================


def dice_loss_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1.0,
) -> torch.Tensor:
    probability = torch.sigmoid(logits.float())
    target = target.float()

    inter = (probability * target).sum()

    return 1.0 - (
        2.0 * inter + eps
    ) / (
        probability.sum() + target.sum() + eps
    )


def segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(
        logits.float(),
        target.float(),
    )
    dice = dice_loss_logits(
        logits,
        target,
    )
    loss = bce + dice
    require_finite("segmentation_loss", loss)
    return loss


def cosine_lr(
    start_lr: float,
    min_lr: float,
    t: int,
    total: int,
) -> float:
    total = max(int(total), 1)
    t = min(max(int(t), 0), total)

    return float(
        min_lr
        + 0.5 * (start_lr - min_lr)
        * (1.0 + math.cos(math.pi * t / total))
    )


def lr_for_epoch(
    epoch: int,
    base_lr: float,
    min_lr: float,
    warmup_epochs: int,
    schedule_epochs: int,
) -> float:
    epoch = int(epoch)

    if epoch <= int(warmup_epochs):
        return float(base_lr) * float(epoch) / float(max(warmup_epochs, 1))

    cosine_total = max(
        int(schedule_epochs) - int(warmup_epochs),
        1,
    )
    cosine_t = epoch - int(warmup_epochs)

    return cosine_lr(
        float(base_lr),
        float(min_lr),
        cosine_t,
        cosine_total,
    )


def set_optimizer_lr(
    optimizer: torch.optim.Optimizer,
    lr: float,
) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(lr)


# =============================================================================
# Train / eval
# =============================================================================


def make_grad_scaler(
    amp_enabled: bool,
) -> Any:
    try:
        return torch.amp.GradScaler(
            "cuda",
            enabled=amp_enabled,
        )
    except TypeError:
        return torch.cuda.amp.GradScaler(
            enabled=amp_enabled,
        )


def train_one_epoch(
    model: PureUNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
    amp_enabled: bool,
    grad_clip_norm: float,
    epoch: int,
    epochs: int,
) -> Dict[str, float]:
    model.train()

    loss_sum = 0.0
    bce_sum = 0.0
    dice_loss_sum = 0.0
    steps = 0

    progress = tqdm(
        loader,
        desc=f"U-Net Ep {epoch:02d}",
        leave=False,
    )

    for batch in progress:
        image = batch["image"].to(
            device,
            non_blocking=True,
        )
        mask = batch["mask"].to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            enabled=amp_enabled,
        ):
            output = model(image)
            logits = output["seg_logits"]
            bce = F.binary_cross_entropy_with_logits(
                logits.float(),
                mask.float(),
            )
            dloss = dice_loss_logits(
                logits,
                mask,
            )
            loss = bce + dloss

        require_finite("train_loss", loss)

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=float(grad_clip_norm),
        )

        scaler.step(optimizer)
        scaler.update()

        loss_sum += float(loss.detach().cpu())
        bce_sum += float(bce.detach().cpu())
        dice_loss_sum += float(dloss.detach().cpu())
        steps += 1

        progress.set_postfix(
            Loss=f"{loss_sum / max(steps, 1):.4f}",
            BCE=f"{bce_sum / max(steps, 1):.4f}",
            DiceL=f"{dice_loss_sum / max(steps, 1):.4f}",
        )

    return {
        "Loss": loss_sum / max(steps, 1),
        "BCE": bce_sum / max(steps, 1),
        "DiceLoss": dice_loss_sum / max(steps, 1),
    }


@torch.no_grad()
def evaluate(
    model: PureUNet,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    threshold: float,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    model.eval()

    rows: List[Dict[str, Any]] = []

    intersection = 0.0
    prediction_sum = 0.0
    target_sum = 0.0

    for batch in tqdm(
        loader,
        desc="Val",
        leave=False,
    ):
        image = batch["image"].to(
            device,
            non_blocking=True,
        )
        mask = batch["mask"].to(
            device,
            non_blocking=True,
        )

        with torch.autocast(
            device_type=device.type,
            enabled=amp_enabled,
        ):
            output = model(image)

        probability = torch.sigmoid(
            output["seg_logits"].float()
        )

        prediction = probability >= float(threshold)
        target = mask >= 0.5

        intersection += float(
            (prediction & target).sum().cpu()
        )
        prediction_sum += float(
            prediction.sum().cpu()
        )
        target_sum += float(
            target.sum().cpu()
        )

        for index, sample_id in enumerate(batch["id"]):
            pred_np = prediction[index, 0].cpu().numpy()
            target_np = target[index, 0].cpu().numpy()

            rows.append({
                "ID": str(sample_id),
                "MacroDice": binary_dice(
                    pred_np,
                    target_np,
                ),
                "IoU": binary_iou(
                    pred_np,
                    target_np,
                ),
                "mIoU": binary_miou(
                    pred_np,
                    target_np,
                ),
                "BoundaryARI": boundary_ari(
                    pred_np,
                    target_np,
                    apply_closing=True,
                ),
            })

    macro_dice = float(
        np.mean([row["MacroDice"] for row in rows])
    )
    mean_iou = float(
        np.mean([row["IoU"] for row in rows])
    )
    mean_miou = float(
        np.mean([row["mIoU"] for row in rows])
    )
    boundary_ari_value = float(
        np.mean([row["BoundaryARI"] for row in rows])
    )

    micro_dice = float(
        (2.0 * intersection + 1.0)
        / (prediction_sum + target_sum + 1.0)
    )

    score = harmonic3(
        macro_dice,
        micro_dice,
        boundary_ari_value,
    )

    metrics = {
        "MacroDice": macro_dice,
        "MicroDice": micro_dice,
        "IoU": mean_iou,
        "mIoU": mean_miou,
        "BoundaryARI": boundary_ari_value,
        "BoundaryScore": score,
        "Threshold": float(threshold),
    }

    return metrics, rows


def write_rows_csv(
    path: str,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    if not rows:
        return

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def append_history_csv(
    path: str,
    row: Mapping[str, Any],
) -> None:
    exists = os.path.isfile(path)

    with open(
        path,
        "a",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(row.keys()),
        )
        if not exists:
            writer.writeheader()
        writer.writerow(dict(row))


def save_checkpoint(
    path: str,
    model: PureUNet,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    epoch: int,
    metrics: Mapping[str, Any],
    args: argparse.Namespace,
) -> None:
    torch.save(
        {
            "epoch": int(epoch),
            "model_state_dict": model.state_dict(),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "metrics": dict(metrics),
            "args": vars(args).copy(),
            "architecture": (
                "Pure U-Net | base=32 | GN+GELU | dropout=0.08 | "
                "one Boundary Head"
            ),
            "loss": "BCE + Dice",
            "boundary_ari_protocol": (
                "threshold=0.45 -> 3x3 closing -> invert -> "
                "4-connected CC -> adjusted_rand_score"
            ),
            "StandaloneSource": True,
            "LocalProjectImports": [],
        },
        path,
    )


# =============================================================================
# Self-test
# =============================================================================


def run_self_test(
    activation_checkpointing: bool = False,
) -> None:
    validate_standalone_source()

    model = PureUNet(
        in_ch=3,
        base_ch=32,
        dropout=0.08,
        activation_checkpointing=activation_checkpointing,
    )

    model.eval()

    with torch.no_grad():
        x = torch.randn(1, 3, 128, 128)
        out = model(x)["seg_logits"]

    if tuple(out.shape) != (1, 1, 128, 128):
        raise RuntimeError(
            f"Unexpected output shape: {tuple(out.shape)}"
        )

    head_count = sum(
        1
        for name, module in model.named_modules()
        if isinstance(module, nn.Conv2d)
        and module.out_channels == 1
        and name == "boundary_head"
    )

    if head_count != 1:
        raise RuntimeError(
            f"Expected exactly one Boundary Head, got {head_count}"
        )

    if not bool(torch.isfinite(out).all()):
        raise RuntimeError("Self-test produced non-finite output")

    params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(
        "[PURE-UNET self-test] PASS | "
        f"Params={params:,} | "
        "OneBoundaryHead=True | "
        "BCE+DiceOnly=True | "
        "NoRelation=True | NoPair=True | NoDRA=True | "
        "NoHardPartitionInference=True | "
        "NoPostLogitCorrection=True | "
        "StandaloneSource=True | LocalProjectImports=[]"
    )


# =============================================================================
# CLI / main
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pure U-Net NEW350 standalone baseline",
    )

    parser.add_argument(
        "--stage",
        choices=("smoke", "full"),
        default="full",
    )

    parser.add_argument(
        "--data_root",
        type=str,
        default=r"D:\MTLUnet",
    )

    parser.add_argument(
        "--fixed_train_ids_path",
        type=str,
        default=r"D:\MTLUnet\fixed_train_ids_280_new350.txt",
    )

    parser.add_argument(
        "--fixed_val_ids_path",
        type=str,
        default=r"D:\MTLUnet\fixed_val_ids_70_new350.txt",
    )

    parser.add_argument(
        "--shared_initial_state",
        type=str,
        default="",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=r"D:\MTLUnet\unet_pure_new296_full_runs",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=60,
    )

    parser.add_argument(
        "--schedule_epochs",
        type=int,
        default=60,
    )

    parser.add_argument(
        "--warmup_epochs",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=3407,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=2.0e-4,
    )

    parser.add_argument(
        "--min_lr",
        type=float,
        default=1.0e-6,
    )

    parser.add_argument(
        "--weight_decay",
        type=float,
        default=3.0e-4,
    )

    parser.add_argument(
        "--grad_clip_norm",
        type=float,
        default=5.0,
    )

    parser.add_argument(
        "--primary_threshold",
        type=float,
        default=0.45,
    )

    parser.add_argument(
        "--activation_checkpointing",
        action="store_true",
    )

    parser.add_argument(
        "--amp",
        action="store_true",
    )

    parser.add_argument(
        "--no_amp",
        action="store_true",
    )

    parser.add_argument(
        "--self_test_only",
        action="store_true",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    run_self_test(
        activation_checkpointing=bool(args.activation_checkpointing),
    )

    if args.self_test_only:
        return

    if int(args.epochs) <= 0:
        raise ValueError("--epochs must be positive")

    if int(args.schedule_epochs) <= 0:
        raise ValueError("--schedule_epochs must be positive")

    if int(args.warmup_epochs) < 0:
        raise ValueError("--warmup_epochs must be >= 0")

    set_all_seeds(
        int(args.seed)
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    amp_enabled = bool(
        (args.amp or not args.no_amp)
        and device.type == "cuda"
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    run_dir = os.path.join(
        str(args.output_dir),
        f"run_pure_unet_{args.stage}_{timestamp}",
    )
    os.makedirs(
        run_dir,
        exist_ok=True,
    )

    snapshot_source(
        run_dir
    )

    train_base = S3MetallographyDataset(
        root=str(args.data_root),
        augment=True,
        target_size=(512, 512),
    )

    val_base = S3MetallographyDataset(
        root=str(args.data_root),
        augment=False,
        target_size=(512, 512),
    )

    train_set, val_set, train_ids, val_ids = make_fixed_split(
        train_base=train_base,
        val_base=val_base,
        train_ids_path=str(args.fixed_train_ids_path),
        val_ids_path=str(args.fixed_val_ids_path),
        stage=str(args.stage),
        run_dir=run_dir,
    )

    train_generator = torch.Generator()
    train_generator.manual_seed(
        int(args.seed)
    )

    train_loader = DataLoader(
        train_set,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=int(args.num_workers),
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        collate_fn=collate_fn,
        worker_init_fn=seed_worker if int(args.num_workers) > 0 else None,
        generator=train_generator,
    )

    val_loader = DataLoader(
        val_set,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        collate_fn=collate_fn,
        worker_init_fn=seed_worker if int(args.num_workers) > 0 else None,
    )

    model = PureUNet(
        in_ch=3,
        base_ch=32,
        dropout=0.08,
        activation_checkpointing=bool(args.activation_checkpointing),
    )

    initial_info = load_shared_initialization(
        model,
        str(args.shared_initial_state),
    )

    initial_sha = tensor_state_sha256(
        model
    )

    model = model.to(
        device
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )

    scaler = make_grad_scaler(
        amp_enabled
    )

    config_payload = {
        **vars(args),
        "device": str(device),
        "amp_enabled": bool(amp_enabled),
        "train_count": len(train_ids),
        "val_count": len(val_ids),
        "train_sha256": ids_hash(train_ids),
        "val_sha256": ids_hash(val_ids),
        "initial_model_sha256": initial_sha,
        "shared_initialization": initial_info,
        "architecture": {
            "base_channels": 32,
            "dropout": 0.08,
            "normalization": "GroupNorm",
            "activation": "GELU",
            "encoder_channels": [32, 64, 128, 256],
            "bottleneck_channels": 512,
            "decoder_channels": [256, 128, 64, 32],
            "head": "Conv2d(32,1,1)",
        },
        "loss": "BCE + Dice",
        "boundary_ari_protocol": {
            "threshold": float(args.primary_threshold),
            "closing": "3x3",
            "invert_boundary": True,
            "connectivity": 4,
            "metric": "sklearn.metrics.adjusted_rand_score",
        },
    }

    Path(
        run_dir,
        "config.json",
    ).write_text(
        json.dumps(
            config_payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    total_params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("=" * 132)
    print("PURE U-NET BASELINE | NEW350 | SAME CURRENT BOUNDARY-ARI PROTOCOL")
    print(
        f"Device / AMP / AC          : "
        f"{device} / {amp_enabled} / {bool(args.activation_checkpointing)}"
    )
    print(
        f"Train / Val                : "
        f"{len(train_ids)} / {len(val_ids)}"
    )
    print(
        f"Split hashes               : "
        f"{ids_hash(train_ids)[:16]}... / {ids_hash(val_ids)[:16]}..."
    )
    print(
        f"Parameters                 : "
        f"{total_params:,}"
    )
    print(
        f"Initialization             : "
        f"seed={args.seed} | SHA256={initial_sha}"
    )
    print(
        f"Shared init used           : "
        f"{bool(initial_info.get('used', False))}"
    )
    if bool(initial_info.get("used", False)):
        print(
            f"Shared init tensors        : "
            f"{initial_info.get('loaded')}/{initial_info.get('total')}"
        )
    print(
        "Architecture               : "
        "Pure U-Net | base32 | GN+GELU | one Boundary Head"
    )
    print(
        "Loss                       : "
        "BCE + Dice only"
    )
    print(
        f"Boundary ARI               : "
        f"thr={float(args.primary_threshold):.2f} | "
        "closing=3x3 | inverse | CC=4 | adjusted_rand_score"
    )
    print(
        "Inference                  : "
        "image -> U-Net -> one Boundary logit map"
    )
    print(
        "Excluded                   : "
        "BRC / relation / position / Pair / DRA / RAME / post-processing correction"
    )
    print(
        f"Output                     : "
        f"{run_dir}"
    )
    print("=" * 132)

    history_path = os.path.join(
        run_dir,
        "history.csv",
    )

    best_ari = -float("inf")
    best_score = -float("inf")
    best_ari_epoch = -1
    best_score_epoch = -1

    history: List[Dict[str, Any]] = []

    for epoch in range(
        1,
        int(args.epochs) + 1,
    ):
        epoch_start = time.time()

        lr = lr_for_epoch(
            epoch=epoch,
            base_lr=float(args.lr),
            min_lr=float(args.min_lr),
            warmup_epochs=int(args.warmup_epochs),
            schedule_epochs=int(args.schedule_epochs),
        )

        set_optimizer_lr(
            optimizer,
            lr,
        )

        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            amp_enabled=amp_enabled,
            grad_clip_norm=float(args.grad_clip_norm),
            epoch=epoch,
            epochs=int(args.epochs),
        )

        val_metrics, per_image_rows = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            amp_enabled=amp_enabled,
            threshold=float(args.primary_threshold),
        )

        elapsed = time.time() - epoch_start

        row = {
            "Epoch": int(epoch),
            "LR": float(lr),
            "TrainLoss": float(train_metrics["Loss"]),
            "TrainBCE": float(train_metrics["BCE"]),
            "TrainDiceLoss": float(train_metrics["DiceLoss"]),
            **{
                key: float(value)
                for key, value in val_metrics.items()
            },
            "Seconds": float(elapsed),
        }

        append_history_csv(
            history_path,
            row,
        )
        history.append(
            dict(row)
        )

        save_checkpoint(
            os.path.join(
                run_dir,
                "last_model.pth",
            ),
            model,
            optimizer,
            scaler,
            epoch,
            val_metrics,
            args,
        )

        if float(val_metrics["BoundaryARI"]) > best_ari:
            best_ari = float(
                val_metrics["BoundaryARI"]
            )
            best_ari_epoch = int(epoch)

            save_checkpoint(
                os.path.join(
                    run_dir,
                    "best_boundary_ari_model.pth",
                ),
                model,
                optimizer,
                scaler,
                epoch,
                val_metrics,
                args,
            )

            write_rows_csv(
                os.path.join(
                    run_dir,
                    "best_boundary_ari_per_image.csv",
                ),
                per_image_rows,
            )

        if float(val_metrics["BoundaryScore"]) > best_score:
            best_score = float(
                val_metrics["BoundaryScore"]
            )
            best_score_epoch = int(epoch)

            save_checkpoint(
                os.path.join(
                    run_dir,
                    "best_score_model.pth",
                ),
                model,
                optimizer,
                scaler,
                epoch,
                val_metrics,
                args,
            )

            write_rows_csv(
                os.path.join(
                    run_dir,
                    "best_score_per_image.csv",
                ),
                per_image_rows,
            )

        print(
            f"Ep {epoch:02d}/{int(args.epochs)} | "
            f"lr={lr:.2e} | "
            f"TrainLoss={train_metrics['Loss']:.4f} | "
            f"M/Mi/A/S="
            f"{val_metrics['MacroDice']:.4f}/"
            f"{val_metrics['MicroDice']:.4f}/"
            f"{val_metrics['BoundaryARI']:.4f}/"
            f"{val_metrics['BoundaryScore']:.4f} | "
            f"IoU/mIoU="
            f"{val_metrics['IoU']:.4f}/"
            f"{val_metrics['mIoU']:.4f} | "
            f"BestARI={best_ari:.4f}@Ep{best_ari_epoch} | "
            f"BestScore={best_score:.4f}@Ep{best_score_epoch} | "
            f"Time={elapsed:.1f}s"
        )

    Path(
        run_dir,
        "history.json",
    ).write_text(
        json.dumps(
            history,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = {
        "best_boundary_ari": float(best_ari),
        "best_boundary_ari_epoch": int(best_ari_epoch),
        "best_boundary_score": float(best_score),
        "best_boundary_score_epoch": int(best_score_epoch),
        "train_count": len(train_ids),
        "val_count": len(val_ids),
        "train_sha256": ids_hash(train_ids),
        "val_sha256": ids_hash(val_ids),
        "initial_model_sha256": initial_sha,
        "run_dir": run_dir,
    }

    Path(
        run_dir,
        "summary.json",
    ).write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=" * 132)
    print(
        f"TRAINING COMPLETE | "
        f"BestScore={best_score:.6f}@Ep{best_score_epoch} | "
        f"BestARI={best_ari:.6f}@Ep{best_ari_epoch}"
    )
    print(
        f"Run directory: {run_dir}"
    )
    print("=" * 132)


