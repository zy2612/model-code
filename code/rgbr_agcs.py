#!/usr/bin/env python3
# coding: utf-8
"""Unchanged scientific component bodies grouped within one local Python module.
Each section uses a lexical namespace so identical helper names cannot overwrite
the other section. No runtime external-source loading or exec is performed.
"""
from __future__ import annotations
from types import SimpleNamespace as _SimpleNamespace

# ==== BEGIN ORIGINAL rgbr COMPONENT (scientific functions unmodified) ====
def _group_rgbr():
    #!/usr/bin/env python
    # -*- coding: utf-8 -*-
    """
    BRC-GEOMETRY-PRIMARY | NEW350 | Phase-A30 of the formal Full60 schedule
    ======================================================================

    Scientific correction after the frozen fusion audit
    ----------------------------------------------------
    The previous PBDF-FLUX checkpoint showed:

      Core@0.45                 ~= 0.7861
      Geometry@0.45             ~= 0.7909
      Current residual Final    ~= 0.7875
      Core/Geometry mix optimum = lambda 1.0 (Geometry only)

    Therefore this trainer removes the bounded Core+residual Final parameterization.

    Production definition
    ---------------------
    image
      -> exact historical BRC core
      -> detached BRC fused feature / probability / relation evidence /
         relation confidence / rasterized Position vote
      -> dense direction + truncated distance
      -> local bilateral convergence / geometry Boundary score
      -> FINAL BOUNDARY LOGITS = logit(geometry Boundary score)

    There is NO additive BRC Final residual and NO selector/router.

    BRC role
    --------
    BRC is still trained normally and provides the structural representation:
      Same/Cross + Position + relation-enhanced high-resolution feature.

    Geometry role
    -------------
    The geometry branch is the final Boundary parameterization.

    Strict protection / reproducibility
    -----------------------------------
    1. BRC is loaded from the historical shared seed3407 initialization.
    2. Shared payload state_sha256 must equal the historical locked SHA.
    3. Exact BRC tensor coverage must be 124/124 and params 7,822,051.
    4. Geometry construction preserves/restores Torch RNG so adding the new module
       does not perturb the BRC-only initialization RNG stream.
    5. Every training step restores the historical reseed:
           seed + 1009*epoch + successful_step_index
       immediately AFTER the batch has been fetched, matching the trusted trainer.
    6. Geometry inputs are detached.
    7. Geometry and BRC have independent optimizers and independent AMP scalers.
    8. Geometry runs in FP32.
    9. BRC optimizer finalization uses trusted base.finalize_optimizer_step.

    Formal protocol
    ---------------
    NEW350 Train280 / Val70
    Train AugON / Val AugOFF
    seed=3407
    logical batch=3
    threshold=0.45
    Full60 LR schedule; Phase-A stops at epoch 30 without changing the schedule.
    Resume from last_model.pth with --run-until 60 if warranted.

    Phase-A interpretation
    ----------------------
    The run is primarily a base-model completion test, not an ablation.

    Mandatory core-health check:
      Ep1 CoreARI must reproduce the historical exact-BRC trajectory
      0.272356 within tolerance 0.003.

    Useful continuation signal at Ep30:
      Late5 Final-Core >= +0.002
      AND Late5 Final >= 0.792
      AND Core trajectory is healthy.

    Best epoch is diagnostic only.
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
    import torch.optim as optim
    from tqdm import tqdm


    VERSION = "BRC-GEOMETRY-PRIMARY-NEW350-V1-20260919"
    EXPECTED_PARENT_SHA = "3164023a5c220ed4bfaef3dfdc839bdcd4d1f93252ba3e438b39ec8919a676f5"
    EXPECTED_BASE_SHA = "00e86d7f1723cdef2ccfc61016c8ff36af17ace6d7592bbf95ba19189591f323"
    EXPECTED_SHARED_STATE_SHA = "d4785d621d70157837ad965c0909c782a5ce87a460df5f8f2de9841ebd1bd129"
    EXPECTED_BRC_PARAMS = 7_822_051
    EXPECTED_BRC_STATE_TENSORS = 124
    TRAIN_SHA = "a2d910eea8c3266e4859080acd6b6d671d14ccd3291334ab73ac06e8ac827b55"
    VAL_SHA = "7017664533f13588ab00c5600a3ab712daf7ea8f7ccff8554b66902cc582ed8b"

    HISTORICAL_CORE_EP1_ARI = 0.272356
    HISTORICAL_CORE_EP15_ARI = 0.7894
    HISTORICAL_CORE_EP20_ARI = 0.7921


    # =============================================================================
    # Utilities
    # =============================================================================

    def sha(path: str | Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()




    def seed_all(seed: int, base=None) -> None:
        random.seed(int(seed))
        np.random.seed(int(seed))
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        if base is not None and hasattr(base, "set_all_seeds"):
            base.set_all_seeds(int(seed))


    def capture_rng() -> Dict[str, Any]:
        state = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            state["torch_cuda"] = torch.cuda.get_rng_state_all()
        return state


    def restore_rng(state: Mapping[str, Any]) -> None:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch_cpu"])
        if torch.cuda.is_available() and "torch_cuda" in state:
            torch.cuda.set_rng_state_all(state["torch_cuda"])


    def tensor_state_sha(module: nn.Module) -> str:
        h = hashlib.sha256()
        for name, tensor in sorted(module.state_dict().items()):
            h.update(name.encode("utf-8"))
            a = tensor.detach().cpu().contiguous().numpy()
            h.update(str(a.dtype).encode("ascii"))
            h.update(str(tuple(a.shape)).encode("ascii"))
            h.update(a.tobytes())
        return h.hexdigest()


    def count_params(module: nn.Module) -> int:
        return int(sum(p.numel() for p in module.parameters()))


    # =============================================================================
    # Historical shared BRC initialization
    # =============================================================================

    def load_shared_brc_initial_state(
        model: nn.Module,
        path: str | Path,
    ) -> Dict[str, Any]:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(p)

        try:
            payload = torch.load(p, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(p, map_location="cpu")

        if isinstance(payload, Mapping):
            state = payload.get(
                "model_state_dict",
                payload.get("model", payload),
            )
            payload_sha = str(payload.get("state_sha256", ""))
        else:
            raise RuntimeError("Shared initial state payload is not a mapping")

        if not isinstance(state, Mapping):
            raise RuntimeError("Shared initial state has no model state")

        if payload_sha and payload_sha != EXPECTED_SHARED_STATE_SHA:
            raise RuntimeError(
                "Historical shared-state SHA mismatch\n"
                f"actual={payload_sha}\n"
                f"expect={EXPECTED_SHARED_STATE_SHA}"
            )

        target = model.brc.state_dict()
        if len(target) != EXPECTED_BRC_STATE_TENSORS:
            raise RuntimeError(
                f"BRC state tensor count drift: {len(target)} "
                f"!= {EXPECTED_BRC_STATE_TENSORS}"
            )
        if count_params(model.brc) != EXPECTED_BRC_PARAMS:
            raise RuntimeError(
                f"BRC parameter count drift: {count_params(model.brc)} "
                f"!= {EXPECTED_BRC_PARAMS}"
            )

        loaded = {}
        missing = []

        prefixes = (
            "",
            "brc.",
            "core.",
            "mother.",
            "model.",
        )

        for key, ref in target.items():
            found = None
            for prefix in prefixes:
                candidate = prefix + key
                if candidate in state:
                    value = state[candidate]
                    if tuple(value.shape) == tuple(ref.shape):
                        found = value
                        break
            if found is None:
                missing.append(key)
            else:
                loaded[key] = found

        if missing or len(loaded) != len(target):
            raise RuntimeError(
                "Historical shared init did not cover exact BRC 124/124 | "
                f"loaded={len(loaded)}/{len(target)} | missing={missing[:12]}"
            )

        model.brc.load_state_dict(loaded, strict=True)

        return {
            "path": str(p),
            "payload_state_sha": payload_sha,
            "file_sha256": sha(p),
            "loaded_tensors": len(loaded),
            "total_tensors": len(target),
            "brc_state_sha": tensor_state_sha(model.brc),
            "brc_params": count_params(model.brc),
        }


    # =============================================================================
    # Geometry-primary network
    # =============================================================================

    class GeometryPrimaryNet(nn.Module):
        def __init__(self, base, parent, cfg, args):
            super().__init__()
            self.base = base
            self.parent = parent
            self.cfg = cfg

            # BRC is constructed exactly first.
            self.brc = base.BRCNet(cfg)

            # Critical RNG contract:
            # geometry initialization must not perturb the RNG state that a
            # BRC-only run would have immediately after constructing BRCNet.
            cpu_rng = torch.get_rng_state()
            cuda_rng = (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None
            )

            self.geometry = parent.DirectionDistanceHead(
                self.brc.backbone.out_channels
            )
            self.renderer = parent.LocalBilateralFluxRenderer(
                radius=args.radius,
                pair_radii=(1, 2, 3),
                distance_match_sigma=args.distance_match_sigma,
                near_sigma=args.near_sigma,
                flux_weight=args.flux_weight,
                residual_cap=0.75,  # unused by Final; retained only by renderer API
            )

            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)

        def forward(
            self,
            image: torch.Tensor,
            mask: torch.Tensor | None = None,
            supervision=None,
            assimilation_scale: float = 1.0,
        ) -> Dict[str, Any]:
            # ---------------- exact BRC ----------------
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

            # ---------------- strict detach boundary ----------------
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

                # SCIENTIFIC CHANGE:
                # Geometry is the FINAL Boundary parameterization.
                final_logits = self.parent.score_as_logits(
                    rendered["boundary_score"].float()
                )
                final_logits = torch.clamp(
                    final_logits,
                    -16.0,
                    16.0,
                )

            return {
                "seg_logits": final_logits,
                "geometry_logits": final_logits,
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
    # Losses
    # =============================================================================

    def geometry_primary_loss(
        base,
        parent,
        out: Mapping[str, Any],
        mask: torch.Tensor,
        target: Mapping[str, torch.Tensor],
        args,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        dloss = parent.direction_loss(
            out["nx"],
            out["ny"],
            target["nx"],
            target["ny"],
            target["dir_valid"],
        )
        zloss = parent.balanced_distance_loss(
            out["dist_norm"],
            target["dist_norm"],
            target["band"],
        )
        boundary = base.segmentation_objective(
            out["seg_logits"],
            mask,
        )

        total = (
            float(args.lambda_direction) * dloss
            + float(args.lambda_distance) * zloss
            + float(args.lambda_boundary) * boundary
        )

        if not bool(torch.isfinite(total)):
            raise RuntimeError("Non-finite geometry-primary loss")

        return total, {
            "Geo": total.detach(),
            "Dir": dloss.detach(),
            "Dist": zloss.detach(),
            "Boundary": boundary.detach(),
        }


    # =============================================================================
    # Config / split
    # =============================================================================

    def build_cfg(args, base):
        cfg = base.Config()
        cfg.data_root = str(args.root)
        cfg.seed = int(args.seed)
        cfg.fixed_train_ids_path = str(
            Path(args.root) / "fixed_train_ids_280_new350.txt"
        )
        cfg.fixed_val_ids_path = str(
            Path(args.root) / "fixed_val_ids_70_new350.txt"
        )

        cfg.batch_size = int(args.batch_size)
        cfg.num_workers = 0

        cfg.epochs = 60
        cfg.refine_epochs = 0
        cfg.schedule_epochs = 60
        cfg.warmup_epochs = 3

        cfg.lr = float(args.lr)
        cfg.min_lr = float(args.min_lr)
        cfg.weight_decay = float(args.weight_decay)
        cfg.grad_clip_norm = float(args.core_grad_clip)

        cfg.primary_threshold = 0.45

        # Match the historical formal BRC invocation.
        cfg.activation_checkpointing = True
        cfg.amp = True
        cfg.amp_init_scale = 65536.0
        cfg.amp_growth_interval = 10000
        cfg.max_nonfinite_skips_per_epoch = 3

        cfg.lambda_appearance = 0.30
        cfg.lambda_relation_aux = 0.05
        cfg.lambda_position_aux = 0.05
        cfg.relation_aux_start_epoch = 1
        cfg.relation_aux_ramp_epochs = 8
        cfg.assim_start_epoch = 1
        cfg.assim_ramp_epochs = 8
        cfg.auxiliary_loss_ratio_cap = 0.35

        return cfg


    def build_split(args, base, cfg, run_dir):
        train_base = base.S3MetallographyDataset(
            cfg.data_root,
            augment=True,
        )
        val_base = base.S3MetallographyDataset(
            cfg.data_root,
            augment=False,
        )

        train_set, val_set, train_ids, val_ids = base.make_fixed_split(
            cfg,
            train_base,
            val_base,
            "full",
            str(run_dir),
        )

        th = str(base.ids_hash(train_ids))
        vh = str(base.ids_hash(val_ids))

        if len(train_set) != 280 or len(val_set) != 70:
            raise RuntimeError(
                f"NEW350 split size drift {len(train_set)}/{len(val_set)}"
            )
        if th != TRAIN_SHA:
            raise RuntimeError(f"Train split SHA mismatch: {th}")
        if vh != VAL_SHA:
            raise RuntimeError(f"Val split SHA mismatch: {vh}")

        print(
            f"Fixed split | Train=237 SHA256={th[:16]}... | "
            f"Val=59 SHA256={vh[:16]}...",
            flush=True,
        )
        return train_set, val_set, train_ids, val_ids


    # =============================================================================
    # Fast exact evaluation
    # =============================================================================

    def make_gt_partition_cache(base, loader) -> Dict[str, np.ndarray]:
        cache = {}
        for batch in loader:
            gt = batch["mask"].numpy()[:, 0] >= 0.5
            for i, name in enumerate(batch["id"]):
                lab, _ = ndi.label(
                    ~gt[i],
                    structure=base.FOUR_CONNECTED,
                )
                cache[str(name)] = lab.astype(np.int32, copy=False)
        return cache


    @torch.no_grad()
    def evaluate(
        base,
        parent,
        model,
        loader,
        device,
        cfg,
        args,
        gt_cache,
        diagnostics: bool,
    ):
        model.eval()
        amp = device.type == "cuda" and bool(cfg.amp)

        final_ari = []
        core_ari = []
        geo50_ari = []
        near_ari = []
        pure_flux_ari = []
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
                )

            pf = out["seg_logits"].float().sigmoid() >= 0.45
            pc = out["brc_logits"].float().sigmoid() >= 0.45
            pg50 = out["boundary_score"].float() >= 0.50
            gt = y >= 0.5

            if diagnostics:
                pn = out["near_score"].float() >= 0.50
                pflux = out["flux_score"].float() >= 0.50

                target_cpu = parent.direction_distance_targets_cpu(
                    batch["mask"],
                    args.radius,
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

            tp += int((pf & gt).sum().detach().cpu())
            fp += int((pf & ~gt).sum().detach().cpu())
            fn += int((~pf & gt).sum().detach().cpu())

            for i, name in enumerate(batch["id"]):
                g = gt[i, 0].cpu().numpy()
                f = pf[i, 0].cpu().numpy()
                c = pc[i, 0].cpu().numpy()
                q50 = pg50[i, 0].cpu().numpy()
                gl = gt_cache[str(name)]

                fa = parent.fast_boundary_ari(base, f, gl)
                ca = parent.fast_boundary_ari(base, c, gl)
                q50a = parent.fast_boundary_ari(base, q50, gl)

                final_ari.append(fa)
                core_ari.append(ca)
                geo50_ari.append(q50a)

                if diagnostics:
                    na = parent.fast_boundary_ari(
                        base,
                        pn[i, 0].cpu().numpy(),
                        gl,
                    )
                    pfa = parent.fast_boundary_ari(
                        base,
                        pflux[i, 0].cpu().numpy(),
                        gl,
                    )
                    near_ari.append(na)
                    pure_flux_ari.append(pfa)

                den = int(f.sum() + g.sum())
                dice.append(
                    2.0 * int((f & g).sum()) / den
                    if den else 1.0
                )

                per_image.append(
                    {
                        "id": str(name),
                        "FinalARI": float(fa),
                        "CoreARI": float(ca),
                        "FinalMinusCore": float(fa - ca),
                    }
                )

        return {
            "FinalARI": float(np.mean(final_ari)),
            "CoreARI": float(np.mean(core_ari)),
            "Use": float(np.mean(final_ari) - np.mean(core_ari)),
            "Geometry50ARI": float(np.mean(geo50_ari)),
            "NearARI": (
                float(np.mean(near_ari))
                if near_ari else float("nan")
            ),
            "PureFluxARI": (
                float(np.mean(pure_flux_ari))
                if pure_flux_ari else float("nan")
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
            "per_image": per_image,
        }


    # =============================================================================
    # Gradient and real preflight
    # =============================================================================

    def max_grad_abs(module: nn.Module) -> float:
        best = 0.0
        for p in module.parameters():
            if p.grad is None:
                continue
            g = p.grad.detach()
            finite = torch.isfinite(g)
            if bool(finite.any()):
                best = max(
                    best,
                    float(g[finite].abs().max().cpu()),
                )
        return best


    def real_smoke(args, base, parent) -> None:
        device = torch.device(args.device)
        cfg = build_cfg(args, base)

        seed_all(args.seed, base)
        model = GeometryPrimaryNet(
            base, parent, cfg, args
        )
        init_meta = load_shared_brc_initial_state(
            model,
            args.shared_initial_state,
        )
        model = model.to(device).train()

        B, H, W = 1, 64, 64
        x = torch.randn(
            B, int(cfg.img_ch), H, W,
            device=device,
        )
        y_cpu = torch.zeros(B, 1, H, W)
        y_cpu[:, :, :, 32] = 1.0
        y = y_cpu.to(device)
        sk = y.clone()

        target_cpu = parent.direction_distance_targets_cpu(
            y_cpu,
            args.radius,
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
        )

        # Final must be EXACTLY geometry logits.
        err = float(
            (
                out["seg_logits"].detach().float()
                - parent.score_as_logits(
                    out["boundary_score"].detach().float()
                ).clamp(-16.0, 16.0)
            ).abs().max().cpu()
        )
        if err != 0.0:
            raise RuntimeError(
                f"Final != geometry logits, max_abs={err}"
            )

        # Geometry loss may not touch BRC.
        for p in model.parameters():
            p.grad = None
        geo_loss, _ = geometry_primary_loss(
            base,
            parent,
            out,
            y.float(),
            target,
            args,
        )
        geo_loss.backward()
        leak = max_grad_abs(model.brc)
        geo_grad = max_grad_abs(model.geometry)

        if leak != 0.0:
            raise RuntimeError(
                f"Geometry->BRC gradient leak: {leak:.3e}"
            )
        if not (geo_grad > 0.0):
            raise RuntimeError("Geometry gradient is zero")

        # Core loss may not touch geometry.
        for p in model.parameters():
            p.grad = None
        out2 = model(
            x,
            y,
            supervision,
            assimilation_scale=1.0,
        )
        core_loss, _ = parent.exact_brc_core_loss(
            base,
            out2,
            y,
            cfg,
            1,
        )
        core_loss.backward()
        core_grad = max_grad_abs(model.brc)
        reverse_leak = max_grad_abs(model.geometry)

        if not (core_grad > 0.0):
            raise RuntimeError("Core gradient is zero")
        if reverse_leak != 0.0:
            raise RuntimeError(
                f"BRC->Geometry gradient leak: {reverse_leak:.3e}"
            )

        print(
            "[GEOMETRY-PRIMARY REAL SMOKE] PASS | "
            f"SharedInit={init_meta['loaded_tensors']}/{init_meta['total_tensors']} | "
            f"SharedStateSHA={init_meta['payload_state_sha'][:16]}... | "
            f"FinalIsGeometry=True(max_abs={err:.1e}) | "
            f"GeometryToBRCLeak={leak:.1e} | "
            f"BRCToGeometryLeak={reverse_leak:.1e} | "
            f"CoreGrad={core_grad:.2e} | GeoGrad={geo_grad:.2e}",
            flush=True,
        )


    def set_lr(optimizer, lr: float) -> None:
        for group in optimizer.param_groups:
            group["lr"] = float(lr)


    def build_optimizers(model, args):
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
        return core_opt, geo_opt


    def real_preflight(args, base, parent) -> None:
        device = torch.device(args.device)
        cfg = build_cfg(args, base)

        seed_all(args.seed, base)
        model = GeometryPrimaryNet(
            base, parent, cfg, args
        )
        init_meta = load_shared_brc_initial_state(
            model,
            args.shared_initial_state,
        )
        rng_anchor = capture_rng()

        out_dir = (
            Path(args.root)
            / "unet_brc_geometry_primary_phase30_runs"
            / ("preflight_" + time.strftime("%Y%m%d_%H%M%S"))
        )
        out_dir.mkdir(parents=True, exist_ok=False)

        train_set, val_set, _, _ = build_split(
            args, base, cfg, out_dir
        )
        model = model.to(device).train()

        core_opt, geo_opt = build_optimizers(
            model, args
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
        parent.validate_fast_ari_regression(
            base,
            val_loader,
        )

        # Restore the BRC-only RNG state after all validation setup.
        restore_rng(rng_anchor)

        loader = base.build_train_loader(
            train_set,
            cfg,
            1,
        )

        times = []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        successful_steps = 0

        for it, batch in enumerate(loader):
            if it >= int(args.preflight_steps):
                break

            # EXACT historical reseed occurs after the batch is fetched.
            step_seed = (
                int(cfg.seed)
                + 1009 * 1
                + int(successful_steps)
            )
            base.set_all_seeds(step_seed)

            t0 = time.perf_counter()

            target_cpu = parent.direction_distance_targets_cpu(
                batch["mask"],
                args.radius,
            )
            x = batch["image"].to(
                device,
                non_blocking=True,
            )
            y = batch["mask"].to(
                device,
                non_blocking=True,
            )
            sk = batch["skeleton"].to(
                device,
                non_blocking=True,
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
                    x,
                    y,
                    supervision,
                    assimilation_scale=assimilation,
                )
                core_loss, _ = parent.exact_brc_core_loss(
                    base,
                    out,
                    y,
                    cfg,
                    1,
                )

            with torch.autocast(
                device_type=device.type,
                enabled=False,
            ):
                geo_loss, _ = geometry_primary_loss(
                    base,
                    parent,
                    out,
                    y.float(),
                    target,
                    args,
                )

            core_scaler.scale(core_loss).backward()
            geo_scaler.scale(geo_loss).backward()

            core_ok = base.finalize_optimizer_step(
                core_opt,
                core_scaler,
                model.brc,
                cfg,
            )
            geo_ok, _, geo_bad = parent.finalize_geo_step(
                geo_opt,
                geo_scaler,
                model.geometry,
                args.geo_grad_clip,
            )

            if not core_ok:
                raise RuntimeError(
                    "Preflight BRC core non-finite gradient"
                )
            if not geo_ok:
                raise RuntimeError(
                    "Preflight geometry non-finite gradient: "
                    + geo_bad
                )

            successful_steps += 1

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
                f"Geometry-primary preflight too slow: {stable:.3f}s/it "
                f"> {args.speed_abort_s_per_it:.3f}"
            )

        print(
            "[GEOMETRY-PRIMARY PREFLIGHT] PASS | "
            f"SharedInit={init_meta['loaded_tensors']}/124 | "
            f"HistoricalStepReseed=True | "
            f"TrainStep={stable:.3f}s/it | Peak={peak:.2f}GB",
            flush=True,
        )


    # =============================================================================
    # Checkpoint
    # =============================================================================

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
                "rng": capture_rng(),
            },
            path,
        )


    # =============================================================================
    # Formal run
    # =============================================================================

    def run_formal(args, base, parent) -> None:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")

        cfg = build_cfg(args, base)

        # Historical initialization order:
        # seed -> exact BRC construction -> shared init.
        seed_all(args.seed, base)
        model = GeometryPrimaryNet(
            base,
            parent,
            cfg,
            args,
        )
        init_meta = load_shared_brc_initial_state(
            model,
            args.shared_initial_state,
        )
        initial_brc_sha = tensor_state_sha(
            model.brc
        )

        # RNG here is the BRC-only-equivalent RNG because geometry construction
        # restored the state after its own initialization.
        rng_anchor = capture_rng()

        if args.resume:
            run_dir = Path(args.resume).resolve().parent
            if not run_dir.is_dir():
                raise FileNotFoundError(run_dir)
        else:
            run_dir = (
                Path(args.root)
                / "unet_brc_geometry_primary_phase30_runs"
                / (
                    "geometry_primary_"
                    + time.strftime("%Y%m%d_%H%M%S")
                )
            )
            run_dir.mkdir(
                parents=True,
                exist_ok=False,
            )

        train_set, val_set, train_ids, val_ids = build_split(
            args,
            base,
            cfg,
            run_dir,
        )

        params = count_params(model)
        core_params = count_params(model.brc)
        geo_params = count_params(model.geometry)

        model = model.to(device)

        core_opt, geo_opt = build_optimizers(
            model,
            args,
        )
        core_scaler = base.make_scaler(
            device,
            cfg,
        )
        geo_scaler = base.make_scaler(
            device,
            cfg,
        )

        val_loader = base.build_val_loader(
            val_set,
            cfg,
        )
        parent.validate_fast_ari_regression(
            base,
            val_loader,
        )

        print(
            "[VAL CACHE] Build fixed Val70 GT partitions once...",
            flush=True,
        )
        gt_cache = make_gt_partition_cache(
            base,
            val_loader,
        )
        if len(gt_cache) != 70:
            raise RuntimeError(
                f"Val GT cache size drift: {len(gt_cache)}"
            )

        # Validation setup must not perturb training RNG.
        restore_rng(rng_anchor)

        manifest = {
            "version": VERSION,
            "trainer_sha": sha(__file__),
            "parent_source": str(args.parent_source),
            "parent_sha": sha(args.parent_source),
            "base_source": str(args.base_source),
            "base_sha": sha(args.base_source),
            "shared_initial_state": str(args.shared_initial_state),
            "shared_state_payload_sha": init_meta["payload_state_sha"],
            "shared_state_file_sha": init_meta["file_sha256"],
            "initial_brc_state_sha": initial_brc_sha,
            "train_sha": base.ids_hash(train_ids),
            "val_sha": base.ids_hash(val_ids),
            "params": params,
            "core_params": core_params,
            "geo_params": geo_params,
            "args": vars(args),
            "contracts": {
                "GeometryIsFinal": True,
                "NoCoreResidualFinal": True,
                "NoSelectorRouter": True,
                "ExactBRC124of124": True,
                "ExpectedBRCParams7822051": True,
                "HistoricalSharedInitLocked": True,
                "GeometryInitRNGIsolated": True,
                "HistoricalPerStepReseed": True,
                "GeometryInputsDetached": True,
                "SeparateOptimizers": True,
                "SeparateScalers": True,
                "GeometryFP32": True,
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
            try:
                ck = torch.load(
                    args.resume,
                    map_location="cpu",
                    weights_only=False,
                )
            except TypeError:
                ck = torch.load(
                    args.resume,
                    map_location="cpu",
                )

            if ck.get("version") != VERSION:
                raise RuntimeError(
                    "Resume checkpoint version mismatch"
                )

            cm = ck.get("manifest", {})
            for key in (
                "parent_sha",
                "base_sha",
                "shared_state_payload_sha",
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
                ck["core_optimizer"],
            )
            geo_opt.load_state_dict(
                ck["geo_optimizer"],
            )
            core_scaler.load_state_dict(
                ck["core_scaler"],
            )
            geo_scaler.load_state_dict(
                ck["geo_scaler"],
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

        print("=" * 188)
        print(
            "BRC-GEOMETRY-PRIMARY | NEW350 | FINAL = GEOMETRY BOUNDARY"
        )
        print(
            f"Train/Val=237/59 | seed={args.seed} batch={args.batch_size} "
            f"| AugON/OFF | threshold=.45"
        )
        print(
            f"Params={params:,} | ExactBRC={core_params:,} | "
            f"Geometry={geo_params:,}"
        )
        print(
            f"Shared init: {args.shared_initial_state}"
        )
        print(
            f"Shared payload SHA: {init_meta['payload_state_sha']} | "
            f"loaded={init_meta['loaded_tensors']}/{init_meta['total_tensors']}"
        )
        print(
            "Final path: detached BRC relation/Position/high-res representation "
            "-> Direction/Distance -> Geometry Boundary -> FINAL"
        )
        print(
            "NO Core+residual Final | NO gate/router | NO endpoint splatting"
        )
        print(
            "BRC trajectory contract: shared init + historical per-step reseed "
            "+ historical optimizer finalization"
        )
        print(
            f"Phase-A endpoint={args.run_until} of unchanged Full60 schedule"
        )
        print(
            f"Ep1 Core fail-fast: {HISTORICAL_CORE_EP1_ARI:.6f} "
            f"+/- {args.core_ep1_tolerance:.6f}"
        )
        print(
            "Continuation signal: Late5 Final-Core>=+0.002 and Late5 Final>=0.792"
        )
        print(f"RunDir={run_dir}")
        print("=" * 188, flush=True)

        for epoch in range(
            int(start_epoch),
            int(args.run_until) + 1,
        ):
            core_lr = base.stage_learning_rate(
                cfg,
                epoch,
            )
            set_lr(core_opt, core_lr)

            ratio = (
                float(core_lr)
                / max(float(args.lr), 1.0e-12)
            )
            geo_lr = max(
                float(args.geo_min_lr),
                float(args.geo_lr) * ratio,
            )
            set_lr(geo_opt, geo_lr)

            assimilation = base.ramp_value(
                epoch,
                cfg.assim_start_epoch,
                cfg.assim_ramp_epochs,
            )

            model.train()
            loader = base.build_train_loader(
                train_set,
                cfg,
                epoch,
            )

            successful_steps = 0
            skips = 0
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
                    "Boundary",
                )
            }

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(
                    device
                )

            train_t0 = time.perf_counter()

            pbar = tqdm(
                loader,
                total=len(loader),
                desc=f"GEO-PRIMARY Ep {epoch:02d}/{args.run_until}",
                dynamic_ncols=True,
                leave=True,
                mininterval=0.5,
            )

            for batch in pbar:
                # This is deliberately AFTER batch fetch, matching historical code.
                step_seed = (
                    int(cfg.seed)
                    + 1009 * int(epoch)
                    + int(successful_steps)
                )
                base.set_all_seeds(
                    step_seed
                )

                target_cpu = parent.direction_distance_targets_cpu(
                    batch["mask"],
                    args.radius,
                )

                x = batch["image"].to(
                    device,
                    non_blocking=True,
                )
                y = batch["mask"].to(
                    device,
                    non_blocking=True,
                )
                sk = batch["skeleton"].to(
                    device,
                    non_blocking=True,
                )
                target = {
                    k: v.to(
                        device,
                        non_blocking=True,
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
                    )
                    core_loss, core_diag = parent.exact_brc_core_loss(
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
                    geo_loss, geo_diag = geometry_primary_loss(
                        base,
                        parent,
                        out,
                        y.float(),
                        target,
                        args,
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
                geo_ok, _, geo_bad = parent.finalize_geo_step(
                    geo_opt,
                    geo_scaler,
                    model.geometry,
                    args.geo_grad_clip,
                )

                if not core_ok:
                    skips += 1
                    raise RuntimeError(
                        f"Ep{epoch} protected BRC core produced a non-finite step"
                    )
                if not geo_ok:
                    skips += 1
                    raise RuntimeError(
                        f"Ep{epoch} geometry non-finite gradient: {geo_bad}"
                    )

                successful_steps += 1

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
                    Dir=f"{float(geo_diag['Dir']):.3f}",
                    Dist=f"{float(geo_diag['Dist']):.3f}",
                )

            if device.type == "cuda":
                torch.cuda.synchronize()

            train_sec = time.perf_counter() - train_t0
            train_spi = train_sec / max(1, len(loader))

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
                parent,
                model,
                val_loader,
                device,
                cfg,
                args,
                gt_cache,
                diagnostics=diagnostics,
            )
            val_sec = time.perf_counter() - val_t0

            if epoch == 1:
                delta = (
                    float(ev["CoreARI"])
                    - HISTORICAL_CORE_EP1_ARI
                )
                if abs(delta) > float(args.core_ep1_tolerance):
                    raise RuntimeError(
                        "HISTORICAL BRC TRAJECTORY MISMATCH AT EP1 | "
                        f"observed={ev['CoreARI']:.6f} "
                        f"reference={HISTORICAL_CORE_EP1_ARI:.6f} "
                        f"delta={delta:+.6f} "
                        f"tol={args.core_ep1_tolerance:.6f}. "
                        "Do not continue Geometry-primary until the BRC protocol "
                        "is reproduced."
                    )
                print(
                    f"[Ep1 exact-BRC trajectory check] PASS | "
                    f"CoreARI={ev['CoreARI']:.6f} | "
                    f"reference={HISTORICAL_CORE_EP1_ARI:.6f} | "
                    f"delta={delta:+.6f}",
                    flush=True,
                )

            denom = max(1, successful_steps)
            train_mean = {
                k: v / denom
                for k, v in sums.items()
            }

            row = {
                "Epoch": int(epoch),
                "CoreLR": float(core_lr),
                "GeoLR": float(geo_lr),
                **train_mean,
                **ev,
                "TrainSecPerIt": float(train_spi),
                "ValSec": float(val_sec),
                "Skip": int(skips),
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
                diag_text = (
                    f"Geo50={ev['Geometry50ARI']:.6f} "
                    f"Near={ev['NearARI']:.6f} "
                    f"PureFlux={ev['PureFluxARI']:.6f} "
                    f"DirCos={ev['DirCos']:.3f} "
                    f"DistMAE={ev['DistMAE']:.3f}px"
                )
            else:
                diag_text = "geometryDiag=skip"

            ref_text = ""
            if epoch == 15:
                ref_text = (
                    f" | HistCore15≈{HISTORICAL_CORE_EP15_ARI:.4f} "
                    f"d={ev['CoreARI']-HISTORICAL_CORE_EP15_ARI:+.4f}"
                )
            elif epoch == 20:
                ref_text = (
                    f" | HistCore20≈{HISTORICAL_CORE_EP20_ARI:.4f} "
                    f"d={ev['CoreARI']-HISTORICAL_CORE_EP20_ARI:+.4f}"
                )

            print(
                f"Ep {epoch:02d}/{args.run_until} | "
                f"FinalARI={ev['FinalARI']:.6f} "
                f"CoreARI={ev['CoreARI']:.6f} "
                f"Final-Core={ev['Use']:+.6f} | "
                f"Dice={ev['MacroDice']:.4f}/{ev['MicroDice']:.4f} | "
                f"{diag_text} | "
                f"Train={train_spi:.3f}s/it "
                f"Val={val_sec:.1f}s "
                f"Peak={peak:.2f}GB | "
                f"Best={best:.6f}@Ep{best_epoch}"
                f"{ref_text}",
                flush=True,
            )

        late = history[
            -min(5, len(history)):
        ]
        late_final = float(
            np.mean([
                x["FinalARI"]
                for x in late
            ])
        )
        late_core = float(
            np.mean([
                x["CoreARI"]
                for x in late
            ])
        )
        late_use = float(
            np.mean([
                x["Use"]
                for x in late
            ])
        )

        last = history[-1]
        if (
            late_use >= 0.002
            and late_final >= 0.792
        ):
            verdict = (
                "GEOMETRY_PRIMARY_POSITIVE_"
                "CONTINUE_SAME_RUN_TO_FULL60"
            )
        elif (
            late_use > 0
            and late_final >= 0.790
        ):
            verdict = (
                "GEOMETRY_PRIMARY_WEAK_POSITIVE_"
                "DO_NOT_ENRICH_YET"
            )
        else:
            verdict = (
                "GEOMETRY_PRIMARY_BASE_NOT_ESTABLISHED"
            )

        summary = {
            "version": VERSION,
            "run_dir": str(run_dir),
            "best_final_ari": float(best),
            "best_epoch": int(best_epoch),
            "late5_final": late_final,
            "late5_core": late_core,
            "late5_final_minus_core": late_use,
            "last_final": float(last["FinalARI"]),
            "last_core": float(last["CoreARI"]),
            "last_geometry50": float(last["Geometry50ARI"]),
            "last_near": float(last["NearARI"]),
            "last_pure_flux": float(last["PureFluxARI"]),
            "last_dir_cos": float(last["DirCos"]),
            "last_dist_mae_px": float(last["DistMAE"]),
            "verdict": verdict,
        }

        summary_path = run_dir / "summary.json"
        summary_path.write_text(
            json.dumps(
                summary,
                indent=2,
                allow_nan=True,
            ),
            encoding="utf-8",
        )

        print("=" * 158)
        print(
            "BRC-GEOMETRY-PRIMARY PHASE-A30 RESULT"
        )
        print(
            f"Best Final ARI       : {best:.6f}@Ep{best_epoch}"
        )
        print(
            f"Late5 Final          : {late_final:.6f}"
        )
        print(
            f"Late5 Core           : {late_core:.6f}"
        )
        print(
            f"Late5 Final-Core     : {late_use:+.6f}"
        )
        print(
            f"Last Geometry@0.50   : {last['Geometry50ARI']:.6f}"
        )
        print(
            f"Last Near@0.50       : {last['NearARI']:.6f}"
        )
        print(
            f"Last PureFlux@0.50   : {last['PureFluxARI']:.6f}"
        )
        print(
            f"Last DirCos / DistMAE: "
            f"{last['DirCos']:.4f} / {last['DistMAE']:.4f}px"
        )
        print(
            f"VERDICT              : {verdict}"
        )
        print(
            f"Saved                : {summary_path}"
        )
        print("=" * 158, flush=True)


    # =============================================================================
    # Synthetic test
    # =============================================================================

    def synthetic_self_test(parent) -> None:
        R = 6
        renderer = parent.LocalBilateralFluxRenderer(
            radius=R,
            pair_radii=(1, 2, 3),
            distance_match_sigma=0.60,
            near_sigma=0.75,
            flux_weight=0.20,
            residual_cap=0.75,
        )

        y = torch.zeros(1, 1, 64, 64)
        y[:, :, :, 32] = 1.0

        target = parent.direction_distance_targets_cpu(
            y,
            R,
        )
        out = renderer(
            target["nx"].float(),
            target["ny"].float(),
            target["dist_norm"].float(),
        )
        logits = parent.score_as_logits(
            out["boundary_score"]
        )
        pred = torch.sigmoid(logits) >= 0.50

        if not torch.equal(
            pred,
            y >= 0.5,
        ):
            raise RuntimeError(
                "Synthetic GT geometry does not reconstruct the 1px line"
            )

        # Geometry-primary threshold .45 must be less strict than .50 and remain
        # direct geometry, with no BRC residual term.
        pred45 = torch.sigmoid(logits) >= 0.45
        if not bool((pred45 | pred).equal(pred45)):
            raise RuntimeError("Geometry threshold monotonicity failed")

        print(
            "[GEOMETRY-PRIMARY SELF-TEST] PASS | "
            "FinalIsGeometry=True | NoCoreResidual=True | "
            "NoSelectorRouter=True | Synthetic1pxExact=True",
            flush=True,
        )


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
            "--parent-source",
            default=(
                r"D:\MTLUnet\train_unet_brc_pbdf_flux_"
                r"phase20_new296_FIX1_AMP.py"
            ),
        )
        p.add_argument(
            "--base-source",
            default=(
                r"D:\MTLUnet\train_exact_event_guided_"
                r"v7_joint24_new296_hardbarrier_base.py"
            ),
        )
        p.add_argument(
            "--shared-initial-state",
            dest="shared_initial_state",
            default=r"D:\MTLUnet\brc_sair_shared_init_seed3407.pth",
        )

        p.add_argument(
            "--run-until",
            type=int,
            default=30,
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
            "--core-ep1-tolerance",
            type=float,
            default=0.003,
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
rgbr=_group_rgbr()
del _group_rgbr
# ==== END ORIGINAL rgbr COMPONENT ====

# ==== BEGIN ORIGINAL agcs COMPONENT (scientific functions unmodified) ====
def _group_agcs():
    #!/usr/bin/env python
    # -*- coding: utf-8 -*-
    """
    GEOMETRY-PRIMARY + APR-DSPR
    Adaptive Partition-Responsibility DSPR | NEW350 Full60 from shared init
    =======================================================================

    Why this run exists
    -------------------
    The completed average-DSPR run is the current stable reference:

        Best Final          = 0.801224
        Ep49-60 mean Final  = 0.799397
        Late5 Final         = 0.799152

    A later hard Critical-DSPR run reached 0.802765 at Ep20 but degraded later.
    The failure analysis showed two avoidable mistakes:

    1) hard Top-K responsibility replaced the stable average objective;
    2) a fixed quota kept forcing "critical" pairs even after true partition error
       rates had already fallen.

    Earlier project work had already warned that independent Top-K edges/pairs are
    not equivalent to a true joint structural event. Therefore this run does NOT
    create another Top-K/event/action module.

    APR-DSPR changes one thing only
    -------------------------------
    Keep the successful average-DSPR objective, but ADAPTIVELY REWEIGHT its existing
    same/different pairs according to the CURRENT model partition error.

    For every valid average-DSPR pair:

      GT same grain:
          base loss = -log(1 - separator)
          current partition wrong when prediction splits the endpoints.

      GT different grains:
          base loss = -log(separator)
          current partition wrong when prediction merges the endpoints.

    Pair weight:
        w_raw = 1 + beta * I(current relation is wrong) * severity^gamma

    where:
        same-pair severity = separator
        diff-pair severity = 1 - separator

    Then weights are NORMALIZED to mean 1 inside each relation group before the
    weighted mean is taken.

    Consequences
    ------------
    - No pair is discarded.
    - No fixed Top-K quota.
    - Correct pairs retain baseline supervision, preventing late forgetting.
    - Wrong current partition relations get extra emphasis.
    - The normalized mean keeps the pair-loss gradient budget close to average-DSPR
      instead of silently making hard mining much stronger.
    - When beta=0, this is exactly the original average-DSPR objective.

    Maturity schedule
    -----------------
    The original DSPR still starts at Ep6 and ramps for 8 epochs.

    The previous hard-Critical log shows a sharp maturity transition:
        Ep8  current partition error rate split/merge ~= 0.018 / 0.568
        Ep9  current partition error rate split/merge ~= 0.041 / 0.043

    So Ep9 is the first clearly usable current partition. APR therefore starts on
    the NEXT epoch, not earlier and not many epochs later:

        Ep1-5 : Geometry-primary only
        Ep6-9 : original average-DSPR only
        Ep10  : beta = 1.0
        Ep11  : beta = 2.0
        Ep12  : beta = 3.0
        Ep13+ : beta = 4.0 (full APR)

    This uses one full stable epoch (Ep9) as evidence that the current partition is
    usable, then reaches full responsibility exactly when the original DSPR ramp
    itself reaches full strength at Ep13.

    Strict contracts
    ----------------
    - Full60 FROM SCRATCH from historical shared seed3407 BRC initialization.
    - Exact Geometry-primary architecture unchanged.
    - No new trainable module or head.
    - BRC remains protected from Geometry/APR-DSPR gradients.
    - Same DSPR pair geometry: H/V/D+/D-, r=8/16/32/64, stride=8.
    - Same DSPR lambda=0.50 and aux cap=0.35.
    - Train AugON / Val AugOFF.
    - threshold=0.45, exact historical evaluator.
    - no inference-time GT, CC, hard repair, or post-logit correction.

    Predeclared gate
    ----------------
    APR-DSPR is worth keeping as a new mainline objective only if BOTH:

        Best gain vs average-DSPR >= +0.003
        Ep49-60 mean gain         >= +0.003

    A smaller gain is treated as another micro-improvement and the loss-only route
    stops.
    """


    import argparse
    import hashlib
    import importlib.util
    import json
    import math
    import sys
    import time
    from pathlib import Path
    from typing import Any, Dict, List, Mapping, Sequence, Tuple

    import numpy as np
    import scipy.ndimage as ndi
    import torch
    import torch.nn.functional as F
    import torch.optim as optim
    from tqdm import tqdm


    VERSION = "GEOMETRY-PRIMARY-APR-DSPR-FULL60-NEW350-FINAL-20260920"

    EXPECTED_GP_SHA = "6d88ccb1f7de56454a5bb6a5b2ed755345e33ad032300ab6e6b12fa1232fdce7"
    EXPECTED_PARENT_SHA = "3164023a5c220ed4bfaef3dfdc839bdcd4d1f93252ba3e438b39ec8919a676f5"
    EXPECTED_BASE_SHA = "00e86d7f1723cdef2ccfc61016c8ff36af17ace6d7592bbf95ba19189591f323"
    EXPECTED_SHARED_STATE_SHA = "d4785d621d70157837ad965c0909c782a5ce87a460df5f8f2de9841ebd1bd129"

    TRAIN_SHA = "a2d910eea8c3266e4859080acd6b6d671d14ccd3291334ab73ac06e8ac827b55"
    VAL_SHA = "7017664533f13588ab00c5600a3ab712daf7ea8f7ccff8554b66902cc582ed8b"

    HIST_CORE_EP1 = 0.272356
    HIST_CORE_EP15 = 0.7894
    HIST_CORE_EP20 = 0.7921

    OLD_BEST = 0.801224
    OLD_BEST_EPOCH = 53
    OLD_LATE12 = 0.799397
    OLD_LATE5 = 0.799152
    OLD_LATE5_USE = 0.005998
    AVERAGE_DSPR_VERSION = "GEOMETRY-PRIMARY-DSPR-FULL60-NEW350-V1-20260920"


    # =============================================================================
    # General utilities
    # =============================================================================

    def sha(path: str | Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()




    def load_checkpoint(path: str | Path) -> Mapping[str, Any]:
        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            return torch.load(path, map_location="cpu")


    def set_lr(opt, lr: float) -> None:
        for g in opt.param_groups:
            g["lr"] = float(lr)


    def ramp(epoch: int, start: int, ramp_epochs: int) -> float:
        if int(epoch) < int(start):
            return 0.0
        if int(ramp_epochs) <= 1:
            return 1.0
        # start epoch receives 1/ramp, then reaches 1 after ramp_epochs epochs.
        return float(
            min(
                1.0,
                max(
                    0.0,
                    (int(epoch) - int(start) + 1) / float(ramp_epochs),
                ),
            )
        )


    # =============================================================================
    # GT partition labels
    # =============================================================================

    FOUR_CONNECTED = np.array(
        [[0, 1, 0],
         [1, 1, 1],
         [0, 1, 0]],
        dtype=np.uint8,
    )


    def gt_partition_labels_cpu(mask_cpu: torch.Tensor) -> torch.Tensor:
        """
        mask_cpu: [B,1,H,W], Boundary=1.
        Returns [B,H,W] int64, Boundary pixels=0, grains=1..K.
        """
        if mask_cpu.ndim != 4 or mask_cpu.shape[1] != 1:
            raise RuntimeError(
                f"Expected [B,1,H,W], got {tuple(mask_cpu.shape)}"
            )
        arr = mask_cpu.detach().float().cpu().numpy()[:, 0] >= 0.5
        labs = []
        for boundary in arr:
            lab, _ = ndi.label(
                ~boundary,
                structure=FOUR_CONNECTED,
            )
            labs.append(lab.astype(np.int64, copy=False))
        return torch.from_numpy(np.stack(labs, axis=0))


    # =============================================================================
    # Direct Soft Partition-Rand (DSPR)
    # =============================================================================

    DIRECTIONS = (
        (0, 1, "H"),
        (1, 0, "V"),
        (1, 1, "Dpos"),
        (1, -1, "Dneg"),
    )


    def _anchor_grid(
        H: int,
        W: int,
        dy: int,
        dx: int,
        radius: int,
        stride: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Start-point grid whose endpoint x+r*(dx), y+r*(dy) remains in bounds.
        """
        if dy >= 0:
            y_min, y_max = 0, H - 1 - radius * dy
        else:
            y_min, y_max = -radius * dy, H - 1

        if dx >= 0:
            x_min, x_max = 0, W - 1 - radius * dx
        else:
            x_min, x_max = -radius * dx, W - 1

        if y_max < y_min or x_max < x_min:
            return (
                torch.empty(0, dtype=torch.long, device=device),
                torch.empty(0, dtype=torch.long, device=device),
            )

        ys = torch.arange(
            y_min,
            y_max + 1,
            int(stride),
            device=device,
            dtype=torch.long,
        )
        xs = torch.arange(
            x_min,
            x_max + 1,
            int(stride),
            device=device,
            dtype=torch.long,
        )
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        return yy.reshape(-1), xx.reshape(-1)


    def _gather_path(
        value: torch.Tensor,
        y0: torch.Tensor,
        x0: torch.Tensor,
        dy: int,
        dx: int,
        radius: int,
    ) -> torch.Tensor:
        """
        value [B,H,W] -> [B,N,K] for K=radius+1 path samples.
        Directions are unit H/V/diagonal, so integer stepping is exact.
        """
        if y0.numel() == 0:
            return value.new_empty(
                (value.shape[0], 0, int(radius) + 1)
            )

        ks = torch.arange(
            0,
            int(radius) + 1,
            device=value.device,
            dtype=torch.long,
        )
        yy = y0[:, None] + int(dy) * ks[None, :]
        xx = x0[:, None] + int(dx) * ks[None, :]

        # Advanced indexing: [B,N,K].
        return value[:, yy, xx]



    def predicted_partition_labels_cpu(
        base,
        final_logits: torch.Tensor,
        threshold: float = 0.45,
    ) -> torch.Tensor:
        """
        Current prediction partition used only for TRAINING-TIME responsibility
        weighting:
            sigmoid -> threshold .45 -> exact project 3x3 closing
            -> invert -> 4-connected components.
        """
        prob = torch.sigmoid(
            final_logits.detach().float()
        ).cpu().numpy()[:, 0]
        hard = prob >= float(threshold)

        labs = []
        for p in hard:
            pc = base.project_closing(
                np.asarray(p, dtype=bool)
            )
            lab, _ = ndi.label(
                ~pc,
                structure=base.FOUR_CONNECTED,
            )
            labs.append(
                lab.astype(np.int64, copy=False)
            )

        return torch.from_numpy(
            np.stack(labs, axis=0)
        )


    def apr_beta(
        epoch: int,
        *,
        start_epoch: int,
        ramp_epochs: int,
        beta_max: float,
    ) -> float:
        if int(epoch) < int(start_epoch):
            return 0.0
        if int(ramp_epochs) <= 1:
            return float(beta_max)
        frac = min(
            1.0,
            max(
                0.0,
                (int(epoch) - int(start_epoch) + 1)
                / float(ramp_epochs),
            ),
        )
        return float(beta_max) * float(frac)


    def _normalized_weighted_mean(
        loss_vec: torch.Tensor,
        wrong_vec: torch.Tensor,
        severity_vec: torch.Tensor,
        *,
        beta: float,
        gamma: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Stable adaptive reweighting.

        raw weight = 1 + beta * wrong * severity^gamma
        normalized to mean 1. Thus the group-level gradient budget stays close to
        the average-DSPR reference and only responsibility is redistributed.
        """
        if loss_vec.numel() == 0:
            raise RuntimeError(
                "_normalized_weighted_mean received empty group"
            )

        with torch.no_grad():
            raw = (
                1.0
                + float(beta)
                * wrong_vec.float()
                * severity_vec.detach().float().clamp(0.0, 1.0).pow(
                    float(gamma)
                )
            )
            w = raw / raw.mean().clamp_min(1.0e-6)

        return (w * loss_vec).mean(), w


    def dspr_loss(
        base,
        final_logits: torch.Tensor,
        mask_cpu: torch.Tensor,
        *,
        radii: Sequence[int],
        anchor_stride: int,
        tau: float,
        epoch: int,
        apr_start_epoch: int,
        apr_ramp_epochs: int,
        apr_beta_max: float,
        apr_gamma: float,
        eps: float = 1.0e-5,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        APR-DSPR: original average DSPR with normalized on-policy responsibility
        reweighting. No hard selection and no fixed quota.
        """
        if final_logits.ndim != 4 or final_logits.shape[1] != 1:
            raise RuntimeError(
                "APR-DSPR expects Final logits [B,1,H,W]"
            )

        device = final_logits.device
        p = torch.sigmoid(final_logits.float())[:, 0]
        B, H, W = p.shape

        gt_labels = gt_partition_labels_cpu(
            mask_cpu
        ).to(
            device=device,
            non_blocking=True,
        )
        pred_labels = predicted_partition_labels_cpu(
            base,
            final_logits,
            threshold=0.45,
        ).to(
            device=device,
            non_blocking=True,
        )

        gt_boundary = (
            mask_cpu.detach().to(
                device=device,
                non_blocking=True,
            )[:, 0].float() >= 0.5
        )

        beta = apr_beta(
            int(epoch),
            start_epoch=int(apr_start_epoch),
            ramp_epochs=int(apr_ramp_epochs),
            beta_max=float(apr_beta_max),
        )

        same_losses = []
        diff_losses = []

        same_count = 0
        diff_count = 0
        same_wrong_count = 0
        diff_wrong_count = 0

        same_weight_sum = 0.0
        diff_weight_sum = 0.0
        same_weight_max = 0.0
        diff_weight_max = 0.0
        relation_count = 0

        for radius in radii:
            r = int(radius)

            for dy, dx, _name in DIRECTIONS:
                y0, x0 = _anchor_grid(
                    H,
                    W,
                    dy,
                    dx,
                    r,
                    int(anchor_stride),
                    device,
                )
                if y0.numel() == 0:
                    continue

                y1 = y0 + int(dy) * r
                x1 = x0 + int(dx) * r

                g0 = gt_labels[:, y0, x0]
                g1 = gt_labels[:, y1, x1]

                endpoint_valid = (
                    (g0 > 0) & (g1 > 0)
                )
                same = (
                    endpoint_valid
                    & (g0 == g1)
                )
                diff = (
                    endpoint_valid
                    & (g0 != g1)
                )

                gt_path = _gather_path(
                    gt_boundary.float(),
                    y0,
                    x0,
                    dy,
                    dx,
                    r,
                )
                gt_has_boundary = (
                    gt_path.amax(dim=-1) >= 0.5
                )

                # Exact same valid-pair geometry as average DSPR.
                same = (
                    same
                    & (~gt_has_boundary)
                )
                diff = (
                    diff
                    & gt_has_boundary
                )

                q0 = pred_labels[:, y0, x0]
                q1 = pred_labels[:, y1, x1]
                pred_same = (
                    (q0 > 0)
                    & (q1 > 0)
                    & (q0 == q1)
                )

                pred_path = _gather_path(
                    p,
                    y0,
                    x0,
                    dy,
                    dx,
                    r,
                )
                soft_w = torch.softmax(
                    pred_path / float(tau),
                    dim=-1,
                )
                sep = (
                    soft_w * pred_path
                ).sum(dim=-1).clamp(
                    float(eps),
                    1.0 - float(eps),
                )

                if bool(same.any()):
                    s = sep[same]
                    per_pair = -torch.log1p(-s)
                    wrong = (~pred_same[same])
                    severity = s

                    group_loss, rw = _normalized_weighted_mean(
                        per_pair,
                        wrong,
                        severity,
                        beta=beta,
                        gamma=float(apr_gamma),
                    )
                    same_losses.append(group_loss)

                    n = int(s.numel())
                    nw = int(wrong.sum().detach().cpu())
                    same_count += n
                    same_wrong_count += nw
                    same_weight_sum += float(
                        rw.detach().mean().cpu()
                    )
                    same_weight_max = max(
                        same_weight_max,
                        float(rw.detach().max().cpu()),
                    )

                if bool(diff.any()):
                    d = sep[diff]
                    per_pair = -torch.log(d)
                    wrong = pred_same[diff]
                    severity = 1.0 - d

                    group_loss, rw = _normalized_weighted_mean(
                        per_pair,
                        wrong,
                        severity,
                        beta=beta,
                        gamma=float(apr_gamma),
                    )
                    diff_losses.append(group_loss)

                    n = int(d.numel())
                    nw = int(wrong.sum().detach().cpu())
                    diff_count += n
                    diff_wrong_count += nw
                    diff_weight_sum += float(
                        rw.detach().mean().cpu()
                    )
                    diff_weight_max = max(
                        diff_weight_max,
                        float(rw.detach().max().cpu()),
                    )

                relation_count += 1

        if not same_losses or not diff_losses:
            raise RuntimeError(
                "APR-DSPR found no balanced same/different partition pairs. "
                f"same={same_count}, diff={diff_count}"
            )

        same_loss = torch.stack(
            same_losses
        ).mean()
        diff_loss = torch.stack(
            diff_losses
        ).mean()
        total = 0.5 * (
            same_loss + diff_loss
        )

        if not bool(torch.isfinite(total)):
            raise RuntimeError(
                "Non-finite APR-DSPR loss"
            )

        return total, {
            "DSPR": total.detach(),
            "DSPR_same": same_loss.detach(),
            "DSPR_diff": diff_loss.detach(),
            "DSPR_same_count": torch.tensor(
                float(same_count),
                device=device,
            ),
            "DSPR_diff_count": torch.tensor(
                float(diff_count),
                device=device,
            ),
            "DSPR_relations": torch.tensor(
                float(relation_count),
                device=device,
            ),
            "APR_beta": torch.tensor(
                float(beta),
                device=device,
            ),
            "APR_same_wrong_rate": torch.tensor(
                float(same_wrong_count) / max(1, same_count),
                device=device,
            ),
            "APR_diff_wrong_rate": torch.tensor(
                float(diff_wrong_count) / max(1, diff_count),
                device=device,
            ),
            "APR_same_wmax": torch.tensor(
                float(same_weight_max),
                device=device,
            ),
            "APR_diff_wmax": torch.tensor(
                float(diff_weight_max),
                device=device,
            ),
        }


    def combined_geometry_loss(
        gp,
        base,
        parent,
        out: Mapping[str, Any],
        mask_gpu: torch.Tensor,
        mask_cpu: torch.Tensor,
        target: Mapping[str, torch.Tensor],
        args,
        epoch: int,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        base_geo, diag = gp.geometry_primary_loss(
            base,
            parent,
            out,
            mask_gpu.float(),
            target,
            args,
        )

        scale = ramp(
            int(epoch),
            int(args.dspr_start_epoch),
            int(args.dspr_ramp_epochs),
        )

        if scale <= 0.0:
            zero = base_geo.detach() * 0.0
            return base_geo, {
                **diag,
                "DSPR": zero,
                "DSPR_same": zero,
                "DSPR_diff": zero,
                "DSPR_raw_aux": zero,
                "DSPR_aux": zero,
                "DSPR_cap_scale": zero,
                "DSPR_ramp": torch.tensor(
                    0.0,
                    device=base_geo.device,
                ),
                "DSPR_same_count": zero,
                "DSPR_diff_count": zero,
                "APR_beta": zero,
                "APR_same_wrong_rate": zero,
                "APR_diff_wrong_rate": zero,
                "APR_same_wmax": zero,
                "APR_diff_wmax": zero,
            }

        part, pdiag = dspr_loss(
            base,
            out["seg_logits"],
            mask_cpu,
            radii=tuple(int(x) for x in args.dspr_radii),
            anchor_stride=int(args.dspr_anchor_stride),
            tau=float(args.dspr_tau),
            epoch=int(epoch),
            apr_start_epoch=int(args.apr_start_epoch),
            apr_ramp_epochs=int(args.apr_ramp_epochs),
            apr_beta_max=float(args.apr_beta_max),
            apr_gamma=float(args.apr_gamma),
        )

        raw_aux = (
            float(args.lambda_dspr)
            * float(scale)
            * part
        )

        # Same safety philosophy as previous protected geometry work:
        # direct partition loss can be meaningful but cannot overwhelm the already
        # validated Geometry-primary objective in one step.
        aux, cap_scale = parent.cap_aux_tensor(
            raw_aux,
            base_geo,
            float(args.dspr_aux_ratio_cap),
        )

        total = base_geo + aux

        if not bool(torch.isfinite(total)):
            raise RuntimeError("Non-finite combined Geometry+DSPR loss")

        return total, {
            **diag,
            **pdiag,
            "DSPR_raw_aux": raw_aux.detach(),
            "DSPR_aux": aux.detach(),
            "DSPR_cap_scale": cap_scale.detach(),
            "DSPR_ramp": torch.tensor(
                float(scale),
                device=base_geo.device,
            ),
            "GeoTotal": total.detach(),
        }


    # =============================================================================
    # Self-test
    # =============================================================================

    def synthetic_self_test() -> None:
        """
        Verify:
          1) beta=0 is stable average-DSPR behavior;
          2) after APR starts, current wrong partition relations receive >1 weight;
          3) gradients are finite/non-zero.
        """
        class DummyBase:
            FOUR_CONNECTED = FOUR_CONNECTED

            @staticmethod
            def project_closing(p):
                return ndi.binary_closing(
                    np.asarray(p, dtype=bool),
                    structure=np.ones((3, 3), dtype=bool),
                )

        base = DummyBase()
        H = W = 96

        gt = torch.zeros(1, 1, H, W)
        gt[:, :, :, 48] = 1.0

        # Shift the predicted separating Boundary from x=48 to x=56.
        # This intentionally creates a MIX of correct and wrong pair relations:
        # some GT-different endpoint pairs remain merged, while others are already
        # correctly separated. APR should therefore assign wmax > 1.
        pred = torch.full(
            (1, 1, H, W),
            -6.0,
            requires_grad=True,
        )
        with torch.no_grad():
            pred[:, :, :, 56] = 6.0

        l0, d0 = dspr_loss(
            base,
            pred,
            gt,
            radii=(8, 16, 32),
            anchor_stride=8,
            tau=0.15,
            epoch=9,
            apr_start_epoch=10,
            apr_ramp_epochs=4,
            apr_beta_max=4.0,
            apr_gamma=1.5,
        )

        l1, d1 = dspr_loss(
            base,
            pred,
            gt,
            radii=(8, 16, 32),
            anchor_stride=8,
            tau=0.15,
            epoch=13,
            apr_start_epoch=10,
            apr_ramp_epochs=4,
            apr_beta_max=4.0,
            apr_gamma=1.5,
        )

        if abs(float(d0["APR_beta"])) > 1.0e-12:
            raise RuntimeError(
                "APR beta must be zero before start"
            )
        if float(d1["APR_beta"]) <= 0.0:
            raise RuntimeError(
                "APR beta failed to activate"
            )
        wr = float(d1["APR_diff_wrong_rate"])
        if not (0.0 < wr < 1.0):
            raise RuntimeError(
                f"Synthetic mixed wrong/correct relation test failed: wrong_rate={wr}"
            )
        if float(d1["APR_diff_wmax"]) <= 1.01:
            raise RuntimeError(
                "Wrong partition pairs were not meaningfully upweighted"
            )

        l1.backward()
        if (
            pred.grad is None
            or not bool(torch.isfinite(pred.grad).all())
            or float(pred.grad.abs().max()) <= 0.0
        ):
            raise RuntimeError(
                "APR-DSPR gradient missing/non-finite"
            )

        print(
            "[APR-DSPR SELF-TEST] PASS | "
            f"Beta0={float(d0['APR_beta']):.3f} "
            f"BetaFull={float(d1['APR_beta']):.3f} | "
            f"DiffWrongRate={float(d1['APR_diff_wrong_rate']):.3f} "
            f"DiffWmax={float(d1['APR_diff_wmax']):.3f} | "
            f"LossUniform={float(l0.detach()):.4f} "
            f"LossAdaptive={float(l1.detach()):.4f}"
        )


    # =============================================================================
    # Real smoke
    # =============================================================================

    def real_smoke(args, gp, parent, base) -> None:
        device = torch.device(args.device)
        cfg = gp.build_cfg(args, base)

        gp.seed_all(int(args.seed), base)
        model = gp.GeometryPrimaryNet(
            base,
            parent,
            cfg,
            args,
        )
        init_meta = gp.load_shared_brc_initial_state(
            model,
            args.shared_initial_state,
        )
        if init_meta["payload_state_sha"] != EXPECTED_SHARED_STATE_SHA:
            raise RuntimeError("Shared BRC state SHA mismatch")

        model = model.to(device).train()

        run_dir = (
            Path(args.root)
            / "unet_brc_geometry_primary_apr_dspr_runs"
            / ("smoke_" + time.strftime("%Y%m%d_%H%M%S"))
        )
        run_dir.mkdir(parents=True, exist_ok=False)

        train_set, val_set, _, _ = gp.build_split(
            args,
            base,
            cfg,
            run_dir,
        )
        loader = base.build_train_loader(
            train_set,
            cfg,
            max(1, int(args.dspr_start_epoch)),
        )

        batch = next(iter(loader))
        base.set_all_seeds(
            int(cfg.seed)
            + 1009 * int(args.dspr_start_epoch)
        )

        target_cpu = parent.direction_distance_targets_cpu(
            batch["mask"],
            int(args.radius),
        )
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].to(device, non_blocking=True)
        sk = batch["skeleton"].to(device, non_blocking=True)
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

        for p in model.parameters():
            p.grad = None

        with torch.autocast(
            device_type=device.type,
            enabled=(device.type == "cuda" and bool(cfg.amp)),
        ):
            out = model(
                x,
                y,
                supervision,
                assimilation_scale=1.0,
            )

        with torch.autocast(
            device_type=device.type,
            enabled=False,
        ):
            geo_total, diag = combined_geometry_loss(
                gp,
                base,
                parent,
                out,
                y,
                batch["mask"],
                target,
                args,
                max(
                    int(args.dspr_start_epoch)
                    + int(args.dspr_ramp_epochs),
                    20,
                ),
            )

        geo_total.backward()

        brc_grad = 0.0
        for p in model.brc.parameters():
            if p.grad is not None:
                brc_grad = max(
                    brc_grad,
                    float(p.grad.detach().abs().max().cpu()),
                )

        geo_grad = 0.0
        for p in model.geometry.parameters():
            if p.grad is not None:
                geo_grad = max(
                    geo_grad,
                    float(p.grad.detach().abs().max().cpu()),
                )

        if brc_grad != 0.0:
            raise RuntimeError(
                f"DSPR leaked gradient into BRC: {brc_grad:.3e}"
            )
        if not (geo_grad > 0.0):
            raise RuntimeError("Geometry gradient is zero")

        print(
            "[APR-DSPR REAL SMOKE] PASS | "
            f"SharedInit={init_meta['loaded_tensors']}/124 | "
            f"BRCGradLeak={brc_grad:.1e} | "
            f"GeoGrad={geo_grad:.2e} | "
            f"DSPR={float(diag['DSPR']):.4f} | "
            f"SamePairs={int(diag['DSPR_same_count'])} | "
            f"DiffPairs={int(diag['DSPR_diff_count'])}",
            flush=True,
        )


    # =============================================================================
    # Full60 formal training
    # =============================================================================

    def save_checkpoint(
        path,
        gp,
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
    ):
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
                "rng": gp.capture_rng(),
            },
            path,
        )


    def run_formal(args, gp, parent, base) -> None:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")

        cfg = gp.build_cfg(args, base)

        # Exact old Geometry-primary construction and shared initialization.
        gp.seed_all(int(args.seed), base)
        model = gp.GeometryPrimaryNet(
            base,
            parent,
            cfg,
            args,
        )
        init_meta = gp.load_shared_brc_initial_state(
            model,
            args.shared_initial_state,
        )
        if init_meta["payload_state_sha"] != EXPECTED_SHARED_STATE_SHA:
            raise RuntimeError("Historical shared init SHA mismatch")

        initial_brc_sha = gp.tensor_state_sha(model.brc)
        rng_anchor = gp.capture_rng()

        run_dir = (
            Path(args.root)
            / "unet_brc_geometry_primary_apr_dspr_runs"
            / ("apr_dspr_full60_" + time.strftime("%Y%m%d_%H%M%S"))
        )
        run_dir.mkdir(parents=True, exist_ok=False)

        train_set, val_set, train_ids, val_ids = gp.build_split(
            args,
            base,
            cfg,
            run_dir,
        )

        if str(base.ids_hash(train_ids)) != TRAIN_SHA:
            raise RuntimeError("Train280 SHA mismatch")
        if str(base.ids_hash(val_ids)) != VAL_SHA:
            raise RuntimeError("Val70 SHA mismatch")

        model = model.to(device)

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

        val_loader = base.build_val_loader(val_set, cfg)
        parent.validate_fast_ari_regression(base, val_loader)

        print("[VAL CACHE] Build fixed Val70 GT partitions once...", flush=True)
        gt_cache = gp.make_gt_partition_cache(base, val_loader)

        # NEW350: historical NEW296 Average-DSPR checkpoints are not a matched reference.
        # They never supplied training weights or gradients. Eliminate this
        # reporting-only requirement without altering the training objective.

        # Setup/evaluation must not perturb formal training RNG.
        gp.restore_rng(rng_anchor)

        manifest = {
            "version": VERSION,
            "trainer_sha": sha(__file__),
            "gp_source": str(args.gp_source),
            "gp_sha": sha(args.gp_source),
            "parent_source": str(args.parent_source),
            "parent_sha": sha(args.parent_source),
            "base_source": str(args.base_source),
            "base_sha": sha(args.base_source),
            "reference_policy": "No NEW296 cross-split reference checkpoint used",
            "shared_state_payload_sha": init_meta["payload_state_sha"],
            "initial_brc_state_sha": initial_brc_sha,
            "train_sha": base.ids_hash(train_ids),
            "val_sha": base.ids_hash(val_ids),
            "args": vars(args),
            "contracts": {
                "OldGeometryPrimaryArchitectureUnchanged": True,
                "NoNewInferenceModule": True,
                "NoNewTrainableHead": True,
                "APRDSPRTrainingOnly": True,
                "NoHardTopK": True,
                "NoPairDiscard": True,
                "NormalizedMeanOneWeights": True,
                "APRStartAfterFirstStablePartitionEpoch": 10,
                "APRFullAtOriginalDSPRFullEpoch": 13,
                "BRCProtectedFromAPR": True,
                "APRDSPRDirectlyOnProductionFinal": True,
                "GTPartitionFrom4ConnectedInverseBoundary": True,
                "GeometryInputsDetached": True,
                "BRCGradientLeakZeroByDesign": True,
                "SeparateOptimizers": True,
                "SeparateScalers": True,
                "HistoricalSharedInit": True,
                "HistoricalPerStepReseed": True,
                "TrainAugON": True,
                "ValAugOFF": True,
                "Threshold045": True,
                "NoGTInference": True,
                "NoHardPartitionInference": True,
                "NoPostLogitCorrection": True,
                "NotClaimedExactBPUContinuousVI": True,
            },
        }
        (run_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str),
            encoding="utf-8",
        )

        history: List[Dict[str, Any]] = []
        best = -1.0
        best_epoch = 0

        print("=" * 196)
        print("GEOMETRY-PRIMARY + APR-DSPR | ADAPTIVE PARTITION RESPONSIBILITY | NEW350 FULL60")
        print(
            f"Train/Val={len(train_ids)}/{len(val_ids)} | seed={args.seed} batch={args.batch_size} | "
            "AugON/OFF | threshold=.45"
        )
        print(
            "Architecture: EXACT old Geometry-primary. Average DSPR is adaptively reweighted; no new module."
        )
        print(
            "APR-DSPR: preserve all average-DSPR pairs; softly upweight CURRENT wrong partition relations with normalized mean-one weights."
        )
        print(
            f"Radii={list(args.dspr_radii)} | stride={args.dspr_anchor_stride} | "
            f"tau={args.dspr_tau} | lambda={args.lambda_dspr}"
        )
        print(
            f"Ramp: Ep{args.dspr_start_epoch} for {args.dspr_ramp_epochs} epochs | "
            f"aux cap={args.dspr_aux_ratio_cap:.2f}"
        )
        print("Historical Average-DSPR (NEW296) is NOT used as a NEW350 reference")
        print("APR timing: Ep10 start, 4-epoch ramp -> full at Ep13; paper gains compared on matched NEW350 runs")
        print(f"RunDir={run_dir}")
        print("=" * 196, flush=True)

        # Inline paper loss monitor; PaperLossMeter is defined below in this file.
        __paper_meter = PaperLossMeter(run_dir, expected_train=280, expected_val=70)
        for epoch in range(1, int(args.run_until) + 1):
            __paper_meter.start_epoch(epoch)
            core_lr = base.stage_learning_rate(cfg, epoch)
            set_lr(core_opt, core_lr)

            ratio = float(core_lr) / max(float(args.lr), 1.0e-12)
            geo_lr = max(
                float(args.geo_min_lr),
                float(args.geo_lr) * ratio,
            )
            set_lr(geo_opt, geo_lr)

            assimilation = base.ramp_value(
                epoch,
                cfg.assim_start_epoch,
                cfg.assim_ramp_epochs,
            )

            model.train()
            loader = base.build_train_loader(
                train_set,
                cfg,
                epoch,
            )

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
                    "Boundary",
                    "GeoTotal",
                    "DSPR",
                    "DSPR_same",
                    "DSPR_diff",
                    "DSPR_raw_aux",
                    "DSPR_aux",
                    "DSPR_cap_scale",
                    "DSPR_ramp",
                    "DSPR_same_count",
                    "DSPR_diff_count",
                    "APR_beta",
                    "APR_same_wrong_rate",
                    "APR_diff_wrong_rate",
                    "APR_same_wmax",
                    "APR_diff_wmax",
                )
            }

            successful_steps = 0

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            t0 = time.perf_counter()

            pbar = tqdm(
                loader,
                total=len(loader),
                desc=f"GEO+DSPR Ep {epoch:02d}/{args.run_until}",
                dynamic_ncols=True,
                leave=True,
                mininterval=0.5,
            )

            for batch in pbar:
                # Exact historical reseed AFTER batch fetch.
                step_seed = (
                    int(cfg.seed)
                    + 1009 * int(epoch)
                    + int(successful_steps)
                )
                base.set_all_seeds(step_seed)

                target_cpu = parent.direction_distance_targets_cpu(
                    batch["mask"],
                    int(args.radius),
                )

                x = batch["image"].to(device, non_blocking=True)
                y = batch["mask"].to(device, non_blocking=True)
                sk = batch["skeleton"].to(device, non_blocking=True)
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

                with torch.autocast(
                    device_type=device.type,
                    enabled=(device.type == "cuda" and bool(cfg.amp)),
                ):
                    outp = model(
                        x,
                        y,
                        supervision,
                        assimilation_scale=assimilation,
                    )
                    __paper_meter.add_train(outp["seg_logits"], y)
                    core_loss, core_diag = parent.exact_brc_core_loss(
                        base,
                        outp,
                        y,
                        cfg,
                        epoch,
                    )

                with torch.autocast(
                    device_type=device.type,
                    enabled=False,
                ):
                    geo_total, geo_diag = combined_geometry_loss(
                        gp,
                        base,
                        parent,
                        outp,
                        y,
                        batch["mask"],
                        target,
                        args,
                        epoch,
                    )

                core_scaler.scale(core_loss).backward()
                geo_scaler.scale(geo_total).backward()

                core_ok = base.finalize_optimizer_step(
                    core_opt,
                    core_scaler,
                    model.brc,
                    cfg,
                )
                geo_ok, _, geo_bad = parent.finalize_geo_step(
                    geo_opt,
                    geo_scaler,
                    model.geometry,
                    float(args.geo_grad_clip),
                )

                if not core_ok:
                    raise RuntimeError(
                        f"Ep{epoch}: protected BRC non-finite step"
                    )
                if not geo_ok:
                    raise RuntimeError(
                        f"Ep{epoch}: Geometry/DSPR non-finite gradient: {geo_bad}"
                    )

                successful_steps += 1

                merged = {**core_diag, **geo_diag}
                for key in sums:
                    if key in merged:
                        sums[key] += float(
                            merged[key].detach().cpu()
                        )

                pbar.set_postfix(
                    Core=f"{float(core_loss.detach().cpu()):.3f}",
                    Geo=f"{float(geo_total.detach().cpu()):.3f}",
                    Part=f"{float(geo_diag['DSPR']):.3f}",
                    Aux=f"{float(geo_diag['DSPR_aux']):.3f}",
                )

            if device.type == "cuda":
                torch.cuda.synchronize()

            train_spi = (
                time.perf_counter() - t0
            ) / max(1, len(loader))

            diagnostics = (
                epoch == 1
                or epoch % int(args.diag_every) == 0
                or epoch >= int(args.run_until) - 4
            )

            vt0 = time.perf_counter()
            ev = gp.evaluate(
                base,
                parent,
                model,
                val_loader,
                device,
                cfg,
                args,
                gt_cache,
                diagnostics=diagnostics,
            )
            __paper_val_loss = __paper_meter.compute_val(model, val_loader, device, cfg)
            val_sec = time.perf_counter() - vt0

            if epoch == 1:
                print(f"[NEW350 Ep1] CoreARI={ev['CoreARI']:.6f}; historical Val59 ARI comparison intentionally disabled", flush=True)

            denom = max(1, successful_steps)
            means = {
                k: v / denom
                for k, v in sums.items()
            }

            # No NEW296/NEW350 cross-split per-epoch reference subtraction.

            row = {
                "Epoch": int(epoch),
                "CoreLR": float(core_lr),
                "GeoLR": float(geo_lr),
                **means,
                **ev,
                "TrainSecPerIt": float(train_spi),
                "ValSec": float(val_sec),
            }
            row["TrainSegLoss"] = __paper_meter.train_loss
            row["ValSegLoss"] = __paper_val_loss
            __paper_meter.finish_epoch(epoch, __paper_val_loss, ev["FinalARI"], core_train=means.get("Core"), geo_train=means.get("GeoTotal"), dspr_train=means.get("DSPR"))
            history.append(row)

            if float(ev["FinalARI"]) > best:
                best = float(ev["FinalARI"])
                best_epoch = int(epoch)
                save_checkpoint(
                    run_dir / "best_ari_model.pth",
                    gp,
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
                gp,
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
                    allow_nan=True,
                ),
                encoding="utf-8",
            )

            peak = (
                torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                if device.type == "cuda"
                else 0.0
            )

            if diagnostics:
                diag_text = (
                    f"Geo50={ev['Geometry50ARI']:.6f} "
                    f"Near={ev['NearARI']:.6f} "
                    f"Flux={ev['PureFluxARI']:.6f} "
                    f"DirCos={ev['DirCos']:.3f} "
                    f"Dist={ev['DistMAE']:.3f}px"
                )
            else:
                diag_text = "geometryDiag=skip"

            ref_text = ""

            print(
                f"Ep {epoch:02d}/{args.run_until} | "
                f"Final={ev['FinalARI']:.6f} "
                f"Core={ev['CoreARI']:.6f} "
                f"Use={ev['Use']:+.6f} | "
                f"APR-DSPR={means['DSPR']:.4f} "
                f"Aux={means['DSPR_aux']:.4f} "
                f"Ramp={means['DSPR_ramp']:.2f} "
                f"Beta={means['APR_beta']:.2f} | "
                f"Wrong(S/D)={means['APR_same_wrong_rate']:.3f}/{means['APR_diff_wrong_rate']:.3f} "
                f"Wmax(S/D)={means['APR_same_wmax']:.2f}/{means['APR_diff_wmax']:.2f} | "
                f"{diag_text} | "
                f"Train={train_spi:.3f}s/it Val={val_sec:.1f}s "
                f"Peak={peak:.2f}GB | Best={best:.6f}@Ep{best_epoch}"
                f"{ref_text}",
                flush=True,
            )

        # -------------------------------------------------------------------------
        # Final Full60 comparison
        # -------------------------------------------------------------------------
        hmap = {int(r["Epoch"]): r for r in history}

        def mean_key(epochs, key):
            return float(
                np.mean([float(hmap[e][key]) for e in epochs])
            )

        late12 = list(range(49, 61))
        late5 = list(range(56, 61))

        late12_final = mean_key(late12, "FinalARI")
        late12_core = mean_key(late12, "CoreARI")
        late12_use = late12_final - late12_core

        late5_final = mean_key(late5, "FinalARI")
        late5_core = mean_key(late5, "CoreARI")
        late5_use = late5_final - late5_core

        verdict = "FORMAL_NEW350_ABLATION__COMPARE_AGAINST_MATCHED_A2_EXTERNALLY"

        summary = {
            "version": VERSION,
            "run_dir": str(run_dir),
            "best_final": float(best),
            "best_epoch": int(best_epoch),
            "ep49_60_final": late12_final,
            "ep49_60_core": late12_core,
            "ep49_60_final_minus_core": late12_use,
            "late5_final": late5_final,
            "late5_core": late5_core,
            "late5_final_minus_core": late5_use,
            "last_dspr": float(history[-1]["DSPR"]),
            "last_dspr_aux": float(history[-1]["DSPR_aux"]),
            "last_same_count": float(history[-1]["DSPR_same_count"]),
            "last_diff_count": float(history[-1]["DSPR_diff_count"]),
            "verdict": verdict,
        }

        summary_path = run_dir / "summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

        print("=" * 178)
        print("GEOMETRY-PRIMARY + APR-DSPR FULL60 RESULT")
        print(f"Best Final                  : {best:.6f}@Ep{best_epoch}")
        print(
            f"Ep49-60 Final/Core          : "
            f"{late12_final:.6f} / {late12_core:.6f}"
        )
        print(f"Ep49-60 Final-Core          : {late12_use:+.6f}")
        print(
            f"Late5 Final/Core            : "
            f"{late5_final:.6f} / {late5_core:.6f}"
        )
        print(f"Late5 Final-Core            : {late5_use:+.6f}")
        print(
            f"Last APR-DSPR / aux         : "
            f"{history[-1]['DSPR']:.6f} / {history[-1]['DSPR_aux']:.6f}"
        )
        print(f"VERDICT                     : {verdict}")
        print(f"Saved                       : {summary_path}")
        print("=" * 178, flush=True)


    # =============================================================================
    # CLI
    # =============================================================================

    def parse_args():
        p = argparse.ArgumentParser(description=__doc__)

        p.add_argument("--root", default=r"D:\MTLUnet")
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
            "--shared-initial-state",
            dest="shared_initial_state",
            default=r"D:\MTLUnet\brc_sair_shared_init_seed3407.pth",
        )
        p.add_argument(
            "--reference-checkpoint",
            default=(
                r"D:\MTLUnet\unet_brc_geometry_primary_dspr_runs"
                r"\dspr_full60_20260920_144015\last_model.pth"
            ),
        )

        p.add_argument("--run-until", type=int, default=60)
        p.add_argument("--batch-size", type=int, default=3)
        p.add_argument("--seed", type=int, default=3407)
        p.add_argument("--device", default="cuda")

        # Exact old BRC / Geometry-primary protocol.
        p.add_argument("--lr", type=float, default=2.0e-4)
        p.add_argument("--min-lr", type=float, default=1.0e-6)
        p.add_argument("--weight-decay", type=float, default=3.0e-4)
        p.add_argument("--core-grad-clip", type=float, default=5.0)

        p.add_argument("--geo-lr", type=float, default=2.0e-4)
        p.add_argument("--geo-min-lr", type=float, default=1.0e-6)
        p.add_argument("--geo-weight-decay", type=float, default=3.0e-4)
        p.add_argument("--geo-grad-clip", type=float, default=5.0)

        p.add_argument("--radius", type=int, default=6)
        p.add_argument("--distance-match-sigma", type=float, default=0.60)
        p.add_argument("--near-sigma", type=float, default=0.75)
        p.add_argument("--flux-weight", type=float, default=0.20)

        p.add_argument("--lambda-direction", type=float, default=0.25)
        p.add_argument("--lambda-distance", type=float, default=0.50)
        p.add_argument("--lambda-boundary", type=float, default=1.00)

        # DSPR.
        p.add_argument(
            "--dspr-radii",
            type=int,
            nargs="+",
            default=[8, 16, 32, 64],
        )
        p.add_argument("--dspr-anchor-stride", type=int, default=8)
        p.add_argument("--dspr-tau", type=float, default=0.15)
        p.add_argument("--lambda-dspr", type=float, default=0.50)
        p.add_argument("--dspr-aux-ratio-cap", type=float, default=0.35)
        p.add_argument("--dspr-start-epoch", type=int, default=6)
        p.add_argument("--dspr-ramp-epochs", type=int, default=8)

        # Adaptive partition responsibility. Starts only after the original DSPR
        # ramp has completed.
        p.add_argument("--apr-start-epoch", type=int, default=10)
        p.add_argument("--apr-ramp-epochs", type=int, default=4)
        p.add_argument("--apr-beta-max", type=float, default=4.0)
        p.add_argument("--apr-gamma", type=float, default=1.5)

        p.add_argument("--diag-every", type=int, default=5)
        p.add_argument("--core-ep1-tolerance", type=float, default=0.003)

        p.add_argument("--self-test", action="store_true")
        p.add_argument("--real-smoke", action="store_true")

        return p.parse_args()






    # === TRAIN/VALIDATION PAPER LOSS: UNCHANGED OCT20 MONITOR IMPLEMENTATION ===

    #!/usr/bin/env python3
    # coding: utf-8
    """Observation only: epoch-wise BCE-with-logits + soft Dice on A4 final boundary logits.

    This is deliberately a single matched monitoring objective on Train280 and Val70,
    NOT the original A4 multi-term training objective, and NOT a Gate loss.  The
    normal original BRC/Geometry/DSPR/APR optimizer/loss functions are untouched.
    """

    import csv
    import json
    import math
    import os
    import random
    from pathlib import Path
    import numpy as np
    import torch
    import torch.nn.functional as F


    def per_sample_seg_loss(logits, targets):
        if not isinstance(logits, torch.Tensor):
            raise TypeError('Native A4 seg_logits must be a Tensor')
        if logits.ndim != 4 or logits.shape[1] != 1:
            raise ValueError(f'Expected A4 final logits [B,1,H,W], got {tuple(logits.shape)}')
        z = logits.detach().float()
        if not isinstance(targets, torch.Tensor):
            raise TypeError('Native dataset batch[mask] must be Tensor')
        y = targets.detach().to(device=z.device, dtype=torch.float32)
        if y.ndim == 3:
            y = y.unsqueeze(1)
        if z.shape != y.shape:
            raise ValueError(f'Logit/GT shapes differ: {tuple(z.shape)} vs {tuple(y.shape)}')
        if not torch.isfinite(z).all().item() or not torch.isfinite(y).all().item():
            raise RuntimeError('Non-finite segmentation logits or target')
        if torch.any((y < 0) | (y > 1)).item():
            raise RuntimeError('Mask outside [0,1]; refusing arbitrary normalization')
        n = z.shape[0]
        bce = F.binary_cross_entropy_with_logits(z, y, reduction='none').reshape(n, -1).mean(1)
        p = torch.sigmoid(z).reshape(n, -1)
        t = y.reshape(n, -1)
        soft_dice = 1.0 - (2.0 * (p * t).sum(1) + 1.0) / (p.sum(1) + t.sum(1) + 1.0)
        return (bce + soft_dice).detach()


    class PaperLossMeter:
        def __init__(self, run_dir, expected_train=280, expected_val=70):
            self.path = Path(run_dir) / 'paper_epoch_losses.csv'
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.expected_train = int(expected_train)
            self.expected_val = int(expected_val)
            self.rows = []
            self.epoch = None
            self.tr_sum = 0.0
            self.tr_n = 0
            self.val_sum = 0.0
            self.val_n = 0
            self.val_called = False

        def start_epoch(self, epoch):
            self.epoch = int(epoch)
            if self.epoch != len(self.rows) + 1:
                raise RuntimeError(f'Epoch monitor discontinuity: {self.epoch} vs {len(self.rows)+1}')
            self.tr_sum = 0.0
            self.tr_n = 0
            self.val_sum = 0.0
            self.val_n = 0
            self.val_called = False

        def add_train(self, logits, gt):
            if self.epoch is None or self.val_called:
                raise RuntimeError('Training monitor called outside training phase')
            with torch.no_grad():
                a = per_sample_seg_loss(logits, gt)
                self.tr_sum += float(a.sum().item())
                self.tr_n += int(a.numel())

        @torch.no_grad()
        def compute_val(self, model, val_loader, device, cfg):
            if self.val_called:
                raise RuntimeError('Duplicate validation loss collection in same epoch')
            if self.tr_n != self.expected_train:
                raise RuntimeError(f'Train samples counted {self.tr_n}; expected {self.expected_train}.')
            self.val_called = True
            self.val_sum = 0.0
            self.val_n = 0
            was_training = bool(model.training)
            py_rng, np_rng = random.getstate(), np.random.get_state()
            cpu_rng = torch.get_rng_state()
            gpu_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            try:
                model.eval()
                for batch in val_loader:
                    x = batch['image'].to(device, non_blocking=True)
                    y = batch['mask'].to(device, non_blocking=True)
                    with torch.autocast(device_type=device.type,
                                        enabled=(device.type == 'cuda' and bool(cfg.amp))):
                        out = model(x, None, None, assimilation_scale=1.0)
                    if not isinstance(out, dict) or 'seg_logits' not in out:
                        raise RuntimeError('Exact A4 final prediction out[seg_logits] missing')
                    a = per_sample_seg_loss(out['seg_logits'], y)
                    self.val_sum += float(a.sum().item())
                    self.val_n += int(a.numel())
            finally:
                model.train(was_training)
                random.setstate(py_rng)
                np.random.set_state(np_rng)
                torch.set_rng_state(cpu_rng)
                if gpu_rng is not None:
                    torch.cuda.set_rng_state_all(gpu_rng)
            if self.val_n != self.expected_val:
                raise RuntimeError(f'Val samples counted {self.val_n}; expected {self.expected_val}')
            return float(self.val_sum / self.val_n)

        @property
        def train_loss(self):
            if self.tr_n != self.expected_train:
                raise RuntimeError(f'Train count {self.tr_n} != {self.expected_train}')
            return float(self.tr_sum / self.tr_n)

        def finish_epoch(self, epoch, val_loss, final_ari, core_train=None, geo_train=None, dspr_train=None):
            if int(epoch) != self.epoch or self.val_n != self.expected_val or not self.val_called:
                raise RuntimeError('Incomplete/incorrect epoch monitor counts')
            if not math.isclose(float(val_loss), self.val_sum/self.val_n, rel_tol=1.e-6, abs_tol=1.e-6):
                raise RuntimeError('Val loss disagreement inside monitor')
            row = {'epoch':int(epoch),'train_loss':self.train_loss,
                   'val_loss':float(val_loss),'val_final_ari':float(final_ari),
                   'core_objective_train':None if core_train is None else float(core_train),
                   'geo_objective_train':None if geo_train is None else float(geo_train),
                   'dspr_train':None if dspr_train is None else float(dspr_train),
                   'train_samples':self.tr_n,'val_samples':self.val_n}
            self.rows.append(row)
            tmp=self.path.with_suffix('.csv.tmp')
            with tmp.open('w',newline='',encoding='utf-8-sig') as f:
                w=csv.DictWriter(f,fieldnames=list(row.keys()));w.writeheader();w.writerows(self.rows)
                f.flush();os.fsync(f.fileno())
            os.replace(tmp,self.path)
            print('[PAPER LOSS] Ep{:02d}/60 Train(BCE+SoftDice)={:.6f} Val(BCE+SoftDice)={:.6f} ValARI={:.6f} | N={}/{}'.format(
                  row['epoch'],row['train_loss'],row['val_loss'],row['val_final_ari'],self.tr_n,self.val_n),flush=True)
            return row

    return _SimpleNamespace(**locals())
agcs=_group_agcs()
del _group_agcs
# ==== END ORIGINAL agcs COMPONENT ====

# Compatibility alias for the original synthetic self-test class assignment.
# The value is exactly the original AGCS FOUR_CONNECTED constant.
FOUR_CONNECTED = agcs.FOUR_CONNECTED
