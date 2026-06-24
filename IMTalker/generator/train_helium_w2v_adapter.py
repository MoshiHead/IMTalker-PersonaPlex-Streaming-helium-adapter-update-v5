"""Train HeliumToWav2VecFrontendAdapter from scratch against a Wav2Vec2-base-960h teacher.

Two-phase schedule (matches the ``phase1``/``phase2`` checkpoint naming
already used by the live streaming pipeline, e.g.
``phase2_best_wav2vec_final_loss.pt``):

  phase1 -- "frontend" warmup: supervise only on the Wav2Vec2 projected-frontend
            regression target (MSE + cosine). Fast, stable, gets the adapter
            into the right output manifold.
  phase2 -- "wav2vec_final" fine-tune: additionally pass the adapter's own
            frontend prediction through the *frozen* Wav2Vec2 encoder
            (``Wav2VecModel.encode_from_projected_frontend``) and match the
            real encoder's final hidden states. This is what the live engine
            actually consumes (``StudioNativeLiveAdapter.forward_single``), so
            it is the metric used to pick the deployed checkpoint.

Usage:
    # Phase 1: train from scratch
    python train_helium_w2v_adapter.py --phase phase1 \
        --train_manifest .../train_manifest.txt --val_manifest .../val_manifest.txt \
        --cache_dir ... --output_dir .../exp1 --epochs 20

    # Phase 2: continue from the best phase-1 checkpoint, add the final-hidden loss
    python train_helium_w2v_adapter.py --phase phase2 \
        --init_from .../exp1/phase1_best_frontend_loss.pt \
        --train_manifest ... --val_manifest ... --cache_dir ... --output_dir .../exp1 --epochs 20

    # Resume an interrupted run (same phase, full optimizer/scaler/step state)
    python train_helium_w2v_adapter.py --phase phase2 --resume .../exp1/phase2_last.pt ...

    # Evaluate a checkpoint only
    python train_helium_w2v_adapter.py --eval_only --resume .../exp1/phase2_best_wav2vec_final_loss.pt \
        --val_manifest ... --cache_dir ...

Multi-GPU: launch with torchrun for DistributedDataParallel, e.g.
    torchrun --nproc_per_node=4 train_helium_w2v_adapter.py ...
Falls back to single-GPU/CPU automatically when not launched under torchrun.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

ROOT = Path(__file__).resolve().parent.parent  # IMTalker/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from generator.adapter_checkpoint import build_adapter_from_payload, load_checkpoint, save_checkpoint  # noqa: E402
from generator.adapter_dataset import HeliumWav2VecWindowDataset, collate_windows  # noqa: E402
from generator.helium_w2v_frontend_adapter import HeliumToWav2VecFrontendAdapter  # noqa: E402
from generator.wav2vec2 import Wav2VecModel  # noqa: E402

PHASE_METRIC = {
    "phase1": "frontend_loss",
    "phase2": "wav2vec_final_loss",
}


# ---------------------------------------------------------------------------
# Distributed helpers
# ---------------------------------------------------------------------------

def setup_distributed() -> tuple[int, int, int, torch.device]:
    """Returns (rank, world_size, local_rank, device). No-op single-process if not under torchrun."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank, local_rank = 0, 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return rank, world_size, local_rank, device


def is_main_process(rank: int) -> bool:
    return rank == 0


def cleanup_distributed(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Model / data / teacher construction
# ---------------------------------------------------------------------------

def build_model(args: argparse.Namespace) -> HeliumToWav2VecFrontendAdapter:
    return HeliumToWav2VecFrontendAdapter(
        num_blocks=args.num_blocks,
        conv_kernel=args.conv_kernel,
        ffn_mult=args.ffn_mult,
        dropout=args.dropout,
        pos_kernel=args.pos_kernel,
        causal=args.causal,
        layer_scale_init=args.layer_scale_init,
    )


def build_dataloaders(args: argparse.Namespace, rank: int, world_size: int):
    train_loader = val_loader = None
    if args.train_manifest:
        train_ds = HeliumWav2VecWindowDataset(args.train_manifest, cache_dir=args.cache_dir)
        sampler = (
            DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
            if world_size > 1
            else None
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=args.num_workers,
            collate_fn=collate_windows,
            drop_last=True,
            pin_memory=True,
            persistent_workers=args.num_workers > 0,
        )
    if args.val_manifest:
        val_ds = HeliumWav2VecWindowDataset(args.val_manifest, cache_dir=args.cache_dir)
        val_loader = DataLoader(
            val_ds,
            batch_size=args.val_batch_size or args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_windows,
            pin_memory=True,
        )
    return train_loader, val_loader


def build_teacher(wav2vec_model_path: str, device: torch.device) -> Wav2VecModel:
    teacher = Wav2VecModel.from_pretrained(wav2vec_model_path, local_files_only=True).eval().to(device).float()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def feature_loss(pred: torch.Tensor, target: torch.Tensor, cosine_weight: float) -> tuple[torch.Tensor, dict]:
    mse = F.mse_loss(pred, target)
    cos = (1.0 - F.cosine_similarity(pred, target, dim=-1)).mean()
    total = mse + cosine_weight * cos
    return total, {"mse": float(mse.detach()), "cosine": float(cos.detach())}


def compute_batch_loss(
    model,
    teacher: Wav2VecModel | None,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    phase: str,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict]:
    helium = batch["helium"].to(device, non_blocking=True)
    frontend_target = batch["frontend"].to(device, non_blocking=True)
    target_len = frontend_target.shape[1]

    frontend_pred = model(helium, target_len=target_len)
    frontend_loss, frontend_metrics = feature_loss(frontend_pred, frontend_target, args.cosine_loss_weight)

    total = args.frontend_loss_weight * frontend_loss
    metrics = {"frontend_loss": float(frontend_loss.detach()), **{f"frontend_{k}": v for k, v in frontend_metrics.items()}}

    if phase == "phase2":
        final_target = batch["final"].to(device, non_blocking=True)
        final_pred = teacher.encode_from_projected_frontend(frontend_pred).last_hidden_state
        final_loss, final_metrics = feature_loss(final_pred, final_target, args.cosine_loss_weight)
        total = total + args.final_loss_weight * final_loss
        metrics["wav2vec_final_loss"] = float(final_loss.detach())
        metrics.update({f"final_{k}": v for k, v in final_metrics.items()})

    metrics["total_loss"] = float(total.detach())
    return total, metrics


# ---------------------------------------------------------------------------
# LR schedule (pure function of step -> deterministic across resume)
# ---------------------------------------------------------------------------

def lr_lambda(step: int, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


class CsvLogger:
    def __init__(self, path: Path, fieldnames: list[str]):
        self.path = path
        self.fieldnames = fieldnames
        is_new = not path.is_file()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(path, "a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._f, fieldnames=fieldnames)
        if is_new:
            self._writer.writeheader()
            self._f.flush()

    def log(self, row: dict) -> None:
        self._writer.writerow({k: row.get(k, "") for k in self.fieldnames})
        self._f.flush()

    def close(self) -> None:
        self._f.close()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@torch.no_grad()
def validate(model, teacher, val_loader, device, phase, args) -> dict:
    model.eval()
    sums: dict[str, float] = {}
    n = 0
    for batch in val_loader:
        _total, metrics = compute_batch_loss(model, teacher, batch, device, phase, args)
        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + v
        n += 1
    model.train()
    return {k: v / max(1, n) for k, v in sums.items()}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--phase", choices=["phase1", "phase2"], default="phase1")
    parser.add_argument("--train_manifest", default="")
    parser.add_argument("--val_manifest", default="")
    parser.add_argument("--cache_dir", default="", help="Root used to resolve relative shard paths in manifests")
    parser.add_argument("--output_dir", required=True)

    # Architecture (only used when starting a model from scratch, i.e. no --resume/--init_from)
    parser.add_argument("--num_blocks", type=int, default=6)
    parser.add_argument("--conv_kernel", type=int, default=7)
    parser.add_argument("--ffn_mult", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--pos_kernel", type=int, default=31)
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--layer_scale_init", type=float, default=1e-6)

    # Optimization
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--val_batch_size", type=int, default=0, help="0 -> reuse --batch_size")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=500)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--frontend_loss_weight", type=float, default=1.0)
    parser.add_argument("--final_loss_weight", type=float, default=1.0)
    parser.add_argument("--cosine_loss_weight", type=float, default=0.1)
    parser.add_argument("--amp_dtype", choices=["no", "fp16", "bf16"], default="bf16")
    parser.add_argument("--seed", type=int, default=42)

    # Checkpointing / logging
    parser.add_argument("--resume", default="", help="Full-state resume: same phase, restores optimizer/scaler/step")
    parser.add_argument("--init_from", default="", help="Weights-only init (e.g. phase1 best -> phase2 start)")
    parser.add_argument("--val_every_steps", type=int, default=500)
    parser.add_argument("--save_every_steps", type=int, default=500)
    parser.add_argument("--log_every_steps", type=int, default=50)
    parser.add_argument("--eval_only", action="store_true")

    parser.add_argument("--wav2vec_model_path", required=True)

    args = parser.parse_args()

    rank, world_size, local_rank, device = setup_distributed()
    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    output_dir = Path(args.output_dir)
    if is_main_process(rank):
        output_dir.mkdir(parents=True, exist_ok=True)

    val_metric_name = PHASE_METRIC[args.phase]

    # --- Model ---------------------------------------------------------
    start_epoch, global_step, best_val_loss = 0, 0, float("inf")
    optimizer_state = None
    scaler_state = None

    # Only used as a fallback to rebuild pre-"model_config" checkpoints; current
    # checkpoints are self-describing (HeliumToWav2VecFrontendAdapter.config_dict()),
    # so the CLI architecture flags above are otherwise ignored on resume/init_from.
    arch_fallback_kwargs = dict(
        num_blocks=args.num_blocks,
        conv_kernel=args.conv_kernel,
        ffn_mult=args.ffn_mult,
        dropout=args.dropout,
        pos_kernel=args.pos_kernel,
        causal=args.causal,
        layer_scale_init=args.layer_scale_init,
    )

    if args.resume:
        payload = load_checkpoint(args.resume)
        model = build_adapter_from_payload(payload, fallback_kwargs=arch_fallback_kwargs)
        start_epoch = int(payload.get("epoch", 0))
        global_step = int(payload.get("global_step", 0))
        best_val_loss = float(payload.get("best_val_loss", float("inf")))
        optimizer_state = payload.get("optimizer")
        scaler_state = payload.get("scaler")
        if is_main_process(rank):
            print(f"[train] resumed from {args.resume}: epoch={start_epoch} step={global_step} best={best_val_loss:.6f}")
    elif args.init_from:
        payload = load_checkpoint(args.init_from)
        model = build_adapter_from_payload(payload, fallback_kwargs=arch_fallback_kwargs)
        if is_main_process(rank):
            print(f"[train] initialized weights from {args.init_from} (fresh optimizer/step for phase={args.phase})")
    else:
        model = build_model(args)
        if is_main_process(rank):
            print(f"[train] built {model.__class__.__name__} from scratch: {model.config_dict()}")

    model = model.to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])

    teacher = build_teacher(args.wav2vec_model_path, device) if args.phase == "phase2" else None

    # --- Data ------------------------------------------------------------
    train_loader, val_loader = build_dataloaders(args, rank, world_size)
    if args.eval_only:
        if val_loader is None:
            raise ValueError("--eval_only requires --val_manifest")
        metrics = validate(model, teacher, val_loader, device, args.phase, args)
        if is_main_process(rank):
            print(f"[eval] phase={args.phase} " + " ".join(f"{k}={v:.6f}" for k, v in sorted(metrics.items())))
        cleanup_distributed(world_size)
        return

    if train_loader is None:
        raise ValueError("Training requires --train_manifest (or pass --eval_only)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)

    amp_dtype = {"no": None, "fp16": torch.float16, "bf16": torch.bfloat16}[args.amp_dtype]
    use_scaler = args.amp_dtype == "fp16"
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)
    if use_scaler and scaler_state is not None:
        scaler.load_state_dict(scaler_state)

    total_steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: lr_lambda(s, args.warmup_steps, total_steps)
    )
    # LambdaLR re-derives the multiplier purely from `last_epoch` (== step count
    # here), so fast-forwarding it on resume is a single attribute set, not a
    # saved/restored state blob.
    scheduler.last_epoch = global_step

    train_log = val_log = None
    if is_main_process(rank):
        train_log = CsvLogger(
            output_dir / f"{args.phase}_train_log.csv",
            ["step", "epoch", "lr", "total_loss", "frontend_loss", "wav2vec_final_loss"],
        )
        val_log = CsvLogger(
            output_dir / f"{args.phase}_val_log.csv",
            ["step", "epoch", "total_loss", "frontend_loss", "wav2vec_final_loss"],
        )

    def maybe_save(tag: str, val_metrics: dict | None, epoch: int) -> None:
        if not is_main_process(rank):
            return
        save_checkpoint(
            output_dir / f"{args.phase}_{tag}.pt",
            model=model,
            phase=args.phase,
            epoch=epoch,
            global_step=global_step,
            best_val_loss=best_val_loss,
            val_metric_name=val_metric_name,
            optimizer=optimizer,
            scaler=scaler,
            train_args=vars(args),
        )

    if is_main_process(rank):
        print(
            f"[train] phase={args.phase} world_size={world_size} batch_size={args.batch_size} "
            f"steps/epoch={len(train_loader)} total_steps={total_steps} val_metric={val_metric_name}",
            flush=True,
        )

    model.train()
    t0 = time.perf_counter()
    for epoch in range(start_epoch, args.epochs):
        if isinstance(train_loader.sampler, DistributedSampler):
            train_loader.sampler.set_epoch(epoch)

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss, metrics = compute_batch_loss(model, teacher, batch, device, args.phase, args)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
            scheduler.step()
            global_step += 1

            if is_main_process(rank) and global_step % args.log_every_steps == 0:
                elapsed = time.perf_counter() - t0
                lr_now = scheduler.get_last_lr()[0]
                print(
                    f"[train] step={global_step} epoch={epoch} lr={lr_now:.2e} "
                    + " ".join(f"{k}={v:.6f}" for k, v in sorted(metrics.items()) if k != "total_loss")
                    + f" total_loss={metrics['total_loss']:.6f} elapsed={elapsed:.1f}s",
                    flush=True,
                )
                train_log.log({"step": global_step, "epoch": epoch, "lr": lr_now, **metrics})

            if val_loader is not None and global_step % args.val_every_steps == 0:
                val_metrics = validate(model, teacher, val_loader, device, args.phase, args)
                if is_main_process(rank):
                    print(
                        f"[val] step={global_step} epoch={epoch} "
                        + " ".join(f"{k}={v:.6f}" for k, v in sorted(val_metrics.items())),
                        flush=True,
                    )
                    val_log.log({"step": global_step, "epoch": epoch, **val_metrics})
                    cur = val_metrics.get(val_metric_name, val_metrics["total_loss"])
                    if cur < best_val_loss:
                        best_val_loss = cur
                        maybe_save(f"best_{val_metric_name}", val_metrics, epoch)
                        print(f"[val] new best {val_metric_name}={best_val_loss:.6f} -> checkpoint saved", flush=True)
                if world_size > 1:
                    dist.barrier()

            if global_step % args.save_every_steps == 0:
                maybe_save("last", None, epoch)

        maybe_save("last", None, epoch + 1)

    if val_loader is not None:
        val_metrics = validate(model, teacher, val_loader, device, args.phase, args)
        if is_main_process(rank):
            print(f"[val:final] " + " ".join(f"{k}={v:.6f}" for k, v in sorted(val_metrics.items())), flush=True)
            val_log.log({"step": global_step, "epoch": args.epochs, **val_metrics})
            cur = val_metrics.get(val_metric_name, val_metrics["total_loss"])
            if cur < best_val_loss:
                best_val_loss = cur
                maybe_save(f"best_{val_metric_name}", val_metrics, args.epochs)

    if is_main_process(rank):
        train_log.close()
        val_log.close()
        print(f"[train] done. best {val_metric_name}={best_val_loss:.6f}", flush=True)

    cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
