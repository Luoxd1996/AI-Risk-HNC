"""Step 4: train the 3D Deep Cox network on the RADCURE training cohort (scripts/train.sh has the settings of the released model).

Each epoch: one CT + mask patch per sampled scan (central patch +- jitter, nnU-Net-style augmentation), Cox partial
log-likelihood on the batch gathered over all GPUs (risks averaged per patient). Validation after every epoch on the
RADCURE validation cohort (central patch); C-index overall and in the HPV-positive OPC subsets is logged only.
The released model is the checkpoint of the last epoch (checkpoint_epoch_100.pth); checkpoint_best.pth (highest
validation C-index) is kept for reference and was not used.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from airisk.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SAVE_EVERY,
    DEFAULT_VAL_BATCH_SIZE,
    DEFAULT_WEIGHT_DECAY,
    NUM_WORKERS,
    PLANS_JSON,
    RANDOM_SEED,
    TARGET_SPACING,
)
from airisk.cox import SurvivalLoss, aggregate_patient_risks, survival_c_index
from airisk.dataset import PfsCoxDataset, collate_batch
from airisk.ddp_utils import (
    cleanup_distributed,
    gather_survival_batch,
    init_distributed,
    is_main_process,
    model_state_dict,
    unwrap_model,
)
from airisk.model import build_survival_model
from airisk.sampling import build_weighted_sampler, balanced_sampling_weights, summarize_sample_weights


def log(msg: str, rank: int) -> None:
    if is_main_process(rank):
        print(msg, flush=True)


def set_seed(seed: int, rank: int) -> None:
    seed = seed + rank
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def patient_phenotype_groups(df: pd.DataFrame) -> dict[str, str]:
    _, groups = balanced_sampling_weights(df)
    return dict(zip(df["patient_id"].astype(str), groups.astype(str)))


def _subset_c_index(patient_ids, risks, events, times, keep: set[str]) -> dict:
    idx = [i for i, pid in enumerate(patient_ids) if pid in keep]
    if not idx:
        return {"c_index": float("nan"), "n_patients": 0, "n_events": 0}
    sub_ids = [patient_ids[i] for i in idx]
    return {
        "c_index": survival_c_index(risks[idx], events[idx], times[idx], patient_ids=sub_ids),
        "n_patients": len(set(sub_ids)),
        "n_events": int(events[idx].sum().item()),
    }


@torch.no_grad()
def evaluate_crop_loader(model, loader: DataLoader, device: torch.device, rank: int = 0,
                         phenotype_groups: dict[str, str] | None = None) -> dict:
    """Validation: one central patch per scan."""
    eval_model = unwrap_model(model).eval()
    all_risks, all_events, all_times, all_patient_ids = [], [], [], []
    n_batches = len(loader)
    for batch_idx, batch in enumerate(loader, start=1):
        all_risks.append(eval_model(batch["image"].to(device, non_blocking=True)).detach().cpu())
        all_events.append(batch["event"])
        all_times.append(batch["time"])
        all_patient_ids.extend(batch["patient_id"])
        if batch_idx == 1 or batch_idx % 5 == 0 or batch_idx == n_batches:
            log(f"  val [{batch_idx}/{n_batches}]", rank)

    logits, status, time_ = torch.cat(all_risks), torch.cat(all_events), torch.cat(all_times)
    out = {
        "c_index": survival_c_index(logits, status, time_, patient_ids=all_patient_ids),
        "n_scans": len(all_patient_ids),
        "n_patients": len(set(all_patient_ids)),
        "n_events": int(status.sum().item()),
    }
    if phenotype_groups:
        hn = _subset_c_index(all_patient_ids, logits, status, time_,
                             {p for p, g in phenotype_groups.items() if g == "opc_hpv_low_py"})
        opc = _subset_c_index(all_patient_ids, logits, status, time_,
                              {p for p, g in phenotype_groups.items() if g in ("opc_hpv_low_py", "opc_hpv")})
        out.update({
            "c_index_opc_hpv_low_py": hn["c_index"], "n_opc_hpv_low_py": hn["n_patients"],
            "n_events_opc_hpv_low_py": hn["n_events"],
            "c_index_opc_hpv": opc["c_index"], "n_opc_hpv": opc["n_patients"], "n_events_opc_hpv": opc["n_events"],
        })
    return out


def train_one_epoch(model, loader: DataLoader, optimizer, loss_fn: SurvivalLoss, device: torch.device, epoch: int,
                    sampler, rank: int) -> float:
    model.train()
    if sampler is not None and hasattr(sampler, "set_epoch"):
        sampler.set_epoch(epoch)
    losses = []
    zero_loss_batches = 0
    n_batches = len(loader)
    optimizer.zero_grad(set_to_none=True)
    for batch_idx, batch in enumerate(loader, start=1):
        risks = model(batch["image"].to(device, non_blocking=True))
        g_ids, g_risks, g_events, g_times = gather_survival_batch(batch["patient_id"], risks, batch["event"],
                                                                  batch["time"])
        _, agg_risk, agg_event, agg_time = aggregate_patient_risks(g_ids, g_risks, g_events, g_times)
        loss = loss_fn(agg_risk, agg_event.to(device), agg_time.to(device))
        loss_val = float(loss.item())
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        losses.append(loss_val)
        if loss_val == 0.0:
            zero_loss_batches += 1
        if is_main_process(rank):
            suffix = f" pts={len(agg_risk)} events={int(agg_event.sum().item())}" if loss_val == 0.0 else ""
            log(f"  train [{batch_idx}/{n_batches}] loss={loss_val:.4f}{suffix}", rank)

    mean_loss = float(np.mean(losses)) if losses else float("nan")
    if zero_loss_batches:
        log(f"  note: {zero_loss_batches}/{n_batches} batches had no event (loss = 0)", rank)
    if dist.is_initialized():
        loss_tensor = torch.tensor(mean_loss, device=device)
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
        mean_loss = float(loss_tensor.item() / dist.get_world_size())
    return mean_loss


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, required=True, help="split train / val (scripts/make_manifest.py)")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--plans", type=Path, default=PLANS_JSON)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--save-every", type=int, default=DEFAULT_SAVE_EVERY, help="checkpoint_epoch_XXX.pth every N")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="per GPU")
    ap.add_argument("--val-batch-size", type=int, default=DEFAULT_VAL_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    ap.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    ap.add_argument("--val-num-workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    ap.add_argument("--ties", default="breslow", choices=["breslow", "efron"])
    ap.add_argument("--crop-jitter", type=int, default=30, help="random shift of the central patch (voxels)")
    ap.add_argument("--augment", default="nnunet_ct", choices=["none", "nnunet_ct"])
    ap.add_argument("--sample-strategy", default="balanced", choices=["none", "balanced"],
                    help="balanced: HPV-positive OPC <= 10 pack-years x2.0, other HPV-positive OPC x1.5, others x1.0")
    args = ap.parse_args()

    rank, local_rank, world_size, is_distributed = init_distributed()
    try:
        mp.set_sharing_strategy("file_system")
    except RuntimeError:
        pass
    set_seed(args.seed, rank)
    if is_main_process(rank):
        args.output_dir.mkdir(parents=True, exist_ok=True)
    if is_distributed:
        dist.barrier()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    train_ds = PfsCoxDataset(args.manifest, split="train", training=True, crop_jitter=args.crop_jitter,
                             augment=args.augment)
    if args.sample_strategy != "none":
        train_sampler = build_weighted_sampler(train_ds.df, strategy=args.sample_strategy, num_replicas=world_size,
                                               rank=rank, seed=args.seed)
        if is_main_process(rank):
            summary = summarize_sample_weights(train_ds.df, args.sample_strategy)
            frac = {k: round(v, 3) for k, v in summary["expected_draw_frac"].items()}
            log(f"Sampling {summary['strategy']} | counts={summary['counts']} | expected_draw_frac={frac}", rank)
    elif is_distributed:
        train_sampler = DistributedSampler(train_ds, shuffle=True)
    else:
        train_sampler = None
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=train_sampler is None,
                              sampler=train_sampler, num_workers=args.num_workers, collate_fn=collate_batch,
                              pin_memory=False, persistent_workers=False, drop_last=True)

    val_ds = val_groups = None
    if is_main_process(rank):
        val_ds = PfsCoxDataset(args.manifest, split="val", training=False, crop_jitter=args.crop_jitter)
        val_groups = patient_phenotype_groups(val_ds.df)
        n_hn = sum(g == "opc_hpv_low_py" for g in val_groups.values())
        n_opc = sum(g in ("opc_hpv_low_py", "opc_hpv") for g in val_groups.values())
        log(f"Val phenotype subsets: HPV+ OPC <=10 PY={n_hn} | HPV+ OPC={n_opc} / {len(val_ds)}", rank)

    log(f"Training on {world_size} GPU(s) | backbone=nnunet | effective batch={args.batch_size * world_size} "
        f"| val=central patch | input=CT+mask | augment={args.augment} | sample={args.sample_strategy} "
        f"| from_scratch=True", rank)
    log("Cox loss on global batch (all_gather)", rank)

    model = build_survival_model(args.plans, input_channels=2).to(device)
    if is_distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = SurvivalLoss(ties=args.ties).to(device)

    history_path = args.output_dir / "train_history.csv"
    best_ci = -1.0
    best_path = args.output_dir / "checkpoint_best.pth"
    if is_main_process(rank):
        config = {**vars(args), "world_size": world_size, "input_channels": 2,
                  "patch_size_zyx": list(train_ds.patch_size), "target_spacing_zyx": list(TARGET_SPACING)}
        (args.output_dir / "train_config.json").write_text(json.dumps(config, indent=2, default=str))

    try:
        for epoch in range(1, args.epochs + 1):
            log(f"Epoch {epoch:03d} training...", rank)
            t_train = time.perf_counter()
            train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device, epoch, train_sampler, rank)
            train_sec = time.perf_counter() - t_train
            if is_distributed:
                dist.barrier()

            if is_main_process(rank):
                val_loader = DataLoader(val_ds, batch_size=args.val_batch_size, shuffle=False,
                                        num_workers=args.val_num_workers, collate_fn=collate_batch,
                                        pin_memory=device.type == "cuda" and args.val_num_workers > 0,
                                        persistent_workers=False)
                log(f"Epoch {epoch:03d} train done in {train_sec:.0f}s, validating (central patch)...", rank)
                t_val = time.perf_counter()
                val = evaluate_crop_loader(model, val_loader, device, rank=rank, phenotype_groups=val_groups)
                val_sec = time.perf_counter() - t_val
                del val_loader
                row = {"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val.items()}}
                pd.DataFrame([row]).to_csv(history_path, mode="a", header=not history_path.exists(), index=False)
                log(f"Epoch {epoch:03d} | train {train_sec:.0f}s | val {val_sec:.0f}s | loss {train_loss:.4f} | "
                    f"val C-index {val['c_index']:.4f} ({val['n_patients']} pts, {val['n_events']} events) | "
                    f"HPV+OPC<=10PY {val.get('c_index_opc_hpv_low_py', float('nan')):.4f} "
                    f"({val.get('n_opc_hpv_low_py', 0)}/{val.get('n_events_opc_hpv_low_py', 0)}) | "
                    f"HPV+OPC {val.get('c_index_opc_hpv', float('nan')):.4f} "
                    f"({val.get('n_opc_hpv', 0)}/{val.get('n_events_opc_hpv', 0)})", rank)

                payload = {"epoch": epoch, "model_state": model_state_dict(model),
                           "optimizer_state": optimizer.state_dict(), "val_c_index": val["c_index"]}
                torch.save(payload, args.output_dir / "checkpoint_last.pth")
                light = {k: v for k, v in payload.items() if k != "optimizer_state"}
                if args.save_every > 0 and epoch % args.save_every == 0:
                    torch.save(light, args.output_dir / f"checkpoint_epoch_{epoch:03d}.pth")
                    log(f"  saved periodic checkpoint checkpoint_epoch_{epoch:03d}.pth", rank)
                if np.isfinite(val["c_index"]) and val["c_index"] > best_ci:
                    best_ci = val["c_index"]
                    torch.save(light, best_path)
            if is_distributed:
                dist.barrier()
        log(f"Best val C-index: {best_ci:.4f} | {best_path.name} (reference only; the released model is the last "
            f"epoch)", rank)
    finally:
        cleanup_distributed(is_distributed)


if __name__ == "__main__":
    main()
