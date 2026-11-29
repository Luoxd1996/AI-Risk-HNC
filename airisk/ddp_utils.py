from __future__ import annotations

import os

import torch
import torch.distributed as dist


def init_distributed() -> tuple[int, int, int, bool]:
    """Return (rank, local_rank, world_size, is_distributed)."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group(
            backend="nccl",
            device_id=torch.device(f"cuda:{local_rank}"),
        )
        torch.cuda.set_device(local_rank)
        return rank, local_rank, world_size, True
    return 0, 0, 1, False


def cleanup_distributed(is_distributed: bool) -> None:
    if is_distributed and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    return rank == 0


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def model_state_dict(model: torch.nn.Module) -> dict:
    return unwrap_model(model).state_dict()


def gather_survival_batch(
    patient_ids: list[str],
    risks: torch.Tensor,
    events: torch.Tensor,
    times: torch.Tensor,
) -> tuple[list[str], torch.Tensor, torch.Tensor, torch.Tensor]:
    """All-gather scan-level batch for global Cox loss (local risks keep grad)."""
    if not dist.is_initialized():
        return patient_ids, risks, events.to(risks.device), times.to(risks.device)

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    events = events.to(risks.device)
    times = times.to(risks.device)

    risks_gather = [torch.zeros_like(risks) for _ in range(world_size)]
    dist.all_gather(risks_gather, risks.detach())
    risks_gather[rank] = risks
    risks_cat = torch.cat(risks_gather, dim=0)

    events_gather = [torch.zeros_like(events) for _ in range(world_size)]
    times_gather = [torch.zeros_like(times) for _ in range(world_size)]
    dist.all_gather(events_gather, events)
    dist.all_gather(times_gather, times)
    events_cat = torch.cat(events_gather, dim=0)
    times_cat = torch.cat(times_gather, dim=0)

    gathered_ids: list[list[str] | None] = [None] * world_size
    dist.all_gather_object(gathered_ids, patient_ids)
    patient_ids_cat = [pid for part in gathered_ids if part is not None for pid in part]
    return patient_ids_cat, risks_cat, events_cat, times_cat
