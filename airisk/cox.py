"""Negative Cox partial log-likelihood (Breslow or Efron ties) and Harrell's C-index."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

try:
    from sksurv.metrics import concordance_index_censored
except ImportError:  # same index from lifelines
    from lifelines.utils import concordance_index

    def concordance_index_censored(event_indicator, event_time, estimate, tied_tol=1e-08):
        return (concordance_index(np.asarray(event_time), -np.asarray(estimate), np.asarray(event_indicator)),)


def aggregate_patient_risks(
    patient_ids: list[str],
    risks: Tensor,
    events: Tensor,
    times: Tensor,
) -> tuple[list[str], Tensor, Tensor, Tensor]:
    """Mean risk per patient (patients with several CT scans)."""
    grouped: dict[str, list[int]] = defaultdict(list)
    for i, pid in enumerate(patient_ids):
        grouped[pid].append(i)

    agg_ids, agg_risks, agg_events, agg_times = [], [], [], []
    for pid, idxs in grouped.items():
        agg_ids.append(pid)
        agg_risks.append(risks[idxs].mean())
        agg_events.append(events[idxs][0])
        agg_times.append(times[idxs][0])
    return agg_ids, torch.stack(agg_risks), torch.stack(agg_events), torch.stack(agg_times)


class SurvivalLoss(nn.Module):
    """Negative Cox partial log-likelihood, averaged over events."""

    def __init__(self, ties: str = "breslow"):
        super().__init__()
        self.ties = ties

    def forward(self, logits, status, time, eps: float = 1e-12):
        if not logits.requires_grad:
            raise RuntimeError("logits.requires_grad=False - logits must come from the model output")
        if logits.dim() > 1:
            logits = logits.squeeze(-1)
        original_logits = logits + 0.0

        mask = torch.isfinite(logits) & torch.isfinite(time)
        if not mask.any():
            return original_logits.sum() * 0.0
        logits, status, time = logits[mask], status[mask], time[mask]
        if status.sum() == 0:
            return original_logits.sum() * 0.0

        loss, n_events = self._cox_nll(logits, status, time, eps, original_logits)
        return loss / (float(n_events) + eps)

    def _cox_nll(self, logits, status, time, eps: float, original_logits):
        order = torch.argsort(time, descending=True)
        x = logits[order]
        e = status[order].long()
        t = time[order]

        exp_x = torch.exp(x)
        cum_exp = torch.cumsum(exp_x, dim=0)

        _, counts = torch.unique_consecutive(t, return_counts=True)
        ends = torch.cumsum(counts, dim=0) - 1
        starts = ends - counts + 1

        n_events = int(e.sum().item())
        if n_events == 0:
            return original_logits.sum() * 0.0, 0

        total_nll = None
        for s, ed in zip(starts.tolist(), ends.tolist()):
            e_seg = e[s : ed + 1]
            m = int(e_seg.sum().item())
            if m == 0:
                continue
            x_events_sum = x[s : ed + 1][e_seg.bool()].sum()
            denom = cum_exp[ed] + eps
            if m == 1:
                nll = -(x_events_sum - torch.log(denom))
            elif self.ties == "efron":
                exp_x_events_sum = exp_x[s : ed + 1][e_seg.bool()].sum()
                logs = [torch.log(denom - (l / m) * exp_x_events_sum + eps) for l in range(m)]
                nll = -(x_events_sum - torch.stack(logs).sum())
            else:  # Breslow
                nll = -(x_events_sum - m * torch.log(denom))
            total_nll = nll if total_nll is None else total_nll + nll

        if total_nll is None:
            return original_logits.sum() * 0.0, 0
        return total_nll, n_events


def survival_c_index(logits, status, time, patient_ids=None):
    """Harrell's C-index; with patient_ids, scan risks are averaged per patient first."""
    risk_scores = logits.detach().cpu().numpy() if isinstance(logits, torch.Tensor) else np.asarray(logits)
    risk_scores = risk_scores.flatten()
    status = (status.detach().cpu().numpy() if isinstance(status, torch.Tensor) else np.asarray(status)).astype(bool)
    time = time.detach().cpu().numpy() if isinstance(time, torch.Tensor) else np.asarray(time)

    if patient_ids is not None:
        patient_ids = np.array(patient_ids).flatten()
        unique_patients = np.unique(patient_ids)
        rs, st, tm = [], [], []
        for patient_id in unique_patients:
            m = patient_ids == patient_id
            rs.append(np.mean(risk_scores[m]))
            st.append(status[m][0])
            tm.append(time[m][0])
        risk_scores, status, time = np.array(rs), np.array(st), np.array(tm)

    if len(np.unique(status)) < 2:
        return float("nan")
    result = concordance_index_censored(status, time, risk_scores, tied_tol=1e-08)
    return float(result[0]) if isinstance(result, tuple) else float(result)
