"""Targets per task, class weights and loss functions."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .config import num_node_classes, object_layout, task_class_names
from .models.triplet import NEG

IGNORE = -1


# ----------------------------------------------------------------------------- targets
class TargetBuilder:
    """Turns a batch + model output into the integer target of every prediction."""

    def __init__(self, cfg: dict):
        self.task = cfg["task"]["type"]
        group = torch.full((num_node_classes(cfg),), -1, dtype=torch.long)
        for gid, classes in enumerate(cfg["task"].get("edge_groups") or []):
            for c in classes:
                group[int(c)] = gid
        self.group_map = group
        self._dev_map: dict = {}
        tc = triplet_config(cfg)
        self.b_cls, self.q_cls, self.node_weight = tc["b_class"], tc["q_class"], tc["node_loss_weight"]
        self.l_cls = tc["b_lep_class"]
        self.refine_weight, self.rerank_weight = tc["refine_loss_weight"], tc["rerank_loss_weight"]
        self.pair_weight = float(tc.get("pair_loss_weight", 0.0))
        # task.triplet.candidate_loss: softmax (CE over each event's candidates, default) or bce (HyPER-style:
        # an independent binary target per candidate, summed over the event's candidates); applies to the
        # main, refine and rerank heads alike
        self.cand_loss = str(tc.get("candidate_loss", "softmax"))
        if self.cand_loss not in ("softmax", "bce"):
            raise ValueError(f"task.triplet.candidate_loss must be softmax or bce, got {self.cand_loss}")
        self.lep_col = object_layout(cfg)["lepton"] if self.task == "triplet" else None

    def pair_aux(self, batch, out: dict) -> torch.Tensor:
        """[P, 3] targets of the auxiliary pair head (model.pair_update), per unordered pair (i, j):
        same W (both W jets), same hadronic top (both in {b_had, W jets}), b_lep with the lepton."""
        i, j = out["aux_pair_nodes"]
        y = batch.y_node
        yi, yj = y[i], y[j]
        w = (yi == self.q_cls) & (yj == self.q_cls)
        had_i = (yi == self.b_cls) | (yi == self.q_cls)
        had_j = (yj == self.b_cls) | (yj == self.q_cls)
        if self.lep_col is not None:
            is_lep = batch.x[:, self.lep_col] > 0.5
            bl = ((yi == self.l_cls) & is_lep[j]) | ((yj == self.l_cls) & is_lep[i])
        else:
            bl = torch.zeros_like(w)
        return torch.stack([w, had_i & had_j, bl], dim=1).float()

    def _group_map(self, device):
        if device not in self._dev_map:
            self._dev_map[device] = self.group_map.to(device)
        return self._dev_map[device]

    def __call__(self, batch, out: dict) -> torch.Tensor:
        if self.task in ("node", "triplet"):
            return batch.y_node
        if self.task == "graph":
            return batch.y_graph
        pi, pj = out["pair_index"]
        yi, yj = batch.y_node[pi], batch.y_node[pj]
        gm = self._group_map(yi.device)
        gi, gj = gm[yi.clamp_min(0)], gm[yj.clamp_min(0)]
        target = ((gi == gj) & (gi >= 0)).long()
        target[(yi < 0) | (yj < 0)] = IGNORE
        return target

    def triplet(self, batch, out: dict) -> torch.Tensor:
        """Per event: id of the true (b, {q, q'}[, b_lep]) candidate.

        IGNORE unless the event has exactly 1 b, 2 q (and, with b_lep, 1 b_lep) jets.
        """
        y = batch.y_node
        B, M = batch.num_graphs, out["triplet_lookup"].size(0)
        local = torch.arange(y.numel(), device=y.device) - batch.ptr[batch.batch]
        dense = torch.full((B, M), -2, dtype=torch.long, device=y.device)
        dense[batch.batch, local] = y.long()
        is_b, is_q = (dense == self.b_cls).float(), (dense == self.q_cls).float()
        ok = (is_b.sum(1) == 1) & (is_q.sum(1) == 2)
        tb = is_b.argmax(1)
        tq = is_q.topk(2, dim=1).indices.sort(dim=1).values
        lookup = out["triplet_lookup"]
        if lookup.dim() == 4:  # quadruplet head: (b, q, q', b_lep)
            is_l = dense == self.l_cls
            ok = ok & (is_l.sum(1) == 1)
            target = lookup[tb, tq[:, 0], tq[:, 1], is_l.float().argmax(1)]
        else:
            target = lookup[tb, tq[:, 0], tq[:, 1]]
        return torch.where(ok & (target >= 0), target, torch.full_like(target, IGNORE))


    @staticmethod
    def rerank(tt: torch.Tensor, out: dict) -> torch.Tensor:
        """Position of the true triplet among the reranked top-k, IGNORE if it is not there."""
        hit = (out["rerank_cids"] == tt[:, None]) & out["rerank_valid"] & (tt[:, None] >= 0)
        return torch.where(hit.any(1), hit.float().argmax(1), torch.full_like(tt, IGNORE))


def triplet_decision(out: dict, tt: torch.Tensor) -> dict:
    """Final hadronic-top choice per event (reranker if present, else the triplet head).

    Returns combo id `c`, its probability `p`, the probability given to the true combo `p_true`
    (0 if the reranker never saw it), `correct`, and for the reranker the base head's
    `correct_base` and whether the truth was in the top k (`in_topk`).
    """
    tl = out["triplet_logits"]
    valid = tt >= 0
    pb = torch.softmax(tl, 1)
    pmax, c = pb.max(1)
    res = {"correct_base": (c == tt) & valid}
    if "rerank_logits" in out:
        pr = torch.softmax(out["rerank_logits"], 1)
        pmax, j = pr.max(1)
        c = out["rerank_cids"].gather(1, j[:, None])[:, 0]
        pos = TargetBuilder.rerank(tt, out)
        p_true = torch.where(pos >= 0, pr.gather(1, pos.clamp_min(0)[:, None])[:, 0], torch.zeros_like(pmax))
        res["in_topk"] = pos >= 0
    else:
        p_true = pb.gather(1, tt.clamp_min(0)[:, None])[:, 0]
    res.update(c=c, p=pmax, p_true=torch.where(valid, p_true, torch.full_like(p_true, float("nan"))),
               correct=(c == tt) & valid, valid=valid)
    return res


def triplet_config(cfg: dict) -> dict:
    """task.triplet with defaults taken from the physics section."""
    tc = dict(cfg["task"].get("triplet") or {})
    ph = cfg.get("physics") or {}
    tc.setdefault("b_class", ph.get("b_had_class", 1))
    tc.setdefault("q_class", ph.get("w_jet_class", 2))
    tc.setdefault("b_lep_class", ph.get("b_lep_class", 3))
    tc.setdefault("node_loss_weight", 1.0)
    tc.setdefault("with_b_lep", False)
    tc["refine_loss_weight"] = float(tc.get("refine_loss_weight", 0.5))
    tc["rerank_loss_weight"] = float(tc.get("rerank_loss_weight", 1.0))
    tc["b_class"], tc["q_class"], tc["b_lep_class"] = int(tc["b_class"]), int(tc["q_class"]), int(tc["b_lep_class"])
    tc["with_b_lep"] = bool(tc["with_b_lep"])
    tc["node_loss_weight"] = float(tc["node_loss_weight"])
    return tc


def batch_loss(out: dict, batch, criterion, targets: TargetBuilder):
    """Loss of one batch plus (correct, count) of the headline prediction, all on the device.

    node/edge/graph: criterion on the per-item logits; accuracy per node / pair / event.
    triplet: CE over each event's candidates + node_loss_weight * per-jet loss
             (+ refine_loss_weight * CE of the intermediate head, + rerank_loss_weight * CE over
             the reranked top-k);
             accuracy = fraction of events whose top-scoring candidate is the true one
             (hadronic top; with task.triplet.with_b_lep the full b, q, q', b_lep assignment).
    """
    logits = out["logits"].float()
    target = targets(batch, out)
    loss = criterion(logits, target)
    if "triplet_logits" not in out:
        valid = target >= 0
        return loss, ((logits.argmax(-1) == target) & valid).sum(), valid.sum(), {}
    tl = out["triplet_logits"]
    tt = targets.triplet(batch, out)
    valid = tt >= 0
    nv = valid.sum()
    def ce(logits, target):
        return F.cross_entropy(logits, target, ignore_index=IGNORE, reduction="sum") / (target >= 0).sum().clamp_min(1)

    def bce(logits, target):  # HyPER-style: an independent binary target per existing candidate
        ok = target >= 0
        exists = logits > NEG / 2                    # NEG marks candidate slots an event does not have
        onehot = torch.zeros_like(logits)
        rows = ok.nonzero(as_tuple=True)[0]
        onehot[rows, target[rows]] = 1.0
        per = F.binary_cross_entropy_with_logits(logits, onehot, reduction="none") * exists * ok[:, None]
        return per.sum() / ok.sum().clamp_min(1)

    cand = bce if targets.cand_loss == "bce" else ce  # the same loss for every candidate-scoring head
    t_loss = cand(tl, tt)
    for aux in out.get("triplet_logits_aux", []):     # refine: head A in the middle of the GNN
        t_loss = t_loss + targets.refine_weight * cand(aux, tt)
    if "rerank_logits" in out:                         # rerank: loss over the top-k hypotheses
        t_loss = t_loss + targets.rerank_weight * cand(out["rerank_logits"], targets.rerank(tt, out))
    if "aux_pair_logits" in out and targets.pair_weight > 0:  # Pairton-style pair targets
        t_loss = t_loss + targets.pair_weight * F.binary_cross_entropy_with_logits(
            out["aux_pair_logits"].float(), targets.pair_aux(batch, out))
    if targets.node_weight > 0:
        t_loss = t_loss + targets.node_weight * loss
    correct = triplet_decision(out, tt)["correct"].sum()
    node_valid = target >= 0
    node_stats = {"node_correct": ((logits.argmax(-1) == target) & node_valid).sum(),
                  "node_count": node_valid.sum(), "triplet_target": tt}
    return t_loss, correct, nv, node_stats


def target_counts(cfg: dict, stats: dict) -> np.ndarray | None:
    """Class frequencies of the training targets (edge task: not known in advance)."""
    task = cfg["task"]["type"]
    n = len(task_class_names(cfg))
    if task in ("node", "triplet"):
        return np.asarray(stats["node_class_counts"], np.float64)
    if task == "graph":
        gc = {int(k): v for k, v in (stats.get("graph_class_counts") or {}).items()}
        return np.asarray([gc.get(c, 0) for c in range(n)], np.float64)
    return None


def estimate_edge_counts(model, loader, targets: TargetBuilder, device, n_batches: int = 50) -> np.ndarray:
    counts = torch.zeros(2, dtype=torch.long)
    model.eval()
    with torch.no_grad():
        for i, b in enumerate(loader):
            if i >= n_batches:
                break
            b = b.to(device)
            t = targets(b, model(b))
            counts += torch.bincount(t[t >= 0].cpu(), minlength=2)[:2]
    return counts.numpy().astype(np.float64)


def class_weights(mode, counts: np.ndarray | None, n_classes: int) -> torch.Tensor | None:
    if mode is None:
        return None
    if isinstance(mode, (list, tuple)):
        if len(mode) != n_classes:
            raise ValueError("training.class_weights list length != number of classes")
        return torch.tensor(mode, dtype=torch.float32)
    if counts is None or counts.sum() == 0:
        return None
    freq = np.clip(counts, 1, None) / counts.sum()
    if mode == "balanced":
        w = 1.0 / freq
    elif mode == "sqrt_balanced":
        w = 1.0 / np.sqrt(freq)
    else:
        raise ValueError(f"unknown class_weights '{mode}'")
    w = w / (w * freq).sum()  # expected weight per sample = 1 -> loss scale unchanged
    return torch.tensor(w, dtype=torch.float32)


# ----------------------------------------------------------------------------- losses
class FocalLoss(nn.Module):
    """Multi-class focal loss (Lin et al. 2017) with optional class weights."""

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None,
                 label_smoothing: float = 0.0):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        valid = target != IGNORE
        logits, target = logits[valid], target[valid]
        if target.numel() == 0:
            return logits.sum() * 0.0
        ce = F.cross_entropy(logits, target, reduction="none", label_smoothing=self.label_smoothing)
        pt = torch.softmax(logits, -1).gather(1, target[:, None]).squeeze(1)
        loss = (1 - pt).pow(self.gamma) * ce
        if self.weight is not None:
            w = self.weight[target]
            return (loss * w).sum() / w.sum()
        return loss.mean()


def build_criterion(cfg: dict, weight: torch.Tensor | None) -> nn.Module:
    t = cfg["training"]
    if t.get("loss", "ce") == "focal":
        return FocalLoss(t.get("focal_gamma", 2.0), weight, t.get("label_smoothing", 0.0))
    return nn.CrossEntropyLoss(weight=weight, ignore_index=IGNORE,
                               label_smoothing=float(t.get("label_smoothing", 0.0)))
