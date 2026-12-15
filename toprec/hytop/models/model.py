"""Full model: raw features -> normalise -> build graph -> GNN -> task head."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import global_add_pool, global_max_pool, global_mean_pool

from ..config import (input_feature_names, kinematic_indices, object_layout, task_class_names,
                      validity_flag_features)
from .backbones import GNNBackbone
from .graph_builder import GraphBuilder
from .layers import MLP, EdgeNormalizer, FeatureNormalizer, mlp_norm
from .rerank import RerankHead, rerank_feature_names, rerank_features
from .triplet import NEG, FastQuadHead, HyperedgeFeedback, TripletHead, candidates, feature_names, triplet_features

POOLS = {"mean": global_mean_pool, "max": global_max_pool, "sum": global_add_pool}


class TopRecoModel(nn.Module):
    def __init__(self, cfg: dict, stats: dict | None = None):
        super().__init__()
        m = cfg["model"]
        self.task = cfg["task"]["type"]
        n_feat = len(input_feature_names(cfg))

        self.flag_features = validity_flag_features(cfg, stats)
        self.normalizer = FeatureNormalizer(n_feat, stats, clip=cfg["preprocessing"].get("clip"),
                                            flag_features=self.flag_features)
        # preprocessing.standardize: false -> HyPER-like inputs: features as stored (log-transformed where
        # configured), no standardisation and no clipping of node, edge or candidate features
        self.standardize = bool(cfg["preprocessing"].get("standardize", True))
        if not self.standardize:
            self.normalizer.mean.zero_()
            self.normalizer.std.fill_(1.0)
            self.normalizer.clip = None
        in_dim = self.normalizer.out_dim  # features + validity flags
        g = cfg["graph"]
        self.builder = GraphBuilder(g["mode"], g.get("k", 8), g.get("self_loops", False),
                                    g["edge_features"], kinematic_indices(cfg), in_dim)
        edge_in = self.builder.edge_dim
        self.edge_normalizer = EdgeNormalizer(edge_in, enabled=self.standardize) if edge_in else None
        if m.get("nu_ellipse"):  # tried 2026-12-04: -0.06 (n.s.), see run_ellipse.sh; the physics stays in neutrino.py
            raise ValueError("model.nu_ellipse was removed from the model")
        self.backbone = GNNBackbone(in_dim, edge_in, m)
        self._backbone_fn = None  # optional torch.compile'd backbone (not a registered submodule)

        D = self.backbone.out_dim
        n_cls = len(task_class_names(cfg))
        if self.task in ("node", "triplet"):  # triplet: the per-jet head is kept as an auxiliary task
            head_in = D
        elif self.task == "edge":
            head_in = 2 * D + (self.backbone.edge_dim or 0)
        else:
            self.pools = list(m.get("pooling", ["mean", "max"]))
            head_in = D * len(self.pools)
        self.head = MLP([head_in, *m.get("head_hidden", [D]), n_cls], act=m["activation"],
                        norm=mlp_norm(m["norm"]), dropout=float(m.get("dropout", 0.0)))

        self.triplet_head = None
        self.triplet_normalizer = None
        self.kin = kinematic_indices(cfg)
        self.layout = object_layout(cfg)  # is_jets / is_lepton / is_met columns (None = absent)
        self.with_b_lep = False
        self.lep_col = self.met_col = None
        self.refine_after = None          # refine: layer after which head A + feedback run
        self.triplet_head_a = self.feedback = None
        self.rerank_head = self.rerank_normalizer = None
        self._rerank_collect = None       # list while fitting the rerank normaliser
        self.joint_head, self.top_k, self.top_k_7jets = None, 0, 0  # two_stage_top_k: joint head on the top k
        self.radiation = False            # task.triplet.radiation_features
        self.pair_readout = False         # model.pair_update: pair states into the triplet head
        self.pair_lep_col = None
        self.pair_aux_head = None         # model.pair_update + task.triplet.pair_loss_weight > 0
        if self.task == "triplet":
            tc = cfg["task"].get("triplet") or {}
            self.with_b_lep = bool(tc.get("with_b_lep", False))
            use_phys = bool(tc.get("physics_features", True)) and self.kin is not None
            use_lep = bool(tc.get("lepton_features", True)) and self.layout["lepton"] is not None
            self.lep_col = self.layout["lepton"] if use_phys and use_lep else None
            self.met_col = self.layout["met"] if self.lep_col is not None else None
            self.radiation = use_phys and bool(tc.get("radiation_features", False))
            n_phys = len(feature_names(self.with_b_lep, self.lep_col is not None,
                                       self.met_col is not None, self.radiation)) if use_phys else 0
            self.triplet_normalizer = EdgeNormalizer(n_phys, enabled=self.standardize) if use_phys else None
            n_pair = 0
            if self.backbone.pair_update and bool(tc.get("pair_readout", True)):
                self.pair_readout = True
                self.pair_lep_col = self.layout["lepton"]
                n_z = 2 + (self.pair_lep_col is not None)             # (q, q'), (b, q)+(b, q') [, (b, l)]
                if self.with_b_lep:                                     # quadruplet: (b, b_lep) [, (b_lep, l)]
                    n_z += 1 + (self.pair_lep_col is not None)
                n_pair = self.backbone.edge_dim * n_z
            if self.backbone.pair_update and float(tc.get("pair_loss_weight", 0.0)) > 0:
                De = self.backbone.edge_dim
                self.pair_aux_head = MLP([De, De, 3], act=m["activation"], norm=mlp_norm(m["norm"]))
            self.triplet_head = TripletHead(D, int(tc.get("hidden_dim", m["hidden_dim"])),
                                            list(tc.get("head_hidden", m.get("head_hidden", [D]))), n_phys,
                                            m["activation"], m["norm"], float(tc.get("dropout", m.get("dropout", 0.0))),
                                            self.with_b_lep, n_pair)
            act, norm, drop = m["activation"], m["norm"], float(tc.get("dropout", m.get("dropout", 0.0)))
            H, hid = int(m["hidden_dim"]), int(tc.get("hidden_dim", m["hidden_dim"]))
            if tc.get("refine", False):  # soft hyperedge feedback inside the GNN
                L = int(m["num_layers"])
                self.refine_after = int(tc.get("refine_after", max(1, L // 2)))
                if not 1 <= self.refine_after < L:
                    raise ValueError(f"task.triplet.refine_after must be in [1, {L - 1}]")
                self.triplet_head_a = TripletHead(H, hid, list(tc.get("head_hidden", [D])), n_phys,
                                                  act, norm, drop, self.with_b_lep)
                self.feedback = HyperedgeFeedback(H, hid, n_phys, act, norm, drop, self.with_b_lep)
            if tc.get("rerank", False):  # second stage over the top-k hypotheses
                names = input_feature_names(cfg)
                self.rerank_k = int(tc.get("rerank_top_k", 3))
                self.blep_cls = int(tc.get("b_lep_class", (cfg.get("physics") or {}).get("b_lep_class", 3)))
                self.r_lep = self.layout["lepton"] if self.kin is not None else None
                self.r_met = self.layout["met"] if self.r_lep is not None else None
                self.charge_col = names.index("charge") if "charge" in names else None
                jq = tc.get("rerank_jet_charge", "Qk05")
                self.jet_charge_col = names.index(jq) if jq in names else None
                n_r = len(rerank_feature_names(self.r_lep is not None, self.r_met is not None,
                                               self.charge_col is not None and self.jet_charge_col is not None))
                self.rerank_normalizer = EdgeNormalizer(n_r, enabled=self.standardize)
                self.rerank_head = RerankHead(D, int(tc.get("rerank_hidden", 128)), n_r + n_phys,
                                              int(tc.get("rerank_layers", 2)), int(tc.get("rerank_heads", 4)),
                                              act, norm, drop, self.r_lep is not None, self.r_met is not None)
            self.top_k = int(tc.get("two_stage_top_k", 0))
            self.top_k_7jets = int(tc.get("two_stage_top_k_7jets", 0)) if self.top_k else 0
            if self.top_k:  # the joint head only rescores the cheap first stage's top k (memory, speed)
                if not self.with_b_lep or self.feedback is not None or self.rerank_head is not None:
                    raise ValueError("task.triplet.two_stage_top_k needs with_b_lep and no refine / rerank")
                self.joint_head = self.triplet_head
                self.triplet_head = FastQuadHead(D, n_phys, act, norm)

        if m.get("init_bias_from_priors", True) and stats is not None:
            self._init_bias(stats, n_cls)

    # ------------------------------------------------------------------ setup helpers
    def _init_bias(self, stats: dict, n_cls: int) -> None:
        if self.task in ("node", "triplet"):
            counts = np.asarray(stats.get("node_class_counts") or [], np.float64)
        elif self.task == "graph":
            gc = {int(k): v for k, v in (stats.get("graph_class_counts") or {}).items()}
            counts = np.asarray([gc.get(c, 0) for c in range(n_cls)], np.float64)
        else:
            return
        if len(counts) != n_cls or counts.sum() == 0:
            return
        prior = np.clip(counts / counts.sum(), 1e-6, None)
        last = self.head.net[-1]
        with torch.no_grad():
            last.bias.copy_(torch.as_tensor(np.log(prior), dtype=last.bias.dtype))

    def compile_backbone(self) -> None:
        object.__setattr__(self, "_backbone_fn", torch.compile(self.backbone, dynamic=True))

    @torch.no_grad()
    def fit_edge_normalizer(self, loader, device, n_batches: int, max_rows_per_batch: int = 20000) -> None:
        """Fit the edge, triplet and rerank feature standardisation on a few training batches."""
        if self.edge_normalizer is None and self.triplet_normalizer is None and self.rerank_normalizer is None:
            return

        def subsample(t: torch.Tensor) -> torch.Tensor:
            if t.size(0) > max_rows_per_batch:
                t = t[torch.randperm(t.size(0), device=t.device)[:max_rows_per_batch]]
            return t.float().cpu()

        edges, trips = [], []
        for i, b in enumerate(loader):
            if i >= n_batches:
                break
            b = b.to(device, non_blocking=True)
            if self.edge_normalizer is not None:
                x = self.normalizer(b.x)
                _, e = self.builder(b.x, x, b.batch, b.ptr, b.max_nodes)
                edges.append(subsample(e))
            if self.triplet_normalizer is not None:
                trips.append(subsample(self._candidate_features(b, *self._candidates(b)[:3])))
        if edges:
            self.edge_normalizer.fit(edges)
        if trips:
            self.triplet_normalizer.fit(trips)
        if self.rerank_normalizer is not None:
            # hypotheses come from the (untrained) model's own top-k: realistic enough to set the scale
            was_training, self._rerank_collect = self.training, []
            self.eval()
            for i, b in enumerate(loader):
                if i >= n_batches:
                    break
                self(b.to(device, non_blocking=True))
            self.train(was_training)
            self.rerank_normalizer.fit([subsample(t) for t in self._rerank_collect])
            self._rerank_collect = None

    # ------------------------------------------------------------------ forward
    def forward(self, b) -> dict:
        x = self.normalizer(b.x)
        edge_index, edge_attr = self.builder(b.x, x, b.batch, b.ptr, b.max_nodes)
        if edge_attr is not None:
            edge_attr = self.edge_normalizer(edge_attr)
        backbone = self._backbone_fn or self.backbone
        out = {"edge_index": edge_index}
        cand = self._candidate_set(b) if self.triplet_head is not None else None
        mid = None
        if self.feedback is not None:
            def mid(hm):  # head A on the intermediate representation, then feed its context back
                logits_a = self._score(b, cand, self.triplet_head_a, hm)
                out["triplet_logits_aux"] = [logits_a]
                g, c, idx, _, _, phys = cand
                return self.feedback(hm, idx, phys, torch.softmax(logits_a, 1)[g, c])
        want_pairs = self.backbone.pair_update
        res = backbone(x, edge_index, edge_attr, b.batch, mid=mid, mid_after=self.refine_after,
                       return_pairs=want_pairs)
        h, pairs = res if want_pairs else (res, None)
        dense_pairs = None
        if pairs is not None and (self.pair_readout or self.pair_aux_head is not None):
            e, (flat, rev, B, M, _) = pairs
            dense_pairs = (e.new_zeros(B * M * M, e.size(1)).index_copy(0, flat, e), M)
            if self.pair_aux_head is not None:   # Pairton-style pair targets, as an auxiliary loss
                keep = edge_index[0] < edge_index[1]
                out["aux_pair_logits"] = self.pair_aux_head(e[keep] + dense_pairs[0][rev[keep]])
                out["aux_pair_nodes"] = edge_index[:, keep]

        if self.task in ("node", "triplet"):
            out["logits"] = self.head(h)
            out["pred_graph"] = b.batch
            if self.triplet_head is not None:
                _, _, _, combos, lookup, _ = cand
                # two-stage: only the joint head (on the top k) reads the pair states
                pair_feat = self._pair_readout(b, cand, *dense_pairs) if self.pair_readout and not self.top_k else None
                out.update(triplet_logits=self._score(b, cand, self.triplet_head, h, pair_feat),
                           triplet_combos=combos, triplet_lookup=lookup)
                if self.rerank_head is not None:
                    out.update(self._rerank(b, h, out, cand))
                elif self.top_k:
                    out.update(self._two_stage(b, h, out, cand, dense_pairs))
        elif self.task == "graph":
            B = b.num_graphs
            pooled = torch.cat([POOLS[p](h, b.batch, size=B) for p in self.pools], dim=-1)
            out["logits"] = self.head(pooled)
            out["pred_graph"] = torch.arange(B, device=h.device)
        else:  # edge: score each unordered pair once (symmetric head)
            N = h.size(0)
            src, dst = edge_index
            lo, hi = torch.minimum(src, dst), torch.maximum(src, dst)
            key = torch.unique(lo[lo != hi] * N + hi[lo != hi])
            pi, pj = key // N, key % N
            pair_attr = self.builder.edge_attr(b.x, x, pi, pj)
            parts = [h[pi] + h[pj], h[pi] * h[pj]]
            if pair_attr is not None:
                parts.append(self.backbone.encode_edges(self.edge_normalizer(pair_attr)))
            out["logits"] = self.head(torch.cat(parts, dim=-1))
            out["pair_index"] = torch.stack([pi, pj])
            out["pred_graph"] = b.batch[pi]
        return out


    def _object_index(self, b, col: int | None) -> torch.Tensor | None:
        """Global node index of the (single) object with is_<obj> == 1 in every event [B]."""
        if col is None:
            return None
        nodes = torch.nonzero(b.x[:, col] > 0.5, as_tuple=True)[0]
        out = torch.full((b.num_graphs,), -1, dtype=torch.long, device=b.x.device)
        out[b.batch[nodes]] = nodes
        return out

    def _jet_counts(self, b) -> torch.Tensor | None:
        if self.layout["jets"] is None:
            return None
        return torch.zeros(b.num_graphs, dtype=torch.long, device=b.x.device).index_add_(
            0, b.batch, (b.x[:, self.layout["jets"]] > 0.5).long())

    def _candidates(self, b):
        """Candidates over the jets only (lepton / MET nodes are stored after the jets)."""
        return candidates(b.ptr, b.max_nodes, self.with_b_lep, self._jet_counts(b))

    def _other_jets(self, b, g, idx) -> torch.Tensor:
        """[R, M] global indices of the jets of each candidate's event that are not in it (-1 = none)."""
        sizes = self._jet_counts(b)
        if sizes is None:
            sizes = b.ptr[1:] - b.ptr[:-1]
        base = b.ptr[g][:, None]
        j = torch.arange(int(b.max_nodes), device=idx.device)
        ok = (j[None] < sizes[g][:, None]) & (j[None, :, None] != (idx - base)[:, None, :]).all(-1)
        return torch.where(ok, base + j[None], torch.full_like(ok, -1, dtype=torch.long))

    def _candidate_features(self, b, g, c, idx):
        lep = self._object_index(b, self.lep_col)
        met = self._object_index(b, self.met_col)
        return triplet_features(b.x, self.kin, idx, None if lep is None else lep[g],
                                None if met is None else met[g],
                                self._other_jets(b, g, idx) if self.radiation else None)

    def _pair_readout(self, b, cand, dense: torch.Tensor, M: int) -> torch.Tensor:
        """[R, n_pair] learned pair states of each candidate, each pair symmetrised (e_ij + e_ji):
        (q, q'), (b, q) + (b, q') [, (b, lepton)], and for the quadruplet head also (b, b_lep)
        [, (b_lep, lepton)]. Invariant under q <-> q'."""
        g, c, _, combos, _, _ = cand
        loc = combos[c]

        def z(i, j):
            return dense[(g * M + i) * M + j] + dense[(g * M + j) * M + i]

        bq, q1, q2 = loc[:, 0], loc[:, 1], loc[:, 2]
        parts = [z(q1, q2), z(bq, q1) + z(bq, q2)]
        lep_loc = present = None
        if self.pair_lep_col is not None:
            lep = self._object_index(b, self.pair_lep_col)[g]
            present = (lep >= 0)[:, None].to(dense.dtype)
            lep_loc = (lep - b.ptr[g]).clamp_min(0)
            parts.append(z(bq, lep_loc) * present)
        if loc.size(1) == 4:
            bl = loc[:, 3]
            parts.append(z(bq, bl))
            if lep_loc is not None:
                parts.append(z(bl, lep_loc) * present)
        return torch.cat(parts, dim=-1)

    def _candidate_set(self, b):
        """(graph id, combo id, global nodes [R, k], combos, lookup, normalised physics [R, F] | None)."""
        g, c, idx, combos, lookup = self._candidates(b)
        phys = None
        if self.triplet_normalizer is not None:
            phys = self.triplet_normalizer(self._candidate_features(b, g, c, idx))
        return g, c, idx, combos, lookup, phys

    @staticmethod
    def _score(b, cand, head, h: torch.Tensor, pair: torch.Tensor | None = None) -> torch.Tensor:
        """Score every candidate with `head`; dense [B, C] logits, NEG where a slot doesn't exist."""
        g, c, idx, combos, _, phys = cand
        dense = torch.full((b.num_graphs, combos.size(0)), NEG, device=h.device, dtype=torch.float32)
        dense[g, c] = head(h, idx, phys, pair).float()
        return dense

    def _two_stage(self, b, h: torch.Tensor, out: dict, cand, dense_pairs) -> dict:
        """The joint head on the first stage's top k candidates of every event, in the reranker's output format
        (rerank_logits [B, k], rerank_cids, rerank_valid), so the loss, the decision and the metrics treat it as a
        second stage: the event's answer is the best of the k, and an event whose truth is not among them adds no
        second-stage loss."""
        tl = out["triplet_logits"]
        g, c, idx, combos, lookup, phys = cand
        k = min(max(self.top_k, self.top_k_7jets), tl.size(1))
        top, cid = tl.detach().topk(k, dim=1)
        valid = top > NEG / 2
        if self.top_k_7jets:   # events with >= 7 jets keep more (top_k_7jets), the others top_k
            k_ev = torch.where(self._jet_counts(b) >= 7, self.top_k_7jets, self.top_k)
            valid = valid & (torch.arange(k, device=tl.device)[None] < k_ev[:, None])
        rows = torch.full(tl.shape, -1, dtype=torch.long, device=tl.device)
        rows[g, c] = torch.arange(g.numel(), device=tl.device)
        sel = rows.gather(1, cid)[valid]                             # candidate rows, row-major over [B, k]
        sub = (g[sel], c[sel], idx[sel], combos, lookup, None if phys is None else phys[sel])
        pair_feat = self._pair_readout(b, sub, *dense_pairs) if self.pair_readout else None
        scores = torch.full(cid.shape, NEG, device=tl.device, dtype=torch.float32)
        scores[valid] = self.joint_head(h, sub[2], sub[5], pair_feat).float()
        return {"rerank_logits": scores, "rerank_cids": torch.where(valid, cid, torch.zeros_like(cid)),
                "rerank_valid": valid}

    def _rerank(self, b, h: torch.Tensor, out: dict, cand) -> dict:
        """Second stage: rescore the top-k triplets of every event as full-event hypotheses."""
        tl, combos = out["triplet_logits"], out["triplet_combos"]
        B, M = b.num_graphs, int(out["triplet_lookup"].size(0))  # >= nodes of the largest event
        k = min(self.rerank_k, tl.size(1))
        top, cid = tl.topk(k, dim=1)
        valid = top > NEG / 2
        cid = torch.where(valid, cid, torch.zeros_like(cid))      # placeholder slots, masked later
        loc = combos[cid]                                            # [B, k, 3|4] local indices
        # b_lep: the candidate's own (quadruplet head) or the best remaining jet by p(b_lep)
        p_node = torch.softmax(out["logits"].detach().float(), -1)[:, self.blep_cls]
        if self.layout["jets"] is not None:
            p_node = torch.where(b.x[:, self.layout["jets"]] > 0.5, p_node, torch.full_like(p_node, -1.0))
        local = torch.arange(b.x.size(0), device=h.device) - b.ptr[b.batch]
        dense_p = torch.full((B, M), -1.0, device=h.device)
        dense_p[b.batch, local] = p_node
        if loc.size(-1) == 4:
            l_loc = loc[..., 3]
            p_l = dense_p.gather(1, l_loc)
        else:
            dp = dense_p[:, None, :].expand(B, k, M).clone()
            dp.scatter_(2, loc, -1.0)
            p_l, l_loc = dp.max(2)
        base_ptr = b.ptr[:-1][:, None, None]
        hyp = torch.cat([loc[..., :3], l_loc[..., None]], dim=-1) + base_ptr   # [B, k, 4] global
        lep = self._object_index(b, self.r_lep)
        met = self._object_index(b, self.r_met)
        flat = hyp.reshape(-1, 4)
        rep = lambda t: None if t is None else t.repeat_interleave(k)  # noqa: E731
        raw = rerank_features(b.x, self.kin, flat, p_l.reshape(-1).clamp_min(1e-6), rep(lep), rep(met),
                              self.charge_col, self.jet_charge_col)
        if self._rerank_collect is not None:
            self._rerank_collect.append(raw[valid.reshape(-1)])
        feats = self.rerank_normalizer(raw).reshape(B, k, -1)
        g, c, _, _, _, phys = cand
        if phys is not None:  # the triplet's own (normalised) physics features
            rows = torch.full((B, combos.size(0)), -1, dtype=torch.long, device=h.device)
            rows[g, c] = torch.arange(g.numel(), device=h.device)
            feats = torch.cat([phys[rows.gather(1, cid).clamp_min(0)], feats], dim=-1)
        base = torch.log_softmax(tl, 1).gather(1, cid)
        scores = self.rerank_head(h, hyp, lep, met, feats, base, valid)
        return {"rerank_logits": scores, "rerank_cids": cid, "rerank_valid": valid}


def build_model(cfg: dict, stats: dict | None = None) -> TopRecoModel:
    return TopRecoModel(cfg, stats)
