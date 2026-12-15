"""Chunked reading of raw HDF5 event files into padded numpy arrays.

Only `chunk_size` events are held in memory at a time, so files far larger than
RAM can be converted. Padding is removed later by the converter (only objects
with mask=True are stored).

Invalid feature values (false validity mask, or a null key = feature that does
not exist for this object) are returned as NaN so that downstream code can
(1) fit normalisation on valid values only and (2) reset them to 0 afterwards.

Per-feature `keys` entries of a collection can be
    "INPUTS/..."  a dataset path,
    null          the feature does not exist for this object (stored as invalid / NaN),
    a number      a constant, valid value (e.g. MET: eta = 0, mass = 0).
An optional `transforms` list (same length, null, "log1p" or "logit") is applied after reading,
e.g. to store the lepton's raw pt as log1p(pt) like the jets, or a tag score p as ln(p / (1 - p)).
"""
from __future__ import annotations

from typing import Iterator

import numbers

import h5py
import numpy as np

TRANSFORMS = {"log1p": lambda a: np.log1p(np.clip(a, 0, None)),
              # tag log-odds as in baselines/merged_graph/features.py (same clip); spreads out scores near 0 and 1
              "logit": lambda a: (lambda p: np.log(p) - np.log1p(-p))(np.clip(a, 1e-5, 1 - 1e-5))}
# data.lepton_on_jets: jet columns computed from the lepton and MET (see HDF5EventReader._lepton_on_jets)
JET_LEPTON_FEATURES = ["jl_log_m2", "jl_log_dr", "jl_log_mt2"]
EVENT_LEPTON_FEATURES = ["ev_lep_log1p_pt", "ev_lep_eta", "ev_lep_log1p_mass", "ev_lep_charge",
                         "ev_met_log1p_pt", "ev_met_sin_dphi", "ev_met_cos_dphi", "ev_log_mt2_lep_met"]


def is_path(k) -> bool:
    return isinstance(k, str)


def first_path(keys: list) -> str:
    return next(k for k in keys if is_path(k))


class HDF5EventReader:
    """Reads one HDF5 file according to the `data` and `labels` config sections.

    Every chunk is returned as
        x       float32 [n, J, F]  padded node features (all collections concatenated), NaN = invalid
        mask    bool    [n, J]     True where an object exists
        y_node  int64   [n, J]     node labels (or None)
        y_graph int64   [n]        event labels (or None)
    """

    def __init__(self, path: str, cfg: dict):
        self.path = path
        self.data_cfg = cfg["data"]
        self.labels_cfg = cfg["labels"]
        self.collections = self.data_cfg["collections"]
        self.n_features = len(self.data_cfg["feature_names"])
        self.add_type = len(self.collections) > 1 and self.data_cfg.get("add_object_type", True)
        self.file: h5py.File | None = None

    # ------------------------------------------------------------------ context
    def __enter__(self):
        # Large raw-data chunk cache: fewer re-reads of compressed HDF5 chunks.
        self.file = h5py.File(self.path, "r", rdcc_nbytes=256 * 1024**2)
        if self.data_cfg.get("require_complete", True) and "complete" in self.file.attrs \
                and not bool(self.file.attrs["complete"]):
            self.file.close()
            raise ValueError(f"incomplete shard (attrs['complete'] is false): {self.path}")
        self._num_events = self._infer_num_events()
        return self

    def __exit__(self, *exc):
        if self.file is not None:
            self.file.close()
            self.file = None

    @property
    def num_events(self) -> int:
        return self._num_events

    def _infer_num_events(self) -> int:
        c0 = self.collections[0]
        key = c0.get("key") or first_path(c0["keys"])
        return int(self._ds(key).shape[0])

    def _ds(self, key: str) -> h5py.Dataset:
        if key not in self.file:
            raise KeyError(
                f"'{key}' not found in {self.path}. "
                f"Check {self.path} against data/schema.json."
            )
        return self.file[key]

    def _read(self, key: str, sl: slice, dtype) -> np.ndarray:
        return np.asarray(self._ds(key)[sl]).astype(dtype, copy=False)

    # ------------------------------------------------------------------ features
    @staticmethod
    def _validity_keys(coll: dict) -> list[str | None] | None:
        if coll.get("validity_keys"):
            return list(coll["validity_keys"])
        if coll.get("validity") and coll.get("keys"):
            out = []
            for k in coll["keys"]:
                if not is_path(k):  # null or constant: nothing to read
                    out.append(None)
                elif not k.startswith("INPUTS/"):
                    raise ValueError(f"cannot derive a validity key for '{k}' (expected INPUTS/...); "
                                     "list `validity_keys` explicitly")
                else:
                    out.append("VALIDITY/" + k[len("INPUTS/"):])
            return out
        return None

    def _read_collection(self, coll: dict, sl: slice) -> tuple[np.ndarray, np.ndarray]:
        null_cols: list[int] = []
        valid = None
        if coll.get("key"):
            arr = self._read(coll["key"], sl, np.float32)
            if coll.get("validity_key"):
                valid = self._read(coll["validity_key"], sl, bool)
            if coll.get("columns") is not None:
                arr = arr[..., coll["columns"]]
                valid = valid[..., coll["columns"]] if valid is not None else None
            if arr.ndim == 2:  # [n, F] single object
                arr = arr[:, None, :]
                valid = valid[:, None, :] if valid is not None else None
        else:
            cols, shape = [], None
            transforms = coll.get("transforms") or [None] * len(coll["keys"])
            for i, (k, tf) in enumerate(zip(coll["keys"], transforms)):
                if k is None:
                    cols.append(None)
                    null_cols.append(i)
                    continue
                if isinstance(k, numbers.Number):
                    cols.append(float(k))
                    continue
                a = self._read(k, sl, np.float32)
                if tf is not None:
                    a = TRANSFORMS[tf](a).astype(np.float32)
                shape = a.shape
                cols.append(a)
            if shape is None:
                raise ValueError(f"collection '{coll.get('name')}' has no dataset keys")
            arr = np.stack([np.zeros(shape, np.float32) if c is None
                            else np.full(shape, c, np.float32) if isinstance(c, float) else c
                            for c in cols], axis=-1)
            vkeys = self._validity_keys(coll)
            if vkeys is not None:
                valid = np.stack([np.ones(shape, bool) if vk is None else self._read(vk, sl, bool)
                                  for vk in vkeys], axis=-1)
            if arr.ndim == 2:  # each key was [n] -> single object
                arr = arr[:, None, :]
                valid = valid[:, None, :] if valid is not None else None
        if arr.shape[-1] != self.n_features:
            raise ValueError(
                f"collection '{coll.get('name')}' provides {arr.shape[-1]} features, "
                f"expected {self.n_features}"
            )

        # Object mask (computed before invalid values become NaN).
        if coll.get("always_present"):
            mask = np.ones(arr.shape[:2], dtype=bool)
        elif coll.get("mask_key"):
            mask = self._read(coll["mask_key"], sl, bool)
            if mask.ndim == 1:
                mask = mask[:, None]
        else:
            mask = np.any(arr != 0, axis=-1)

        if valid is not None:
            arr[~valid] = np.nan
        if null_cols:
            arr[..., null_cols] = np.nan

        max_obj = coll.get("max_objects")
        if max_obj:
            arr, mask = arr[:, :max_obj], mask[:, :max_obj]
        return arr, mask

    def _read_mask_only(self, coll: dict, sl: slice) -> np.ndarray:
        """Cheap path for counting nodes (avoids reading all features when a mask exists)."""
        if coll.get("always_present") or coll.get("mask_key"):
            n = sl.stop - sl.start
            if coll.get("always_present"):
                if coll.get("key"):  # [N, n_obj, F] or [N, F]
                    shape = self._ds(coll["key"]).shape
                    n_obj = shape[1] if len(shape) == 3 else 1
                else:  # per-feature keys: [N, n_obj] or [N]
                    shape = self._ds(first_path(coll["keys"])).shape
                    n_obj = shape[1] if len(shape) == 2 else 1
                mask = np.ones((n, n_obj), dtype=bool)
            else:
                mask = self._read(coll["mask_key"], sl, bool)
                if mask.ndim == 1:
                    mask = mask[:, None]
            max_obj = coll.get("max_objects")
            return mask[:, :max_obj] if max_obj else mask
        return self._read_collection(coll, sl)[1]

    # ------------------------------------------------------------------ labels
    def _node_labels(self, sl: slice, n_jets: int, masks: list[np.ndarray]) -> np.ndarray | None:
        mode = self.labels_cfg.get("node_mode", "none")
        if mode == "none":
            return None
        n = sl.stop - sl.start
        if mode == "indices":
            y = np.zeros((n, n_jets), dtype=np.int64)
            rows = np.arange(n)
            for cls, keys in self.labels_cfg["index_keys"].items():
                keys = [keys] if isinstance(keys, str) else keys
                for k in keys:
                    idx = self._read(k, sl, np.int64).reshape(n)
                    ok = (idx >= 0) & (idx < n_jets)
                    y[rows[ok], idx[ok]] = int(cls)
        elif mode == "dense":
            y = self._read(self.labels_cfg["dense_key"], sl, np.int64).copy()
            y = y[:, :n_jets]
            y[y < 0] = 0  # padded entries are masked out anyway
        else:
            raise ValueError(f"unknown labels.node_mode '{mode}'")

        # Labels of extra collections (lepton, MET, ...) are constants.
        parts = [y]
        for coll, m in zip(self.collections[1:], masks[1:]):
            parts.append(np.full(m.shape, int(coll.get("node_label", 0)), dtype=np.int64))
        return np.concatenate(parts, axis=1)

    def _graph_labels(self, sl: slice) -> np.ndarray | None:
        key = self.labels_cfg.get("graph_key")
        if not key:
            return None
        return self._read(key, sl, np.int64).reshape(-1)

    def _lepton_frame(self, x: np.ndarray, sl: slice) -> None:
        """In place on x [n, objects, F], before the normalisation is fitted. Both switches are off when absent
        (they are left out of default.yaml so the data fingerprint of existing configs does not change):
          data.lepton_phi_frame: every object's sin_phi/cos_phi becomes the angle relative to the lepton;
          data.charge_flip: for a negative lepton, ParTPosvsNeg -> 1 - x, ParTPositive <-> ParTNegative and
            Qk05/Qk10 -> -x, so every event looks like one with a positive lepton.
        """
        names = self.data_cfg["feature_names"]
        col = {n: i for i, n in enumerate(names)}
        if self.data_cfg.get("lepton_phi_frame"):
            # Rotation about the beam leaves every mass and every phi difference unchanged.
            phi = self._read("INPUTS/Lepton/phi", sl, np.float32)[:, None]
            s, c = x[..., col["sin_phi"]].copy(), x[..., col["cos_phi"]].copy()
            x[..., col["sin_phi"]] = s * np.cos(phi) - c * np.sin(phi)
            x[..., col["cos_phi"]] = c * np.cos(phi) + s * np.sin(phi)
        if self.data_cfg.get("charge_flip"):
            q = self._read("INPUTS/Lepton/charge", sl, np.float32)
            assert np.isin(q, (-1, 1)).all(), "lepton charge not +-1"
            neg = q < 0
            if "ParTPosvsNeg" in col:
                x[neg, :, col["ParTPosvsNeg"]] = 1 - x[neg, :, col["ParTPosvsNeg"]]
            if "ParTPositive" in col:
                p, m = col["ParTPositive"], col["ParTNegative"]
                x[neg, :, p], x[neg, :, m] = x[neg, :, m].copy(), x[neg, :, p].copy()
            for k in ("Qk05", "Qk10"):
                if k in col:
                    x[neg, :, col[k]] *= -1
        if "lo_ParTPosvsNeg" in col:
            # The tag log-odds columns (lo_*) are always oriented to the
            # lepton charge, as the merged graph's are (features.py), whatever charge_flip says.
            neg = self._read("INPUTS/Lepton/charge", sl, np.float32) < 0
            x[neg, :, col["lo_ParTPosvsNeg"]] *= -1                     # logit(1 - p) = -logit(p)
            p, m = col["lo_ParTPositive"], col["lo_ParTNegative"]
            x[neg, :, p], x[neg, :, m] = x[neg, :, m].copy(), x[neg, :, p].copy()

    def _lepton_on_jets(self, x: np.ndarray, sl: slice) -> None:
        """data.lepton_on_jets (merged-graph style, no lepton / MET nodes): fill the JET_LEPTON_FEATURES and
        EVENT_LEPTON_FEATURES columns of every jet (their keys are null in the config). The per-jet ones are the
        triplet head's lepton features computed per jet; the event ones (copied onto every jet) carry what the
        lepton and MET nodes would hold."""
        if not self.data_cfg.get("lepton_on_jets"):
            return
        assert len(self.collections) == 1, "data.lepton_on_jets replaces the lepton / MET nodes"
        col = {n: i for i, n in enumerate(self.data_cfg["feature_names"])}
        J = x.shape[1]
        r = lambda k: self._read(k, sl, np.float64)
        jpt, jeta, jphi, jm = (r(f"INPUTS/Jets/{k}")[:, :J] for k in ("pt", "eta", "phi", "mass"))
        lpt, leta, lphi, lm, lq = (r(f"INPUTS/Lepton/{k}")[:, None] for k in ("pt", "eta", "phi", "mass", "charge"))
        mpt, mphi = (r(f"INPUTS/Met/{k}")[:, None] for k in ("pt", "phi"))
        wrap = lambda d: (d + np.pi) % (2 * np.pi) - np.pi
        log = lambda a: np.log(np.clip(a, 1e-8, None))  # same floor (EPS) as triplet_features
        with np.errstate(invalid="ignore", over="ignore"):  # padded jets, dropped by the converter
            px, py = jpt * np.cos(jphi) + lpt * np.cos(lphi), jpt * np.sin(jphi) + lpt * np.sin(lphi)
            pz = jpt * np.sinh(jeta) + lpt * np.sinh(leta)
            e = np.sqrt((jpt * np.cosh(jeta)) ** 2 + jm ** 2) + np.sqrt((lpt * np.cosh(leta)) ** 2 + lm ** 2)
            m2 = e ** 2 - px ** 2 - py ** 2 - pz ** 2
            et = np.sqrt(np.clip(m2, 0, None) + px ** 2 + py ** 2)       # mT^2 of (jet + lepton, MET), as the head
            mt2 = (et + mpt) ** 2 - (px + mpt * np.cos(mphi)) ** 2 - (py + mpt * np.sin(mphi)) ** 2
            dphi_met = mphi - lphi
            per_jet = {"jl_log_m2": log(m2), "jl_log_dr": log(np.hypot(jeta - leta, wrap(jphi - lphi))),
                       "jl_log_mt2": log(mt2)}
            event = {"ev_lep_log1p_pt": np.log1p(lpt), "ev_lep_eta": leta, "ev_lep_log1p_mass": np.log1p(lm),
                     "ev_lep_charge": lq, "ev_met_log1p_pt": np.log1p(mpt), "ev_met_sin_dphi": np.sin(dphi_met),
                     "ev_met_cos_dphi": np.cos(dphi_met),
                     "ev_log_mt2_lep_met": log(2 * lpt * mpt * (1 - np.cos(dphi_met)))}
        missing = [n for n in (*JET_LEPTON_FEATURES, *EVENT_LEPTON_FEATURES) if n not in col]
        assert not missing, f"data.lepton_on_jets needs feature_names {missing}"
        for n, v in {**per_jet, **event}.items():
            x[..., col[n]] = np.broadcast_to(v, x.shape[:2])

    # ------------------------------------------------------------------ iteration
    def _slices(self, chunk_size: int) -> Iterator[slice]:
        for start in range(0, self.num_events, chunk_size):
            yield slice(start, min(start + chunk_size, self.num_events))

    def iter_counts(self, chunk_size: int) -> Iterator[np.ndarray]:
        """Yield the number of nodes per event, chunk by chunk."""
        for sl in self._slices(chunk_size):
            yield sum(self._read_mask_only(c, sl).sum(1) for c in self.collections).astype(np.int64)

    def iter_chunks(self, chunk_size: int) -> Iterator[dict]:
        for sl in self._slices(chunk_size):
            feats, masks = zip(*(self._read_collection(c, sl) for c in self.collections))
            x = np.concatenate(feats, axis=1)
            mask = np.concatenate(masks, axis=1)
            self._lepton_frame(x, sl)
            self._lepton_on_jets(x, sl)
            if self.add_type:
                onehots = []
                for i, f in enumerate(feats):
                    oh = np.zeros((f.shape[0], f.shape[1], len(self.collections)), np.float32)
                    oh[..., i] = 1.0
                    onehots.append(oh)
                x = np.concatenate([x, np.concatenate(onehots, axis=1)], axis=-1)
            yield {
                "x": x,
                "mask": mask,
                "y_node": self._node_labels(sl, feats[0].shape[1], list(masks)),
                "y_graph": self._graph_labels(sl),
            }
