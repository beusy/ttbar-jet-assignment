"""Graph dataset + fast, fully vectorised batching.

Standard PyG loading builds one `Data` object per event and collates them in
Python, which dominates the step time for small graphs (~10 jets). Here a batch
is gathered from the CSR arrays with a handful of numpy ops, independent of
batch size, and edges are built later on the device (see graph_builder.py).
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from ..utils import load_json


# ----------------------------------------------------------------------------- batch container
@dataclass
class GraphBatch:
    x: torch.Tensor                       # [N, F] raw node features
    batch: torch.Tensor                   # [N]    graph id of each node (0..B-1)
    ptr: torch.Tensor                     # [B+1]  node offsets
    graph_index: torch.Tensor             # [B]    index of each graph in its split
    max_nodes: int                        # largest graph in the batch (python int: no device sync)
    y_node: Optional[torch.Tensor] = None   # [N]
    y_graph: Optional[torch.Tensor] = None  # [B]

    @property
    def num_graphs(self) -> int:
        return self.ptr.numel() - 1

    @property
    def num_nodes(self) -> int:
        return self.x.size(0)

    def _apply(self, fn) -> "GraphBatch":
        changes = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, torch.Tensor):
                changes[f.name] = fn(v)
        return replace(self, **changes)

    def to(self, device, non_blocking: bool = False) -> "GraphBatch":
        return self._apply(lambda t: t.to(device, non_blocking=non_blocking))

    def pin_memory(self) -> "GraphBatch":  # called by DataLoader(pin_memory=True)
        return self._apply(lambda t: t.pin_memory())


# ----------------------------------------------------------------------------- storage
class GraphStore:
    """Read-only access to one processed split.

    in_memory=True loads arrays into RAM; False memory-maps them (OS page cache
    does the caching, works for datasets larger than RAM). Arrays are opened
    lazily so the object pickles cheaply into DataLoader workers.
    """

    def __init__(self, split_dir: str | Path, in_memory: bool = True):
        self.split_dir = Path(split_dir)
        if not (self.split_dir / "meta.json").exists():
            raise FileNotFoundError(
                f"{self.split_dir} is not a processed split. Run `python -m toprec.hytop.data.convert` first."
            )
        self.in_memory = in_memory
        self.meta = load_json(self.split_dir / "meta.json")
        self.ptr = np.load(self.split_dir / "ptr.npy")
        self.sizes = np.diff(self.ptr)
        self._arrays: dict | None = None

    def __len__(self) -> int:
        return len(self.ptr) - 1

    @property
    def num_nodes(self) -> int:
        return int(self.ptr[-1])

    @property
    def arrays(self) -> dict:
        if self._arrays is None:
            mode = None if self.in_memory else "r"
            a = {"x": np.load(self.split_dir / "x.npy", mmap_mode=mode)}
            for name in ("y_node", "y_graph"):
                p = self.split_dir / f"{name}.npy"
                a[name] = np.load(p, mmap_mode=mode) if p.exists() else None
            self._arrays = a
        return self._arrays

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_arrays"] = None  # re-opened inside each worker
        return state

    # ------------------------------------------------------------------ collation
    def collate(self, idx) -> GraphBatch:
        idx = np.sort(np.asarray(idx, dtype=np.int64))  # sorted -> sequential reads on memmaps
        starts = self.ptr[idx]
        counts = self.ptr[idx + 1] - starts
        total = int(counts.sum())
        bptr = np.zeros(len(idx) + 1, np.int64)
        np.cumsum(counts, out=bptr[1:])
        # node i of graph g sits at starts[g] + (pos - bptr[g]) in the global arrays
        node_idx = np.repeat(starts - bptr[:-1], counts) + np.arange(total, dtype=np.int64)

        a = self.arrays
        x = torch.from_numpy(np.ascontiguousarray(a["x"][node_idx]))
        y_node = (torch.from_numpy(a["y_node"][node_idx].astype(np.int64))
                  if a["y_node"] is not None else None)
        y_graph = (torch.from_numpy(np.asarray(a["y_graph"][idx], dtype=np.int64))
                   if a["y_graph"] is not None else None)
        return GraphBatch(
            x=x,
            batch=torch.from_numpy(np.repeat(np.arange(len(idx), dtype=np.int64), counts)),
            ptr=torch.from_numpy(bptr),
            graph_index=torch.from_numpy(idx),
            max_nodes=int(counts.max()) if len(counts) else 0,
            y_node=y_node,
            y_graph=y_graph,
        )

    def to_pyg(self, i: int):
        """Single event as a torch_geometric Data object (for interoperability / debugging)."""
        from torch_geometric.data import Data

        b = self.collate([i])
        return Data(x=b.x, y=b.y_node if b.y_node is not None else b.y_graph)


class _BatchDataset(Dataset):
    """Dataset whose items are whole batches: DataLoader passes a list of indices."""

    def __init__(self, store: GraphStore):
        self.store = store

    def __len__(self) -> int:
        return len(self.store)

    def __getitem__(self, indices) -> GraphBatch:
        return self.store.collate(indices)


# ----------------------------------------------------------------------------- sampling
class GraphBatchSampler(Sampler):
    """Yields arrays of graph indices.

    bucket=True: shuffle, cut into "mega-batches" of batch_size*multiplier, sort each
    by graph size, split into batches and shuffle the batch order. Batches then
    contain similar-size events (less padding for the dense edge construction)
    while the epoch stays random.
    """

    def __init__(self, sizes: np.ndarray, batch_size: int, shuffle: bool, drop_last: bool = False,
                 bucket: bool = False, bucket_multiplier: int = 50, seed: int = 0):
        self.sizes = np.asarray(sizes)
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.bucket = bucket and shuffle
        self.mult = int(bucket_multiplier)
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        n = len(self.sizes)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def __iter__(self) -> Iterator[np.ndarray]:
        n, bs = len(self.sizes), self.batch_size
        rng = np.random.default_rng(self.seed + self.epoch)
        order = rng.permutation(n) if self.shuffle else np.arange(n)
        if self.bucket:
            mega = bs * self.mult
            order = np.concatenate([
                c[np.argsort(self.sizes[c], kind="stable")]
                for c in (order[i: i + mega] for i in range(0, n, mega))
            ])
        batches = [order[i: i + bs] for i in range(0, n, bs)]
        if self.drop_last and batches and len(batches[-1]) < bs:
            batches.pop()
        if self.bucket:
            batches = [batches[i] for i in rng.permutation(len(batches))]
        yield from batches


# ----------------------------------------------------------------------------- loader
def build_loader(cfg: dict, store: GraphStore, train: bool, device: torch.device) -> DataLoader:
    lc = cfg["loader"]
    bs = lc["batch_size"] if train else lc.get("eval_batch_size", lc["batch_size"])
    sampler = GraphBatchSampler(
        store.sizes, bs, shuffle=train, drop_last=train and len(store) > bs,
        bucket=train and lc.get("bucket_by_size", False),
        bucket_multiplier=lc.get("bucket_multiplier", 50),
        seed=cfg["experiment"]["seed"],
    )
    nw = int(lc.get("num_workers", 0))
    kwargs = dict(
        batch_size=None,  # the sampler already yields batches
        sampler=sampler,
        num_workers=nw,
        pin_memory=bool(lc.get("pin_memory", True)) and device.type == "cuda",
    )
    if nw > 0:
        kwargs.update(persistent_workers=True, prefetch_factor=int(lc.get("prefetch_factor", 2)))
    return DataLoader(_BatchDataset(store), **kwargs)
