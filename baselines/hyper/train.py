"""Seed-42 reference with reusable PyG batches, epoch-level resume, and an isolated throughput probe."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
import torch
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch

from HyPER.models import HyPERModel
from prepare import BATCH, SIZES, ROOT

MONITOR = "fuzzy_accuracy/validation_accuracy_hyperedge"


class CachedBatches(Dataset):
    def __init__(self, split, timing=False):
        self.split = split
        self.timing = timing
        self.count = math.ceil(SIZES[split] / BATCH)
        read_count = 16 if timing else self.count
        self.paths = [ROOT / "cache" / split / f"batch-{i:04}.pt" for i in range(read_count)]
        missing = next((str(p) for p in self.paths if not p.exists()), None)
        if missing:
            raise FileNotFoundError(missing)
        # Return fresh Batch wrappers. PyG's .to() changes the wrapper in place.
        self.data = [torch.load(p, map_location="cpu") for p in self.paths]

    def __len__(self):
        if self.timing:
            return 64 if self.split == "train" else 16
        return self.count

    def __getitem__(self, index):
        if index >= len(self):
            raise IndexError(index)
        return Batch(**self.data[index % len(self.data)])


def dataloader(split, timing):
    return DataLoader(
        CachedBatches(split, timing),
        batch_size=None,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda batch: batch,
    )


class Stopwatch(pl.Callback):
    def __init__(self):
        self.samples = {"train": [], "val": []}
        self.previous = None

    def tick(self, phase, index):
        torch.cuda.synchronize()
        now = time.monotonic()
        if index >= 1:
            self.samples[phase].append(now - self.previous)
        self.previous = now

    def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx):
        self.tick("train", batch_idx)

    def on_validation_batch_end(self, trainer, model, outputs, batch, batch_idx, dataloader_idx=0):
        self.tick("val", batch_idx)


def fit(timing):
    pl.seed_everything(42, workers=True)
    run = ROOT / ("timing-" + str(int(time.time())) if timing else "seed42")
    run.mkdir(exist_ok=True)
    train_loader = dataloader("train", timing)
    val_loader = dataloader("val", timing)
    sample = train_loader.dataset[0]
    model = HyPERModel(
        node_in_channels=sample.x.shape[1],
        edge_in_channels=sample.edge_attr.shape[1],
        global_in_channels=sample.u.shape[1],
        message_feats=64,
        contraction_feats=128,
        dropout=0.01,
        message_passing_recurrent=3,
        hyperedge_order=3,
        lr=1e-3,
        alpha=0.8,
    )
    print("trainable parameters", sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)
    timer = Stopwatch()
    ckpt = ModelCheckpoint(
        dirpath=run / "checkpoints",
        save_last=True,
        save_top_k=1,
        monitor=MONITOR,
        mode="max",
        filename="best-{epoch}",
    )
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        precision="32-true",
        max_epochs=1 if timing else 500,
        num_sanity_val_steps=0 if timing else 2,
        enable_progress_bar=False,
        log_every_n_steps=10,
        logger=CSVLogger(str(run), name="", version=""),
        callbacks=[timer, ckpt, EarlyStopping(monitor=MONITOR, mode="max", patience=20)],
    )
    last = run / "checkpoints" / "last.ckpt"
    trainer.fit(
        model, train_loader, val_loader, ckpt_path=str(last) if last.exists() and not timing else None
    )
    if timing:
        means = {key: statistics.mean(values[3:]) for key, values in timer.samples.items()}
        duration = sum(means[key] * math.ceil(SIZES[key] / BATCH) for key in means)
        record = dict(
            seconds_per_batch=means,
            projected_epoch_seconds=duration,
            hardware=torch.cuda.get_device_name(),
            training_batches=64,
            validation_batches=16,
            exclude_initial_intervals=3,
            note="Fixed first 8192 training events cycled four times for throughput. Excludes cache initialization.",
        )
        (run / "timing.json").write_text(json.dumps(record, indent=2))
        print(json.dumps(record), flush=True)
    else:
        path = Path(ckpt.best_model_path)
        selected = torch.load(path, map_location="cpu")
        reason = "early_stopping" if trainer.should_stop else "reference_epoch_limit"
        assert trainer.should_stop or trainer.current_epoch == 500
        record = {
            "best": str(path),
            "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "monitor": MONITOR,
            "value": float(ckpt.best_model_score),
            "mode": "max",
            "selected_epoch_zero_indexed": int(selected["epoch"]),
            "selected_global_step": int(selected["global_step"]),
            "finished_epochs": int(trainer.current_epoch),
            "termination": reason,
            "model_parameters": sum(p.numel() for p in model.parameters()),
            "seed": 42,
            "training_events": SIZES["train"],
            "validation_events": SIZES["val"],
            "primary_decoder": "native_greedy",
            "secondary_decoder": "disjoint_pair_product",
            "upstream_commit": "f6ad78bf06439d7d191f04d9695aa666947af44c",
            "group_commit": "38d4071c886eee05728458c6ecdbf459f59284b6",
            "config_sha256": hashlib.sha256(
                (ROOT / "cache" / "train" / "config.yaml").read_bytes()
            ).hexdigest(),
        }
        temp = run / "completed.tmp"
        temp.write_text(json.dumps(record, indent=2))
        temp.replace(run / "completed.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timing", action="store_true")
    fit(ap.parse_args().timing)
