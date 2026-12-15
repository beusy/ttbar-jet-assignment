"""Train upstream SPA-Net. Timing uses the identical model and a bounded number of batches."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from spanet import JetReconstructionModel, Options

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1] / "work/spanet"


class AllValidationEvents(JetReconstructionModel):
    """Preserve upstream monitor and weight the partial validation batch by its event count."""

    def val_dataloader(self):
        return self.dataloader(self.validation_dataset, drop_last=False, **self.dataloader_options)

    def validation_step(self, batch, batch_idx):
        self.validation_batch_size = batch[1].shape[0]
        return super().validation_step(batch, batch_idx)

    def log(self, name, value, *args, **kwargs):
        if name == "validation_average_jet_accuracy":
            kwargs["batch_size"] = self.validation_batch_size
        return super().log(name, value, *args, **kwargs)


class Throughput(pl.Callback):
    def __init__(self):
        self.times = {"train": [], "validation": []}
        self.start = None

    def start_batch(self, trainer):
        if not trainer.sanity_checking:
            torch.cuda.synchronize()
            self.start = time.perf_counter()

    def finish_batch(self, trainer, mode):
        if not trainer.sanity_checking:
            torch.cuda.synchronize()
            self.times[mode].append(time.perf_counter() - self.start)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.start_batch(trainer)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.finish_batch(trainer, "train")

    def on_validation_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
        self.start_batch(trainer)

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        self.finish_batch(trainer, "validation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["timing", "train", "resume"])
    args = parser.parse_args()
    timing = args.mode == "timing"
    options = Options(str(HERE / "event.yaml"), str(WORK / "train.h5"), str(WORK / "val.h5"))
    options.update_options(json.loads((HERE / "training.json").read_text()))
    options.num_gpu = 1
    pl.seed_everything(42, workers=True)
    initial = time.perf_counter()
    logger = TensorBoardLogger(str(WORK / "results"), name="timing" if timing else "production", version=0)
    folder = Path(logger.log_dir)
    ckpt = folder / "checkpoints/last.ckpt"
    if args.mode == "train" and ckpt.exists():
        raise ValueError("Existing production checkpoint. Invoke resume.")
    if args.mode == "resume" and not ckpt.exists():
        raise FileNotFoundError(ckpt)
    model = AllValidationEvents(options, False)
    load_seconds = time.perf_counter() - initial
    batch_counts = {"train": len(model.train_dataloader()), "validation": len(model.val_dataloader())}
    print("full epoch batches", batch_counts, "load seconds", load_seconds, flush=True)
    recorder = Throughput()
    best = ModelCheckpoint(
        filename="{epoch}-{step}-{validation_average_jet_accuracy:.3f}",
        monitor="validation_average_jet_accuracy",
        save_top_k=3,
        mode="max",
        save_last=True,
    )
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        precision="32-true",
        logger=logger,
        callbacks=[recorder] if timing else [best, LearningRateMonitor()],
        enable_checkpointing=not timing,
        enable_progress_bar=False,
        max_epochs=1 if timing else options.epochs,
        limit_train_batches=48 if timing else 1.0,
        limit_val_batches=24 if timing else 1.0,
        gradient_clip_val=None,
    )
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "options.json").write_text(json.dumps(options.__dict__, indent=2))
    shutil.copy2(HERE / "event.yaml", folder / "event.yaml")
    start = time.perf_counter()
    trainer.fit(model, ckpt_path=str(ckpt) if args.mode == "resume" else None)
    elapsed = time.perf_counter() - start
    if timing:
        import statistics

        med = {k: statistics.median(v[8:]) for k, v in recorder.times.items()}
        record = {
            "device": torch.cuda.get_device_name(),
            "job": os.environ.get("SLURM_JOB_ID"),
            "batch_seconds": recorder.times,
            "median_after_warmup": med,
            "full_batches": batch_counts,
            "load_seconds": load_seconds,
            "timing_train_val_seconds": elapsed,
            "torch": torch.__version__,
            "lightning": pl.__version__,
            "parameters": sum(p.numel() for p in model.parameters()),
            "optimistic_50_epoch_hours": sum(med[k] * n for k, n in batch_counts.items())
            * options.epochs
            / 3600,
        }
        (folder / "timing.json").write_text(json.dumps(record, indent=2))
        print(json.dumps({k: v for k, v in record.items() if k != "batch_seconds"}), flush=True)
    else:
        print("best:", best.best_model_path, best.best_model_score, flush=True)
        checkpoint = Path(best.best_model_path)
        payload = torch.load(checkpoint, map_location="cpu")
        freeze = {
            "checkpoint": str(checkpoint.resolve()),
            "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "best_epoch_zero_based": int(payload["epoch"]),
            "epoch_count": int(trainer.current_epoch),
            "monitor": "validation_average_jet_accuracy",
            "score": float(best.best_model_score),
            "decoder": "spanet.evaluation.default_assignment_fn",
            "git": "46c68051fbc6178b932b8eec562c792886769511",
            "options_sha256": hashlib.sha256((folder / "options.json").read_bytes()).hexdigest(),
            "event_sha256": hashlib.sha256((folder / "event.yaml").read_bytes()).hexdigest(),
        }
        (folder / "best.json").write_text(json.dumps(freeze, indent=2))


if __name__ == "__main__":
    main()
