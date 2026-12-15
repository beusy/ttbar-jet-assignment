"""Check frozen files without loading model weights or using any TT2Q labels."""

import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
from toprec.metrics import keys, sorted_keys


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class ReleaseTests(unittest.TestCase):
    def test_checkpoints(self):
        frozen = json.loads((ROOT / "checkpoints/manifest.json").read_text())
        for path, expected in frozen["files"].items():
            self.assertEqual(digest(ROOT / path), expected, path)
        for model, record in json.loads((ROOT / "baselines/checkpoints.json").read_text()).items():
            self.assertEqual(
                digest(ROOT / "baselines" / model / "inference.ckpt"), record["inference_sha256"]
            )

    def test_saved_predictions(self):
        for split, correct in (("test", 84649), ("validation", 84666), ("selection", 50911)):
            data = json.loads((ROOT / "results" / split / "scores.json").read_text())
            all_rows = data["cohorts"]["all"]
            self.assertEqual(all_rows["reference_scores"]["all"]["full_assignment"]["first_correct"], correct)
            for name, meta in data["files"].items():
                path = ROOT / "results" / meta["path"]
                self.assertEqual(digest(path), meta["file_sha256"], name)
                with np.load(path, allow_pickle=False) as z:
                    _, ids = sorted_keys(keys(z["source_uuid"], z["source_entry"]))
                    self.assertEqual(len(ids), data["rows"])
                    self.assertEqual(
                        hashlib.sha256(ids.astype("<u8").tobytes()).hexdigest(), data["sorted_keys_sha256"]
                    )
                    p = z["pred"]
                    self.assertEqual(p.shape, (len(ids), 4))
                    self.assertTrue(((p >= 0) & (p < 10)).all())
                    self.assertTrue((np.diff(np.sort(p, axis=1), axis=1) > 0).all())
            for by_bin in all_rows["other_to_reference"].values():
                row = by_bin["all"]["full_assignment"]
                self.assertEqual(row["first_correct"] + row["fixed"] - row["spoiled"], correct)

    def test_selection(self):
        rows = np.load(ROOT / "data/open_rows.npy", allow_pickle=False)
        manifest = json.loads((ROOT / "data/manifest.json").read_text())
        self.assertEqual(len(rows), 60000)
        self.assertTrue((np.diff(rows) > 0).all())
        self.assertEqual(
            hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest(), manifest["open"]["rows_sha256"]
        )
