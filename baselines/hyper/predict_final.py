"""Apply the frozen primary HyPER decoder to one explicit input. Never load truth labels."""

import argparse
import os
import hashlib
from pathlib import Path
import tempfile

import h5py
import numpy as np
import torch
from torch_geometric.loader import DataLoader
from convert import EXTRA23, convert_split, write_config
from decode import combo_tables, decode
from HyPER.data import HyPERDataset
from HyPER.models import HyPERModel
from prepare import BATCH, CHUNK, check_batch_identity, slice_input


@torch.inference_mode()
def predict(checkpoint, expected_sha, source, output, expected_count, device):
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected_sha:
        raise ValueError("checkpoint digest differs from panel freeze")
    if output.exists():
        raise FileExistsError(output)
    model = HyPERModel.load_from_checkpoint(checkpoint, map_location="cpu").to(device).eval()
    ht, et = combo_tables()
    predictions, uuids, entries = [], [], []
    with h5py.File(source) as src:
        assert len(src["INPUTS/Jets/MASK"]) == expected_count
        for start in range(0, expected_count, CHUNK):
            stop = min(start + CHUNK, expected_count)
            with tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                slice_input(src, work / "input.h5", start, stop, include_truth=False)
                n, names, globals_ = convert_split(work / "input.h5", work / "raw" / "part.h5", EXTRA23)
                write_config(work, names, globals_)
                ds = HyPERDataset(tmp, "part")
                with h5py.File(work / "input.h5") as inside:
                    masks = inside["INPUTS/Jets/MASK"][:]
                    eta = inside["PHYSICS/Jets/eta"][:]
                    phi = inside["PHYSICS/Jets/phi"][:]
                    uuid = inside["META/source_uuid"][:]
                    entry = inside["META/source_entry"][:]
                np.testing.assert_array_equal(ds.slices["x"].diff().numpy(), masks.sum(1) + 2)
                assert len(ds) == n == stop - start

                def keyed_examples():
                    for row in range(n):
                        event = ds[row]
                        event.sample_row = torch.tensor([row], dtype=torch.long)
                        yield event

                # Attach physical-row indices to the individual graphs before collation.
                offset = 0
                for b in DataLoader(
                    list(keyed_examples()),
                    batch_size=BATCH,
                    shuffle=False,
                    follow_batch=["hyperedge_index", "edge_attr"],
                ):
                    rows = b.sample_row.numpy()
                    np.testing.assert_array_equal(rows, np.arange(offset, offset + len(rows)))
                    offset += len(rows)
                    check_batch_identity(b, masks[rows], eta[rows], phi[rows])
                    nodes = b.ptr.diff().numpy()
                    b = b.to(device)
                    h, _, e = model(
                        b.x,
                        b.edge_index,
                        b.edge_attr,
                        b.u,
                        b.batch,
                        b.hyperedge_index,
                        b.hyperedge_index_batch,
                    )
                    g, _ = decode(h.flatten().cpu().numpy(), e.flatten().cpu().numpy(), nodes, ht, et)
                    if np.any(g < 0) or np.any(g >= masks[rows].sum(1)[:, None]):
                        raise ValueError("Invalid compact jet index")
                    slots = np.argsort(~masks[rows], axis=1, kind="stable")
                    pred = np.take_along_axis(slots, g, axis=1).astype(np.int8)
                    assert np.all(np.take_along_axis(masks[rows], pred, axis=1))
                    predictions.append(pred)
                    uuids.append(uuid[rows])
                    entries.append(entry[rows])
                assert offset == n
        np.testing.assert_array_equal(np.concatenate(uuids), src["META/source_uuid"][:])
        np.testing.assert_array_equal(np.concatenate(entries), src["META/source_entry"][:])
        output.parent.mkdir(parents=True, exist_ok=True)
        temp = output.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.savez_compressed(
                f,
                pred=np.concatenate(predictions),
                source_uuid=np.concatenate(uuids),
                source_entry=np.concatenate(entries),
            )
        os.replace(temp, output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=Path(__file__).with_name("inference.ckpt"))
    ap.add_argument(
        "--checkpoint-sha256", default="166bbe2edcc8aeeb262b16ff983392ba4c9ab666c24a3470b4a0031f8add2119"
    )
    ap.add_argument("--hdf5", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--expected-count", type=int, default=100_000)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    a = ap.parse_args()
    predict(a.checkpoint, a.checkpoint_sha256, a.hdf5, a.output, a.expected_count, a.device)
