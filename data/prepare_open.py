"""Rebuild the exact open cohort from the TT2Q release validation HDF5."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent


def digest(values):
    return sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def selection_spaces(shape, rows):
    # HDF5 returns only the permitted index runs. Cache selections across columns.
    tail = shape[1:]
    spaces = []
    for start in range(0, len(rows), 2048):
        batch = rows[start:start + 2048]
        space = h5py.h5s.create_simple(shape)
        space.select_none()
        for run in np.split(batch, np.flatnonzero(np.diff(batch) != 1) + 1):
            space.select_hyperslab((int(run[0]), *(0 for _ in tail)),
                                   (len(run), *tail), op=h5py.h5s.SELECT_OR)
        batch_shape = (len(batch), *tail)
        spaces.append((start, batch_shape, h5py.h5s.create_simple(batch_shape), space))
    return spaces


def build(source, temp, rows, manifest):
    spaces = {}
    checks = {}
    with h5py.File(source, "r") as src, h5py.File(temp, "w") as out:
        assert src.attrs["events"] == 100000 and src.attrs["complete"]
        out.attrs.update(src.attrs)
        out.attrs.modify("events", len(rows))
        out.attrs.modify("complete", False)

        def copy_item(name, item):
            if isinstance(item, h5py.Group):
                out.require_group(name).attrs.update(item.attrs)
                return
            if not item.shape:
                src.copy(item, out[item.parent.name])
                checks[name] = sha256(item[()]).hexdigest()
                return
            assert item.shape[0] == 100000
            dataset = out.create_dataset(name, shape=(len(rows), *item.shape[1:]),
                                         dtype=item.dtype, chunks=item.chunks,
                                         compression=item.compression, compression_opts=item.compression_opts,
                                         shuffle=item.shuffle, fletcher32=item.fletcher32)
            dataset.attrs.update(item.attrs)
            if item.shape not in spaces:
                spaces[item.shape] = selection_spaces(item.shape, rows)
            h = sha256()
            for start, shape, memory, selection in spaces[item.shape]:
                batch = np.empty(shape, dtype=item.dtype)
                item.id.read(memory, selection, batch)
                dataset[start:start + len(batch)] = batch
                h.update(batch.tobytes())
            checks[name] = h.hexdigest()

        src.visititems(copy_item)
        out.attrs.modify("complete", True)
    with h5py.File(temp, "r") as out:
        keys = np.column_stack([out["META/source_uuid"][:],out["META/source_entry"][:]]).astype("<u8")
        ordered = keys[np.lexsort(keys.T[::-1])]
        if digest(ordered) != manifest["open"]["sorted_physical_keys_sha256"]:
            raise ValueError("The event IDs differ from the published open validation roster")
        if checks != manifest["dataset_value_hashes"]:
            raise ValueError("Open validation dataset values differ from the reference")
        for name, expected in checks.items():
            ds = out[name]
            measured = digest(ds[:]) if ds.shape else sha256(ds[()]).hexdigest()
            assert measured == expected, name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", required=True, type=Path, help="original validation-000.h5")
    parser.add_argument("--out", required=True, type=Path, help="new 60,000-event HDF5")
    args = parser.parse_args()
    if args.validation.name != "validation-000.h5" or args.out.exists():
        parser.error("Supply validation-000.h5 and a new output path")
    rows = np.load(HERE / "open_rows.npy", allow_pickle=False)
    manifest = json.loads((HERE / "manifest.json").read_text())
    if digest(rows.astype("<i8")) != manifest["open"]["rows_sha256"]:
        raise ValueError("Open row list differs from the reference")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        temp = Path(tmp) / "open.h5"
        build(args.validation, temp, rows, manifest)
        temp.rename(args.out)
    print(f"Verified {len(rows):,} events and {len(manifest['dataset_value_hashes'])} dataset columns")


if __name__ == "__main__":
    main()
