# Reproducing the comparison

Run from the repository root. Use Python 3.11 for the reference training environment. The simulation files must be obtained separately from the group. Set `RELEASE` to the original `tt2q-2024-reco-1m-v1` directory, which contains `hdf5/`. Keep generated files in `work/`.

## Score existing predictions

Only NumPy and h5py are needed. Choose the split explicitly. The scoring command checks the original shard checksum and refuses to overwrite its output.

```bash
export RELEASE=/absolute/path/to/tt2q-2024-reco-1m-v1
python -m pip install numpy==1.26.4 h5py==3.11.0
python -m toprec.score --split validation --hdf5 "$RELEASE/hdf5/validation-000.h5" --out work/validation.json
```

For the frozen test comparison, use the official test file only after fixing the analysis.

```bash
python -m toprec.score --split test --hdf5 "$RELEASE/hdf5/test-000.h5" --out work/test.json
```

Compare the outputs with [validation](results/validation/scores.json) and [test](results/test/scores.json). The filenames `bins42` and `slim42` refer to seed 42 of the binned graph and two-stage HyTOP. `mixed` is the equal-family ensemble. The stored scores use `graph42` as the binned graph key.

Predictions use the four-word source UUID and source entry as the event key. The four jet indices are the hadronic b, unordered W pair and leptonic b. The [TT2Q scorer](toprec/loader.py) rejects padded, repeated and out-of-range indices. Rates use unweighted events. Paired intervals resample production files 20,000 times with the same draws for both systems and fixed network parameters.

## Rebuild the checkpoint-selection subset

```bash
python data/prepare_open.py --validation "$RELEASE/hdf5/validation-000.h5" --out work/selection/validation-000.h5
python -m toprec.score --split selection --hdf5 work/selection/validation-000.h5 --out work/selection.json
```

The script validates all 294 columns of the original 60,000 rows. The [selection results](results/selection/scores.json) compare the three binned graphs (50,844 correct), two HyTOP networks (50,751) and their mixture (50,911). The extra 67 correct assignments over the three graphs are a validation result. The remaining 40,000 validation events do not enter checkpoint selection.

## Predict from the trained networks

Install [the model dependencies](requirements.txt) and a C++17 compiler. The merged graph compiles its feature code into a temporary directory. On macOS this requires the Xcode command line tools. Inference uses the CPU and checks the [frozen hashes](checkpoints/manifest.json).

```bash
python -m pip install -r requirements.txt
python -m toprec.ensemble --hdf5 work/selection/validation-000.h5 --out work/predictions --w-marginals
python -m toprec.score --split selection --hdf5 work/selection/validation-000.h5 \
  --prediction mixed work/predictions/mixed.npz \
  --prediction graph42 work/predictions/bins42.npz \
  --prediction slim42 work/predictions/slim42.npz --out work/replay.json
```

Use an empty output directory for each run. The ensemble records the winner, runner-up and both log probabilities. The optional `--w-marginals` flag saves per-jet W membership probabilities for the [charge study](results/diagnostics/README.md). The model reads measured features and identifiers only. For a complete validation replay, change the shard to the original validation file, use a fresh output directory and score with `--split validation`.

## Train a member

Use one CUDA device and the same selection subset as above. The training launcher verifies the 800,000-event training shard and the selection roster before fitting. All fits use preselected recipes. Checkpoints use the lowest validation loss with an exponential moving average of the weights.

```bash
ln -s "$RELEASE/hdf5/train-000.h5" work/selection/train-000.h5
python -m toprec.train binned/42 --hdf5 work/selection --out work/fits
```

Repeat that command with `binned/43`, `binned/44`, `hytop/42` and `hytop/43` for the other members. `plain/42` and `plain/43` are separate controls. Add `--resume` with the same output directory to continue an interrupted fit. The two HyTOP fits can share the converted training cache. The bundled ensemble always uses the supplied weights. New fits stay separate and can vary with hardware or numerical precision.

The [reference instructions](baselines/README.md) cover the two upstream models.
