# SPA-Net and HyPER

The recorded comparison used one seed (42), 800,000 training events and the same 60,000 checkpoint-selection events as the graph networks. The [inference checkpoints](checkpoints.json) retain the trained tensors and omit optimiser state. Each adapter uses the upstream decoder. The [common scorer](../toprec/score.py) accepts either W ordering.

Run these commands at the repository root. For scoring only, use the [saved predictions](../REPRODUCE.md) without installing either framework. For training, first build `work/selection/` with the two files described in the [training guide](../REPRODUCE.md). Use Python 3.11 and a CUDA GPU for training.

```bash
python -m pip install -r baselines/requirements.txt
mkdir -p work
```

## SPA-Net

[Upstream revision](https://github.com/Alexanders101/SPANet/tree/46c68051fbc6178b932b8eec562c792886769511) · [Input specification](spanet/event.yaml) · [Training options](spanet/training.json)

The adapter uses the stored training normalisation for 22 jet features and 10 validity indicators. The native validation metric distinguished the two W orders. It selected epoch 20 of 50. The effect of that selection criterion on the final gap is unknown.

```bash
git clone https://github.com/Alexanders101/SPANet.git work/SPANet
git -C work/SPANet checkout 46c68051fbc6178b932b8eec562c792886769511
python baselines/spanet/prepare_eval.py --raw "$RELEASE/hdf5/validation-000.h5" --split full_validation --out work/spanet
PYTHONPATH="$PWD/work/SPANet" python baselines/spanet/infer.py \
  --converted work/spanet/full_validation.h5 --keys work/spanet/full_validation_keys.h5 \
  --output work/spanet.npz
```

For a new fit, prepare the two inputs and start the trainer. The full validation and test files do not enter training.

```bash
python baselines/spanet/prepare_eval.py --raw work/selection/train-000.h5 --split train --out work/spanet
python baselines/spanet/prepare_eval.py --raw work/selection/validation-000.h5 --split val --out work/spanet
PYTHONPATH="$PWD/work/SPANet" python baselines/spanet/train.py train
```

## HyPER

[Upstream revision](https://github.com/tzuhanchang/HyPER/tree/f6ad78bf06439d7d191f04d9695aa666947af44c) · [Input conversion](hyper/convert.py) · [Decoder](hyper/decode.py)

The reference used three message-passing steps and selected epoch 36 by validation hyperedge fuzzy accuracy. The reported result uses greedy decoding. The local `torch_scatter` adapter supplies the two operations used by this version of HyPER.

```bash
git clone https://github.com/tzuhanchang/HyPER.git work/HyPER
git -C work/HyPER checkout f6ad78bf06439d7d191f04d9695aa666947af44c
PYTHONPATH="$PWD/work/HyPER" python baselines/hyper/predict_final.py \
  --hdf5 "$RELEASE/hdf5/validation-000.h5" --output work/hyper.npz
```

For a new fit, create the batches from `work/selection/` and train.

```bash
PYTHONPATH="$PWD/work/HyPER" python baselines/hyper/prepare.py
PYTHONPATH="$PWD/work/HyPER" python baselines/hyper/train.py train
```

Both inference commands use the bundled weights. To compare the new validation predictions with the saved ensemble assignments, run

```bash
python -m toprec.score --split validation --hdf5 "$RELEASE/hdf5/validation-000.h5" \
  --prediction mixed results/validation/mixed.npz \
  --prediction SPA-Net work/spanet.npz --prediction HyPER work/hyper.npz \
  --out work/baseline-replay.json
```
