# Jet assignment in semileptonic top-quark pair events

**Jason Huang, Prince Kumar and Don van Beusichem** · Brown University · PHYS 2550

Given a lepton, missing transverse momentum and up to ten jets, which four jets came from the top-quark decays? We assign one b jet to each top and two jets to the hadronic W. The W daughters can exchange places. Each jet can fill only one role.

The five-network ensemble recovered **84,649 of 100,000 fully matched test events** in CMS Run 3 simulation. With six or more jets, it selected the wrong set of four jets in 83.2% of its failures. Changing roles within that set could only fix the remaining 16.8%.

[Benchmark tables](results/benchmark.md) · [Error breakdown](results/figures/assignment-errors.pdf) · [Charge and calibration](results/diagnostics/README.md) · [Reproduction guide](REPRODUCE.md)

## Full-event accuracy

Every model below trained on the same 800,000 events. Each single-model row uses seed 42. The last column is a subset of the test sample.

| Method | Validation (100,000) | Test (100,000) | Test, ≥6 jets (20,821) |
|:--|--:|--:|--:|
| **Mixed ensemble** | **84.666%** | **84.649%** | **73.085%** |
| Binned merged graph | 84.447% | 84.458% | 72.787% |
| Two-stage HyTOP | 84.326% | 84.363% | 72.653% |
| SPA-Net | 82.309% | 82.331% | 68.642% |
| HyPER | 82.055% | 81.939% | 68.714% |

Relative to the single binned graph, the ensemble corrected 1,228 test errors and introduced 1,037. The net gain was **0.191 percentage points** (paired 95% interval 0.090 to 0.296). The gains over SPA-Net and HyPER were 2.318 and 2.710 points. The methods use different input representations, training schedules and checkpoint criteria, so the comparisons measure complete systems.

## How the networks work

![The merged graph scores the two sides of the decay separately. Two-stage HyTOP ranks all assignments and then rescores a shortlist.](results/figures/architecture.png)

The [merged graph](toprec/merged_graph) updates jets and directed jet pairs. It scores each legal assignment by adding a hadronic and a leptonic score. The binned variant encodes continuous inputs using training quantiles.

[Two-stage HyTOP](toprec/hytop) includes the lepton and missing momentum as graph nodes. A lightweight head ranks all assignments. A joint head rescores up to 40 of them, or 100 when there are at least seven jets.

The [ensemble](toprec/ensemble.py) aligns assignments before averaging probabilities. Each of the three binned graphs gets weight 1/6 and each of the two HyTOP models gets 1/4. A candidate outside a HyTOP shortlist gets zero probability from that member. The two plain graphs are comparison models.

## Check the release

With Python 3.11 or 3.12, run these commands from the repository root. The checks require neither a GPU nor the simulation files.

```bash
python -m pip install numpy==1.26.4 h5py==3.11.0
python -m unittest discover -s tests -v
```

The checks cover event identity, W exchange symmetry, legal assignments, model hashes and saved prediction files. [Reproducing the accuracies](REPRODUCE.md) requires the original TT2Q data.

| Directory | Contents |
|---|---|
| [toprec](toprec) | Model definitions, training, ensemble prediction, scoring and analysis |
| [checkpoints](checkpoints) | Seven trained graphs with their configurations and preprocessing statistics |
| [baselines](baselines) | Full-feature SPA-Net and HyPER adapters, training settings and inference weights |
| [data](data) | Schema, split checksums and exact checkpoint-selection rows |
| [results](results) | Event-keyed predictions, paired comparisons, diagnostic tables and figures |
| [tests](tests) | Lightweight consistency checks |

## Scope and provenance

The data release contains fully matched events from one simulated production. All four decay quarks must match distinct reconstructed jets. The reported efficiencies are conditional on this requirement. The validation results include the 60,000 events used to select checkpoints. Earlier project studies had already used parts of the test split. We fixed the five members, their weights and the scoring rule before the full comparison.

This repository collects the final PHYS 2550 analysis from the [group project](https://github.com/princek880/top-reconstruction/tree/43ab92ed18022eeee8a678dac1e7cf14398e2f8a) and the associated training and analysis records. The original repository retains the development history. The external reference models are [SPA-Net](https://arxiv.org/abs/2309.01886) and [HyPER](https://arxiv.org/abs/2402.10149).
