# What drives the reconstruction errors?

## Selecting jets and assigning roles

On the official test split, the ensemble made 5,604 mistakes in 20,821 events with at least six jets. In 4,662 of those mistakes it selected at least one jet outside the matched four. In 2,201 cases a single extra jet replaced a W daughter while the other three assignments were correct.

[Error categories](../figures/assignment-errors.pdf) · [Examples with multiple changes](../figures/mixed-errors.pdf) · [Reconstructed W and top masses](../figures/mass-assignments.pdf)

## Controlled comparisons

For a separate compact graph, each variant trained on the same 83,546 events for six epochs with two matched seeds. Evaluation used another 20,000 events from 50 files in the training split. Changes are in percentage points of all 20,000 events. The intervals use 4,000 paired file resamples.

| Change | Full assignment (95% interval) | b roles exchanged | Wrong jet set |
|---|---:|---:|---:|
| Add charge inputs with lepton sign fixed to +1 | +0.38 [0.13, 0.63] | −0.40 | −0.02 |
| Replace the fixed sign with the measured sign | +2.38 [2.06, 2.69] | −1.38 | −0.56 |
| Enable jet-to-jet messages with the measured sign already included | +0.41 [0.16, 0.67] | +0.02 | −0.41 |

The first two rows are successive changes. The third compares the signed model with and without messages. These estimates apply to the compact graph. At full training scale, two additional controls on the 60,000 selection events gave small, inconclusive changes. Charged jet pull fixed 827 and spoiled 825 assignments. Scoring unassigned jets gained 0.015 points averaged across three paired seeds.

## Confidence and charge

On the **100,000 test events**, the [reliability diagram](../figures/calibration-reliability.pdf) compares confidence with observed full-event accuracy in [15 bins](calibration-bins.csv). The [expected calibration error](calibration.json) was 0.32 percentage points. The confidence cut above 0.90 retained 59,429 events, of which 58,276 were fully correct.

On the **60,000 checkpoint-selection events**, a cut at 0.90 retained 35,743 events and increased W-pair purity from 90.47% to 98.96%. The mean signed charge of the truth-matched W pair shifted from −0.382 to −0.406. Even perfect reconstruction of the selected subset would therefore give a different mean from the inclusive sample.

For each assignment, multiply the sum of its two reconstructed W-jet charges (κ = 0.5) by the lepton sign. Averaging this quantity over the complete assignment distribution reduced the event-level RMS error from 0.2268 to 0.1917. The reduction was 15.5% (95% interval 14.4–16.5%). The model uses jet charge as input. This check on simulation leaves open the question of bias in collision data.

[Charge selection and errors](../figures/charge-validation.pdf) · [Numerical results](charge.json)

From the repository root, after [preparing the selection subset](../../REPRODUCE.md), the first command uses the saved W membership probabilities. The second requires the official test shard. The plotting commands read the shipped aggregates and write to `work/figures/`.

```bash
python -m toprec.analysis.charge --hdf5 work/selection/validation-000.h5 --out work/charge.json
python -m toprec.analysis.calibration --hdf5 "$RELEASE/hdf5/test-000.h5" --out work/calibration
python -m toprec.analysis.plot_charge
python -m toprec.analysis.plot_calibration
```
