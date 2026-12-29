# How label filtering changes reliance on optical flow in hand keypoint repair

Two detectors see a hand before and after a gap. How much should the repair follow the motion inside the gap? We fitted the same model to two sets of training labels. Fit **A** used all classifiable labels. Fit **F** omitted exact copies and local midpoints.

## Check the main estimates

Download the source archive, extract it and run the following command from its top directory with Python 3.12. This check uses the standard library and reads four small CSV files after verifying the file hashes.

    python -B run_checks.py --summary

The program subtracts A's error from F's within each participant or sequence. Negative numbers favour F. The two experiments then ask different questions.

| IPN HandS | People | Difference between target classes |
|---|---:|---:|
| Held out | 6 | −0.822 px |
| Leave one participant out | 31 | −1.318 px |

The last column gives the effect on non-patterned targets minus the effect on patterned targets. In the held-out group the two effects were −0.366 and +0.456 pixels. Pooling the targets hides this difference. [Participant means](core/results/audit_ipn_units.csv) · [Estimates and intervals](core/results/ipn_summary.csv)

| DexYCB | Averaging unit | DIS | CoTracker3 |
|---|---|---:|---:|
| Initial set | 49 sequences from 4 people | +8.385 px | +4.625 px |
| Camera 1 | 6 additional people | +2.462 px | +1.635 px |
| Camera 2 | The same 6 people | +4.243 px | +6.459 px |

Here the entries give the change in F minus A after inserting a patch between fixed endpoints. On the initial DIS sequences, F went from 0.302 pixels ahead to 8.083 pixels behind. A positive change can also leave F ahead, as it did for the [network trained from scratch](extensions/summaries/S29_transfer.csv). [Unit means](core/results/audit_motion_units.csv) · [Paired estimates](core/results/paired_contrasts.csv)

## Reproduce the analysis

| Task | Command |
|---|---|
| Check the file inventory | `python -B run_checks.py --checksums-only` |
| Check intervals, exclusions, contrasts and bounds | `python -B run_checks.py --no-plots --out checked` |
| Run the checks and draw the figures | `python -B run_checks.py --out rendered --plot-python PATH_TO_PLOT_PYTHON` |

Use a new output directory for each run. The numerical checks require [NumPy, pandas and SciPy](core/requirements-numeric.txt). For figures, add Matplotlib 3.11.2 to that environment. The core figures use [a second environment](core/requirements-plot.txt) with ReportLab. Pass its Python executable in place of `PATH_TO_PLOT_PYTHON`. Font choices and the optional byte-for-byte comparison are explained in [the environment notes](core/ENVIRONMENT.md).

The checks work offline. They start from coded unit means and aggregate tables. They cannot verify how annotations were made or recover estimates for failures outside the retained sample.

## What the files cover

- [Main results and Sections S1–S8](core/README.md) link estimates to their inputs.
- [Section S9](extensions/README.md) covers changes of label pool, network, intervention, evaluation rule and flow estimator.
- [Input requirements](core/INPUTS.md) describe how to use separately authorised benchmark files for further analysis.

This public copy can draw Figures 2 and 4–9, S1 and S3–S5. The examples in Figures 1 and 3 and the graphical abstract require selected case data. Figure S2 requires fitted linear coefficients. These inputs, along with videos, individual predictions, model weights and linkage keys, are excluded.

The author conceived the question and core method, designed the experiments and interpreted the results. OpenAI Codex (GPT-6) assisted with the derivations, text, analysis and plotting code, and numerical checks. Tencent WorkBuddy assisted with internal review and supplementary analyses.

The files carry no right to redistribute third-party benchmarks. Consult the terms of each provider before sharing derived material.
