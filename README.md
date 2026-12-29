# How label filtering changes reliance on optical flow in hand keypoint repair

This package accompanies a study of temporal hand keypoint repair. It tests how the filtering of training labels changes the errors of models that use motion between two fixed endpoints. A uses all classifiable training targets and F uses targets without the specified temporal patterns.

This repository contains analytical programs, aggregate tables, coded unit summaries and binned plot inputs. It excludes individual hand examples, trajectories, per-position prediction files, fitted matrices, neural-network weights, manuscript files and author contact information.

## Run the checks

Use Python 3.12 or a compatible later version. From this directory, verify the integrity of the source tree with the standard library alone.

    python -B run_checks.py --checksums-only

For numerical checks, use the environment specified in core/requirements-numeric.txt.

    python -B run_checks.py --no-plots --out checked

For figures, add Matplotlib 3.11.2 to the numerical environment. Install core/requirements-plot.txt in a separate Python environment for the ReportLab plates. Supply that interpreter as the last argument.

    python -B run_checks.py --out rendered --plot-python PATH_TO_PLOT_PYTHON

Use a fresh output directory. Keep assertions enabled. The runner makes no network requests. It checks paired estimates from coded means, confidence intervals, multiplicity and mathematical identities, including leave-one-participant-out sensitivity. It also checks counts, matched estimates and contrast definitions for the additional analyses. The numerical checks are conditional on the distributed inputs. They cannot verify how a provider produced a reference label.

The default run reproduces Figures 2 and 4–9 and Supplementary Figures S1 and S3–S5. Figures 1 and 3, S2 and the graphical abstract need case-level inputs or fitted coefficients that this repository omits. The complete drawing code remains available for use with separately authorised inputs. The optional --require-identical flag checks the original figure hashes. Font versions, numerical libraries and operating systems may change file bytes even when the estimates agree. Use the font environment variables described in core/ENVIRONMENT.md when Arial is unavailable.

## Map of the evidence

| Directory | Contents |
|---|---|
| core/results | Article estimates, coded unit tables and Sections S1–S8 |
| core/scripts | Analysis and drawing programs, including optional licensed-input adapters |
| core/analysis_records | Analysis decisions and sensitivity plans, some written after initial results |
| extensions/summaries | Section S9, Tables S18–S30 and inputs for Figures S3–S5 |
| extensions/optional | Additional analyses for holders of separately authorised input files |

See [the core dictionary](core/DATA_DICTIONARY.md) and [supplementary analysis notes](extensions/README.md). The two IPN evaluation designs and multiple DexYCB views overlap. The 49 sequences come from four participants. Sequence intervals describe these people conditionally. The negative interaction on IPN and a positive change under a DexYCB image patch address different questions.

## Scope and access

Re-estimation from raw videos requires original benchmark permissions, detector and trajectory caches, and the specified model checkpoints. See [input provenance](core/INPUTS.md). No benchmark rights are conveyed here. Do not add restricted inputs or generated raw diagnostics to the shared directory. No blanket licence is asserted for third-party content.

OpenAI Codex (GPT-6) assisted with analysis code, numerical checks, documentation and plotting. Additional analyses supplied through WorkBuddy informed the robustness evaluation. Plots are rendered from numerical data or mathematical expressions.
