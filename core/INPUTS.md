# Input provenance and replay layers

## Layer 1. Aggregate checks

The default repository runner uses aggregate tables and coded means. Examples, fitted matrices and raw motion records are excluded. The following layers document optional operations requiring separate access. Figures 1, 3, S2 and the graphical abstract are omitted from the default drawing list. No permissions are conferred by this documentation.

## Layer 2. Refit and summarize from position-level inputs

Only the authorized local numerical archive contains the following data in its data directory. These inputs are not necessary for the review workflow. Keep indices in their stored order.

| Inputs | Content and row alignment |
|---|---|
| ipn_frames.csv.gz, ipn_inner_products.npz | One row for each of 15,538 single-hand positions. Array gram has shape (15538, 21, 6) and follows the row column of the frame table. |
| ipn_ct3_inner_products.npz | Point-track version with the same row keys and target norms. Includes query residuals, visibility and radius. |
| ipn_label_intervention.npz | Training-position indices and sufficient statistics for the midpoint, previous, following and chord substitutions. |
| ipn_disagreement.csv.gz | Distance between forward and backward paths, keyed to the IPN row. |
| anchor_windows.json.gz, external_windows.json.gz | Locked endpoints, scoring times and detector coordinates for 2,306 initial masked intervals and 27,082 other distinct intervals. A window may belong to overlapping views. |
| factorial.csv.gz, external_dex.csv.gz, external_ho.csv.gz | Per-position errors under original images and the applicable image controls. HO-3D estimates for modified images remain confined to the internal archive. |
| boundary.csv.gz, bounded.csv.gz, negative.csv.gz | Norm-identity diagnostics, displacement limits, equal blends and location-free field controls. |
| paired_ct3_pilot, paired_ct3_A, paired_ct3_B, paired_ct3_natural (all .csv.gz) | Direct, corrected and transferred point-track errors for the initial set, fixed cameras and natural gaps. |
| ct3_refit.csv.gz | Independent repeat using refitted IPN coefficients and time-averaged gains. Original and patched conditions for masking, original only for natural gaps. |
| external_scale.csv.gz, vera_scale.csv.gz | Reference radius and triplet information as applicable, keyed to scoring frame. |
| detector_counts.csv.gz, context_ipn.csv.gz, context_dex.csv.gz | Detector availability and temporal baseline scores for the matched context subset. |
| cohort_index.csv, camera_scores.csv.gz, enrolment.csv, run_index.csv.gz | Stream selection, alternative camera scores, coverage and failure runs. |
| ipn_runs.csv.gz, vera_runs.csv.gz | Reference availability and first reason for exclusion in each simultaneous failure. |
| vera_scores.csv.gz | All candidate VERA-Hand positions, the detector and sampling screens and the scores against the two reference streams where defined. |
| tracker_index.csv.gz, tracker_inner_products.npz, pilot2_ct3_fixv4_combined_frame_scores.csv.gz | Earlier, separately selected 37-sequence check. Do not merge these positions into the main paired experiment. |

The six inner-product channels are (T·T, G·G, R·R, T·G, T·R, G·R) at each joint. T is reference minus chord. The two-component model uses whole-hand G and residual R. Average across joints for the two linear systems, then take square roots at individual joints before averaging for the reported error. Reversing the order of these operations changes the metric.

When original source records use the names clean and all, interpret them only through the actual training counts. The 11,974-position legacy fit and 11,878-position A fit have different coefficient matrices. Only the latter defines the primary contrast.

## Layer 3. Optional reconstruction from authorized local sources

This level requires the original contributor-specific caches, video decoding environment and subject or sequence manifest. It is not a download-and-train workflow. The generated score archives do not recreate missing videos or landmarks. Use each program's --help for its arguments. Specify new output and partial-result directories, retaining the same input versions. Never mix saved parts across checkpoint, code or data changes.

- prepare_ipn.py reads results/frozen_natural.csv, results/frame_audit.csv.gz, results/natural_audit.csv, cache/tracks and cache/natural+short relative to the IPN cache root. The trajectory arrays are complex 2-D positions. P, H and G denote Hands, Holistic and reference positions. Suffixes n and s indicate counts and side. The directed chains are stored by gap ID. prepare_cases.py needs the same cache and the derived IPN scores. prepare_disagreement.py rebuilds path separation. analyse_targets.py can derive its replacement statistics from the original cache.
- prepare_enrolment.py evaluates the camera choices and reconstructs the detector gates. It checks scoring times and both endpoint arrays against the locked window manifests. The IPN ledger checks all simultaneous failure runs, including excluded ones. prepare_coverage.py exports detection counts. prepare_context.py uses outside observations up to five frames from each endpoint. prepare_reference_scales.py extracts the normalization inputs.
- replay_flow.py reads local DexYCB camera folders. replay_external.py also understands the ParityLab sequence export (frame locators, metainfo and camera data), and HO-3D training sequences with rgb and meta folders. replay_limits.py and replay_boundary.py use the same window manifests. replay_negative.py recomputes the negated and translated field controls. Use benchmark data only as authorized. The paper's HO-3D comparisons are restricted to original images.
- replay_vera.py takes an IPN root, local VERA annotation root and FFmpeg executable. IPN_Hand/videos and IPN_HandS_annotations/frame_counts.csv belong under the IPN root. The random masking schedule is drawn before checking eligibility.
- replay_ipn_tracker.py requires the aligned video folder, source cache, checkpoint and a local manifest with video, sha256, sha256_recheck and alignment_status. It checks the recorded video hash before inference. replay_paired_tracker.py and replay_ct3_refits.py use licensed local image sources and the offline checkpoint. CoTracker must be importable by Python. The programs do not fetch weights.
- prepare_tracker.py supports an earlier cache of corrected track records. Process only known, trusted local input files. No pickle-format files are included with either archive.

All eligible natural runs have detections on both ends. Masked windows may start inside a continuous sequence with temporally stateful detector outputs. The method uses both endpoints and is offline. Frame indices in the paired image analyses refer to the source sequence, not to a batch offset.

## Data and software providers

Use the publication references for attribution and consult current provider terms. These links identify sources and confer no additional rights.

- [IPN Hand](https://gibranbenitez.github.io/IPN_Hand/)
- [IPN HandS annotations and video timeline](https://github.com/GibranBenitez/IPN-hand/blob/master/README_HandS.md)
- [VERA-Hand](https://github.com/GibranBenitez/VERA-Hand)
- [DexYCB](https://dex-ycb.github.io/)
- [HO-3D and terms of use](https://github.com/shreyashampali/ho3d#terms-of-use)
- [CoTracker](https://github.com/facebookresearch/co-tracker)
- [MediaPipe](https://github.com/google-ai-edge/mediapipe)
- [OpenCV](https://github.com/opencv/opencv)
