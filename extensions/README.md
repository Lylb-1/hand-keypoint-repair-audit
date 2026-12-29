# Supplementary experiments

Distances are in pixels. Each error averages 21 Euclidean joint distances. Empty cells mark quantities that do not apply. Tables S19, S21, S26 and S29 use participant-level contrasts for IPN. The initial DexYCB transfer experiments give the 49 sequences equal weight, conditional on four people.

## Which contrast is being tested?

**IPN.** For each person, calculate F minus A separately on non-patterned and patterned references. Subtract the second value from the first. This gives `I_clean`. Repeat with sampled motion perturbations to get `I_pert`. The column `S_like` contains the change in this interaction.

**DexYCB.** Compare F minus A between the same images with and without a patch. The difference, patched minus original, is `S`. Check the two signed errors before concluding that the models exchanged rank. [Table S20](summaries/S20_transfer.csv) and [Table S29](summaries/S29_transfer.csv) illustrate the distinction.

## Table notes

| Table | What to check |
|---|---|
| [S18](summaries/S18_boundaries.csv) | The copy residual chooses one neighbour for all joints. The midpoint residual uses the second difference. The score takes the smaller residual. In [Figure S3](summaries/FigS3_log_bins.csv) the display floor is 10⁻¹⁵ pixels and bins span half a decade. The gap and reference-run panels use different populations. |
| [S19](summaries/S19_model_capacity.csv) and S20 | The directional fit has four coefficients per direction. `train31` denotes leave-one-participant-out prediction. The transfer fit uses all 31 development participants. S20 uses paired t intervals. The main sequence analysis uses resampling. |
| [S21](summaries/S21_residual.csv) | `Lin` and `Net` identify the linear and residual fits. At [epoch zero](summaries/S21_epoch_zero_abs_difference.csv) the head retains a small random correction. The two Asub rows describe the matched-size diagnostic. |
| [S22](summaries/S22_patch.csv) | The size factor multiplies palm radius to define half-width. Both smoothed trajectories still use reference locations. [Figure S5](summaries/FigS5_length.csv) groups the changes by gap length. |
| [S23](summaries/S23_calibration.csv) and [S24](summaries/S24_side_rules.csv) | A and B in the pool codes denote cameras 1 and 2. The six-person sets are nested in the ten-person sets. The 10-pixel rates in S24 use distance alone. Main-text success also requires the correct side. |
| [S25](summaries/S25_temporal_context.csv) | Of 11,675 positions with context, 79 lack classifiable triplets. The two split columns retain 8,949 and 2,647 positions. Smoother indices 0 through 7 correspond to powers of ten from −2 through 5. |
| [S26](summaries/S26_pool_scores.csv) and [S27](summaries/S27_summary.csv) | P uses patterned labels. Psub matches the sample count of F. IPN averages five predicted poses before scoring. DexYCB averages their errors. The [gain file](summaries/S26_pool_gains.csv) reports the fraction of clipped values above 0.999 in its last column. |
| [S28](summaries/S28_speed_contrasts.csv) | Quartile means include every unit in that quartile. Their paired difference includes only units in both. Just two to seven units enter each comparison. |
| S29 | The 2,306 windows are indexed by participant, sequence, camera and both endpoints. Windows sharing a start time can end at different frames. |
| [S30](summaries/S30_flow.csv) | All three estimators use the same 4,638 positions. Motion averages the lengths of the changes in joint displacement, first across joints, then positions and sequences. |

The additional comparisons are exploratory. The paired unit intervals answer a conditional question about the observed samples. Several evaluations reuse the same participants.

## Optional reaggregation with separately obtained inputs

The default runner uses only the supplied summaries. The programs below require separately authorised scores or caches. Use `--help` on each entry point to check its arguments and write results to a fresh directory.

| Program in optional/ | Required numerical inputs | Coverage |
|---|---|---|
| aggregate_models.py | IPN generalized predictions and scores, residual and from-scratch predictions and summaries | Reconstruct the four model families and check the participant-level network summaries for S19, S21 and S29 |
| redo_transfer.py | Fitted gain matrices and initial DexYCB trajectory arrays plus window index | Re-evaluate five transfer configurations for S20 |
| reaggregate_gates.py | Side-rule position scores and the unique gap motion index | Rebuild S24 and S28 with canonical subject codes and common-unit contrasts |
| refit_pools.py | IPN frame index, inner products, IPN and DexYCB trajectory caches and normalised motion perturbations | Refit S26 and S27 with separate held-out and fold arrays |
| refit_tcn.py and network_defs.py | IPN frame index, IPN and DexYCB trajectory caches and summaries/S29_epochs.csv | Refit held-out models for S29 and evaluate transfer using the complete key |

The temporal refit uses PyTorch 2.5.1. GPU arithmetic can affect exact values. The optional `--legacy` diagnostic measures the effect of collisions when windows are identified by start time alone. Use the complete key for analysis. Keep any individual records generated by these tools outside the repository.
