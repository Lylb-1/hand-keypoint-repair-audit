# Data dictionary and evidence map

This dictionary describes the full study. For the files in the aggregate-only repository, see inventory.csv. Case inputs, model coefficients and individual scores are excluded.

## Estimands

A uses the 11,878 classifiable training positions. F uses 3,281 non-patterned training positions. X is an auxiliary fit that also uses the 96 unclassifiable training positions, for a total of 11,974. X is not the A comparator. The code retains the raw key M_clean_3281 for F to make the archived matrices unambiguous. Neither class establishes annotation provenance.

- One position is one scored interior time in a gap. The same frame can occur in multiple masked gaps. L is the number of interior frames. For endpoints a and b, L = b − a − 1, k = frame − a, u = k / (L + 1).
- chord is linear interpolation. flow denotes direct DIS in standard tables. time denotes the direct time-weighted CoTracker3 trajectory. In ipn_ct3_means, flow is the direct point trajectory, DIS is direct optical flow, and AA and FF are the point-specific fits. frozen_A and frozen_F there use transferred DIS coefficients.
- AA, AF, FA and FF are mean joint distances to the same reference. The first letter selects the whole-hand gain g. The second selects the residual gain r. Each distance is the average of 21 two-dimensional Euclidean distances in pixels. The partial VERA-Hand check averages only available joints.
- Filtering contrast Δ = FF − AA. Negative values favour filtering for error. Whole-hand contribution = ((FA − AA) + (FF − AF)) / 2. Residual contribution = Δ minus that contribution.
- Target interaction I = Δ on non-patterned positions minus Δ on patterned positions, formed inside each participant. The column named interaction in paired tracker tables has a different, motion-source interpretation specified below.
- Patch response S = Δ on patched images minus Δ on original images. A positive result means filtering becomes less favourable under patching. Original endpoint detections and endpoint images are fixed. jpeg is the recompression-only control. shift in negative_controls denotes a circular field translation.
- Tracker contrast D = S for CoTracker3 minus S for DIS with the same DIS-trained gains. In camera_interactions, camera2_minus_1 is the within-participant difference of D across views. In that file shared uses common coefficients and refit uses source-specific coefficients. same_time intersects the two views by participant, sequence, endpoint times and scored frame.
- In ct3_refit tables, frozen and native denote the contrasts using the transferred and source-specific fits on point tracks. fixed_native and fixed_frozen substitute time-averaged gains. The words frozen and fixed refer to the correction model. The neural tracker is always frozen.
- In disagreement tables, D in the underlying rule is the predicted displacement from the chord, in pixels. The rule uses F if this is greater than the directional separation. Coverage is computed at accepted positions using half that separation. position_matched is the expected error of uniform selection matched for unit, L and distance to the nearer endpoint.
- omission_by_person and omission_summary omit each evaluation participant once, keeping the fitted predictors unchanged. matched_support lists the common window and position counts and the within-person tracker comparisons. IPN P01–P06 and DexYCB D01–D06 are separate coded cohorts.
- compromise_units contains one row per averaging unit and image condition. Member codes are local to each sample. best is the mean of positionwise minima of the chord and FF errors. D is the mean distance between the two predictions. midpoint is their equal blend, distinct from a patterned reference. B10 caps FF at 10 pixels from the chord and midpoint10 applies the same cap to the blend. Suffix _bound averages the greater of the two distances from the output to the candidates at each position.
- compromise_summary averages the preceding values equally over units. benchmark is the mean positionwise minimum. excess is error minus benchmark and may be negative. bound is the mean worst-case excess over unrestricted references. effect is the paired difference from FF with the indicated uncertainty columns. The pointwise bound is applied before averaging.
- limit_means covers displacement limits in pixels. Maximum excess and window averages have distinct meanings. The limit applies to mean joint error at each position, not to the worst joint.

## Identifiers and counting

| Code | Population or condition |
|---|---|
| val6 | Six IPN participants excluded from coefficient fitting |
| train31 | Leave-one-participant-out predictions for the 31 training participants |
| other / nonpatterned | Complete triplet satisfying neither exact temporal rule |
| copy / linear | Numerical copy / local midpoint. Copies take priority |
| pattern / patterned | Union of copy and local midpoint |
| known / all | All classifiable positions in the IPN comparison |
| unavailable | Missing or inconsistent triplet |
| controlled / pilot | Initial DexYCB sample from participants 07–10, 49 contributing sequences for masking |
| 6A / 6B | DexYCB 01–06, fixed camera 1 / 2 |
| 4A / 4B | The four initial participants at the two fixed cameras |
| 10A / 10B | Ten-person pooled views, each including its corresponding six-person subset |
| 6rule | Reference-selected camera among the six additional participants |
| HO | HO-3D, proxy groups defined by rounded hand shape |
| VERA | VERA-Hand targets, scored independently of the IPN labels used for triplet classification |
| natural / synth / masked | Natural simultaneous detector failures / intentionally masked detections. No generated video is implied |
| P, C, S, D followed by digits | Coded held-out IPN, out-of-fold IPN, initial sequence or added DexYCB participant, respectively |

Cameras 1 and 2 correspond to 836212060125 and 840412060917. A source sequence seen twice does not add an independent person. Inspect the unit, kind, regime or condition, pool, target, method and term fields before comparing rows. Fixed-camera eligibility can vary across people and views. eligibility_reasons assigns exactly one exclusion to each rejected run. eligibility_funnel retains separate run and position denominators at each step.

## Intervals and endpoints

- n is the number of units contributing to an effect unless the table explicitly counts positions or labels. positions, n_scores and n_frames count scoring positions. windows are unique intervals within the specified sample. source_frames counts distinct frame keys. Averages weight units equally after computing the within-unit statistic.
- In tables with both lo/hi and tlo/thi, the former are paired percentile bootstrap limits and the latter paired Student limits. In ipn_summary, ipn_mirrored, ipn_selection and solver_contrasts, lo/hi alone are Student limits. Choose the interval indicated in the article. The primary IPN analyses and sets with fewer than ten participants use Student intervals. Other reported transfer intervals resample whole units. Intervals for the 49 sequences condition on the four participants.
- neg and pos count strictly signed unit effects. sign_p is two-sided, removing exact ties. t_p is the paired two-sided Student test. delete_min/max or delete_low/high are leave-one-unit-out extrema of the mean. BH_q refers to the separate nine-comparison family for each IPN evaluation. Holm adjustments cover the five retrospective contrasts in multiplicity. Intervals are pointwise except for the specified Bonferroni family. Sparse denominators and shared folds limit inference.
- succ5, succ10, succ20 and success are percentages meeting the stated error threshold with matching side. failure is the percentage with mean error above 20 pixels irrespective of side. nme is 100 times the mean of the per-position error divided by its reference palm radius. succ_relative uses one tenth of that radius as the threshold with matching side. Quantiles in error_descriptives are averaged within-unit summaries unless prefixed per_position.
- Blank values mean undefined or not applicable. They are never interpreted as zero. The VERA-Hand tag comes from the IPN reference triplet. Differences in the coordinates are descriptive, not an indicator of which source is correct.

## Map from figures to input tables

CSV names below omit the extension. The authoritative transformations are in scripts/draw_figures.py.

| Figure | Plotting inputs |
|---|---|
| 1 | data/case_geometry, data/case_repairs, data/model_matrices.json, ipn_summary |
| 2 | audit_ipn_units, ipn_summary, ipn_draws, replacement_means |
| 3 | data/case_index, data/case_geometry, data/case_trajectory. See case_selection for the tied central examples |
| 4 | mechanism_means, mechanism_length, external_length, audit_motion_units. For panel c, subtract AA_dis from FF_dis per sequence and condition. Plot both conditions in ascending order of the paired patch shift |
| 5 | norm_decomposition, fixed_gain_control |
| 6 | endpoint_contrasts, error_descriptives, eligibility_funnel |
| 7 | paired_length, paired_contrasts, audit_camera_units, camera_interactions. Panel d joins the two time selections by the same coded participant after differencing camera 2 and camera 1 |
| 8 | limit_means, the sharp bound in Eq. (13), and compromise_summary with the per-position better of C and F as a comparator |
| 9 | Analytic upper bound in Eq. (14), disagreement_contrasts and disagreement_summary. Coverage is pooled over accepted positions |
| S1 | ipn_success_curves, ipn_bands |
| S2 | ipn_coefficients, ipn_ct3_coefficients, ipn_ct3_contrasts, ct3_refit_length, ct3_refit_extremes |
| Graphical abstract | data/case_index, data/case_geometry, mechanism_length, mechanism_means |

All tables are in results unless otherwise indicated. The three cases use one common translation and isotropic scale within each row of Fig. 3. The two tied central positions in each even-sized stratum are both recorded. The shorter gap is illustrated. The six poses in Fig. 1 use a separate shared translation and scale. No reference pose is used as an endpoint detection.

## Map from tables to inputs

| Article or supplement | Primary tables and analyses |
|---|---|
| Evaluation design and inclusion | cohort_support, eligibility_reasons, eligibility_funnel, side_calibration, vera_eligibility, ipn_summary |
| IPN and verified targets | ipn_summary, ipn_mirrored, ipn_selection, vera_labels, verified_labels, reference_agreement, reference_interactions |
| Coordinate and sampling controls | ipn_controls, ipn_draws, replacement_means, replacement_draws |
| Masked and natural errors | error_descriptives, endpoint_contrasts, external_means, external_contrasts, vera_means, vera_contrasts |
| Motion and image perturbation | mechanism_contrasts, paired_means, paired_contrasts, matched_camera_times, negative_controls, window_selection, participant_weighting |
| Appendices A–C | model_ablations, ipn_coefficients, context_summary, smoother_grid, tracker_means, tracker_contrasts, paired_diagnostics |
| Appendices D–E | multiplicity, ipn_threshold_tests, ipn_bands, error_descriptives, solver_diagnostics, solver_contrasts, ct3_refit_replication, ct3_refit_means, ct3_refit_contrasts |
| S1 | ipn_threshold_tests |
| S2–S3 | eligibility_reasons, eligibility_funnel |
| S4–S6 | error_descriptives, endpoint_contrasts, cohort_support, vera_eligibility, verified_labels, reference_interactions |
| S7–S10 | ipn_ct3_means, ipn_ct3_contrasts, ct3_refit_means, ct3_refit_contrasts, matched_camera_times, paired_means, paired_contrasts, negative_controls |
| S11–S12 | disagreement_summary, disagreement_contrasts |
| S13–S15 | audit_ipn_units, audit_camera_units, omission_summary, omission_by_person, matched_support, eligibility_reasons, endpoint_contrasts and error_descriptives |
| S16–S17 | compromise_units and compromise_summary |

The separate tracker_* tables concern the earlier 37-sequence diagnostic only. The main matched point-tracking comparison is paired_* and the second independent pass is ct3_refit_*. The earlier diagnostic must not be pooled with the main windows.
