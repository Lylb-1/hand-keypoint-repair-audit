# Supplementary analyses

The CSV files in `summaries/` contain numeric inputs for Figures S3–S5 and Tables S18–S30. Missing entries denote quantities that do not apply to that row. Errors are mean Euclidean distances over the 21 joints in pixels. Unless stated otherwise, contrasts specify the first fit minus the second. Intervals in these supplementary comparisons use paired unit means. The participants or sequences in different rows can overlap.

## Results and checks

- **S18 and Figure S3**. A copy compares one pose to each neighbouring pose and uses the smaller of two maximum joint errors. A midpoint uses the maximum second difference. The score takes the smaller of these residuals. The log histogram uses half-decade bins with a display floor of 1e-15 pixels. The gap triplets and the unrestricted reference runs have different denominators.
- **S19–S20**. Polynomial, directional and joint-specific versions have 18, 8 and 126 coefficients. The directional design has four columns for each of two gains. The split named train31 is leave-one-participant-out. The six-person test uses fits on the complete development set. The transfer summaries average the initial 49 sequences equally. The clipped linear mean also appears in the core results, with a different interval procedure there.
- **S21 and Figure S4**. Lin and Net mean the primary linear predictor and the residual model. Epoch zero retains the initial, very small residual. The summaries distinguish unrestricted classifiable positions from side-matched positions. The two additional Asub rows describe a training-size diagnostic. Blank counts on absolute means are intentional.
- **S22 and Figure S5**. The letter r indicates the reference palm radius. The size setting specifies patch half-width. The smoothed placements still use reference hand locations.
- **S23–S24**. The convention flag is common to each pool. In the natural-gap summaries A and B in the pool names identify cameras 1 and 2. The numbers 6 and 10 denote nested sets of people. HO refers to HO-3D. The side-rule table uses only distance for its 10-pixel rates. The primary analysis additionally requires the correct side. Entries across eligibility rules are not independent counts.
- **S25**. The combined 11,675 positions include 79 without classifiable triplets. The other columns use 8,949 development and 2,647 held-out positions. The smoothing indices 0 to 7 correspond to powers of ten from -2 through 5.
- **S26–S27**. P uses all patterned labels. Psub is the matched patterned pool called P with subscript m in the tables. The held-out and five-fold predictions use distinct arrays. The former group is included in the latter evaluation. The reported gains average over fits. IPN averages predictions over five draws before scoring. DexYCB averages their errors.
- **S28**. Anchor and local speeds use a common availability mask. The two outer-quartile estimates use all contributing units. The change uses only common units. Wide intervals, in some cases with only two pairs, should not be read as equivalence.
- **S29**. The network predicts offsets from the chord directly. Its DexYCB input neighbourhood uses a unique participant, sequence, camera and both endpoints. Each of the 2,306 windows has distinct interior positions. The patch reduces the advantage of F without reversing the mean ranking.
- **S30**. Three estimators operate on the same 4,638 positions from 16 sequences. Mean chain displacement averages the Euclidean changes over joints, positions and then sequences.

The column I_clean is the F-minus-A error contrast on non-patterned IPN targets minus the corresponding contrast on patterned targets. I_pert repeats it with externally sampled motion perturbations. S_like denotes I_pert minus I_clean. On DexYCB the response S is the patched contrast minus the original contrast on the same sequences. A positive value alone does not imply a reversal. Most checks are exploratory.

## Optional reaggregation with separately obtained inputs

The default runner only needs the supplied summaries. The programs below are for holders of the matching licensed inputs and derived caches. They are not an end-to-end pipeline from videos. Run each with `--help` for argument names. Supply fresh output paths.

| Program in optional/ | Required numerical inputs | Coverage |
|---|---|---|
| aggregate_models.py | IPN generalized predictions and scores, residual and from-scratch predictions and summaries | Reconstruct the four model families and check the participant-level network summaries for S19, S21 and S29 |
| redo_transfer.py | Fitted gain matrices and initial DexYCB trajectory arrays plus window index | Re-evaluate five transfer configurations for S20 |
| reaggregate_gates.py | Side-rule position scores and the unique gap motion index | Rebuild S24 and S28 with canonical subject codes and common-unit contrasts |
| refit_pools.py | IPN frame index, inner products, IPN and DexYCB trajectory caches and normalised motion perturbations | Refit S26 and S27 with separate held-out and fold arrays |
| refit_tcn.py and network_defs.py | IPN frame index, IPN and DexYCB trajectory caches and summaries/S29_epochs.csv | Refit held-out models for S29 and evaluate transfer using the complete key |

The temporal refit uses PyTorch 2.5.1. GPU arithmetic and library versions can affect exact values. The optional legacy comparison in the temporal script is a diagnostic for collisions if a window is indexed by its start only. Use the complete key for results. The optional programs can produce restricted position or sequence records. Keep their outputs outside a shared working tree. No program downloads a benchmark or model checkpoint.
