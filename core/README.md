# Reading the core results

Start with the [file map](DATA_DICTIONARY.md). The first four tables below cover the two comparisons reported by `python -B run_checks.py --summary` from the top directory.

| Question | Recalculate from | Compare with |
|---|---|---|
| Does the effect of filtering depend on the target? | [IPN participant means](results/audit_ipn_units.csv) | [IPN contrasts](results/ipn_summary.csv) |
| Does the effect change under an image patch? | [Motion estimates by unit](results/audit_motion_units.csv) | [Paired contrasts](results/paired_contrasts.csv) |
| How much does one person affect a six-person comparison? | [Individual omissions](results/omission_by_person.csv) | [Omission ranges](results/omission_summary.csv) |
| What does an equal blend cost on these images? | [Errors and bounds by unit](results/compromise_units.csv) | [Blend summary](results/compromise_summary.csv) |

## Pairing and denominators

Pair rows by the coded group within each experiment. Codes have meaning only in their own table and cohort. The six IPN participants held out from training are a different sample from the six DexYCB participants observed by two cameras. Within DexYCB, changing the camera changes the observations while keeping those people fixed.

For IPN, the 31 leave-one-out fits share much of their training data. For the initial DexYCB comparison, the 49 sequence means condition on four people. The [coverage table](results/eligibility_reasons.csv) shows how eligibility changes the population under study.

## Further checks

The [aggregate verifier](scripts/verify_aggregates.py) reconstructs paired estimates, intervals, multiple-testing adjustments and omission results. It also checks the bounds on the observed excess error. The [plotter](scripts/draw_figures.py) uses the numerical tables listed in the file map.

The [analysis records](analysis_records/) document design choices, including decisions made after inspecting preliminary results. The [input notes](INPUTS.md) list additional files required for refitting or estimating image motion. The [inventory](inventory.csv) lists the files in this copy.

The [project description](../README.md) records the author’s role and the use of software assistants. The scripts do not call an external model to produce estimates.
