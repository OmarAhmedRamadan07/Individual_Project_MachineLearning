# MSM Project: What Is Finished (core code, imi_vm20i)

Updated on 5 December 2026 against the project folder (`MSM_Project/`). All 14 notebooks have every code cell executed with no errors, and each has a written Findings cell.

## Shared helper code (`shared/`)
| File | Purpose |
|---|---|
| msm_common.py | feature list, window and fold loading, per-fold preprocessing fitted on training runs only, no-run-overlap check |
| msm_audio.py | sound envelope, controller on a time grid, label indicator, lag search |
| msm_eval.py | seed, PR-AUC, threshold at fixed FPR, recall at FPR, Brier and ECE, results by group, bootstrap over runs |
| msm_paths.py | finds Data/ and routes each output to its task folder |
| msm_transfer.py | soft-label student, cross-fitted teacher, recoverability, diagnostic benefit, transfer weights, paired bootstrap |

## Notebooks
| # | Notebook | Result |
|---|---|---|
| 01 | Data loading and sensor availability | 3 machines, 69 runs, 17,078 s labelled; 5 availability tables |
| 02 | Run audit (all 69 runs) | one schema per machine, timestamps monotonic, speed and load present with 0% missing; audio length differs in dataset24 and dataset7 |
| 03 | Run inventory | 2,575 label segments, totals match the paper; tmf_vf10 abnormal segments = 5 runs, 6 episodes |
| 04 | XML mapping | 76 of 81 controller columns confirmed; units rev/min and percent; mode, positions, timers stay excluded |
| 05 | Split manifest | fold_1 and fold_2, complete runs and conditions in one partition, SHA-256 frozen |
| 06 | Whitelist and windows | only spindle speed and load allowed; 7,818 causal 1 s windows (5,544 normal, 2,274 abnormal) |
| 07 | Speed leakage check | speed identifies the setup, so the main student uses load only |
| 08 | Audio-controller alignment (first attempts) | controller reports about 0.45 s after the sound |
| 09 | Audio alignment with labels (final) | offset confirmed by two methods (difference 0.00 s); dataset5, 22, 33 excluded |
| 10 | Audio features | 24 sound features, 7,714 windows from 30 runs |
| 11 | Baselines | student, speed ablation, teacher, standard distillation, confidence-weighted distillation on both folds |
| 12 | LUPI, cost, harmful transfer | generalized distillation and hallucination; cost table; per-run comparison with a paired bootstrap |
| 13 | Selective transfer | recoverability, diagnostic benefit, weighted distillation, 5 ablations; not better than uniform distillation |
| 14 | Label-2 evaluation | the student does not flag the defective tool |

## Baseline results (PR-AUC, random scorer in brackets)
| Model | fold_1 (0.568) | fold_2 (0.053) |
|---|---|---|
| Student, load only | 0.606 | 0.183 |
| Student, load + speed (ablation) | 0.539 | 0.252 |
| Teacher, load + sound | 0.968 | 0.893 |
| Standard distillation | 0.596 | 0.183 |
| Confidence-weighted distillation | 0.599 | 0.183 |

| LUPI generalized distillation | 0.596 | 0.183 |
| LUPI hallucination | 0.630 | 0.048 |
| Selective transfer (selective_both) | 0.606 | 0.183 |

Main finding: the teacher is far better than the student, and no transfer method (standard, confidence-weighted, LUPI, selective) closes the gap. The selective method is not better than uniform distillation (fold_1 difference +0.008, interval -0.009 to +0.025).

## Supervisor requirements already covered
- Audit of every run, explicit predictor whitelist, causal windows
- Run-condition-label inventory, frozen split manifest
- Audio-controller alignment example (plots for dataset6, 9, 24, 28)
- Metrics implemented: PR-AUC, recall at a validation-fixed FPR (5% and 10%), Brier, ECE, per-run and per-condition results, bootstrap over runs
- Baselines: controller-only student, controller-plus-sound teacher, standard distillation, confidence-weighted distillation, an established privileged-information method (LUPI), computational cost, conditions where transfer worsens performance, label-2 behaviour

## Caveats to state when presenting
- fold_1 teacher results use an assumed controller offset (no verified windows in its test set); fold_2 is the strict result.
- fold_2 has only 33 abnormal test windows from 3 runs, so its intervals are wide.
- The validation threshold does not transfer to new conditions (teacher real FPR 0.63 at the 5% point on fold_1).
