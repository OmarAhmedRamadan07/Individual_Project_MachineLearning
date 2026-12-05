# MSM Project: What Is Remaining

Updated on 5 December 2026, after notebooks 12, 13 and 14.

## A. Needs the raw data (36 GB, not available in the cloud session)
| # | Task | Notes |
|---|---|---|
| 1 | Repeat the whole pipeline for imi_vmx30ui | notebooks 03 to 14 are written for imi_vm20i; the helper code takes a `machine` argument in places, but the notebooks were not made generic because they cannot be tested without the data |
| 2 | tmf_vf10 supplementary laboratory-to-industry test | needs a verified common feature mapping first; its 7 abnormal segments are 6 episodes in 5 runs |
| 3 | Re-run notebooks 01 to 10 locally | only if you change the alignment rules; notebooks 11 to 14 run from the saved window and audio-feature files |

## B. Not finished because the result or the data does not allow it
| # | Item | Notes |
|---|---|---|
| 4 | A working selective transfer | implemented as specified and tested with controls, but it is not better than uniform distillation. Possible next ideas: grouped cross-validation over runs to choose lambda, other recoverability models, more controller features after their meaning is verified |
| 5 | Teacher result for label 2 | the label-2-only runs (dataset2, 3, 4) have no usable sound windows |

## C. Documents (not code)
- EDA interpretation and preprocessing description for the Phase I ZIP
- Single clean README, delete the duplicate data READMEs, Microsoft Form with the GitHub link

## D. Known weak points (reported, not fixable with the current data)
- Validation partitions with only 33 and 65 abnormal windows
- Threshold does not transfer to new conditions
- Controller offset measured in 19 of 37 runs only
- fold_2 test has 33 abnormal windows from 3 runs
