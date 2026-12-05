# Deployment-Compatible Knowledge Transfer for Industrial Machine Monitoring

Individual Machine Learning Project (CET351)
Student: Omar Ahmed Ramadan Ramadan, ID 240102684
Supervisor: Eng. Ashraf A. Mohamed - SUTech (El Sewedy University of Technology)
Report date: 5 December 2026

---

## 1. Summary

**Task.** Detect abnormal cutting in metal milling (label 1 against label 0) using only the numbers that the machine controller already reports. A second model, the **teacher**, also hears the machine through two microphones (s0 and s2), but only during training. The deployed model, the **student**, must work from controller signals alone, because many factories cannot install extra sensors.

**Question.** Can a teacher that hears the sound pass useful knowledge to a controller-only student when the machining condition changes? A stronger teacher does not automatically give useful knowledge to the student.

**Proposed contribution.** A selective transfer objective that transfers only the teacher information that is (a) not recoverable from the controller and (b) diagnostically useful. It is implemented (notebook 13) and tested with controls and ablations.

**Main result (machine imi_vm20i, two held-out-condition folds).**

- The teacher (controller + sound) is far better than the student: PR-AUC 0.968 / 0.893 against 0.606 / 0.183 (fold_1 / fold_2; random scorer 0.568 / 0.053).
- The student is close to chance on unseen conditions (ROC-AUC 0.54 and 0.51).
- None of the transfer methods tried (standard distillation, confidence-weighted distillation, LUPI generalized distillation, LUPI hallucination, selective transfer) closes the gap. The selective method is **not** better than uniform distillation (fold_1 difference +0.008, 95% interval -0.009 to +0.025; fold_2 difference 0.000).
- The sound carries information that the controller load does not carry for a new machining condition, but with a six-feature load-only student, this information was not transferable on this data. The result is reported as it is.

---

## 2. Dataset

Multi-Sensor and MTConnect (MSM) metal-milling anomaly dataset.

- Paper: Kim et al., *Multi-sensor and MTConnect dataset of metal cutting anomaly in milling from laboratory and industry settings*, Scientific Data 13, 945 (2026). https://doi.org/10.1038/s41597-026-07255-7
- Data: https://doi.org/10.34740/KAGGLE/DS/8392825 (about 14 GB download, about 36 GB after extraction). The data is **not** in this repository.

| Machine | Setting | Runs | Runs with label 1 (episodes) |
|---|---|---|---|
| `imi_vm20i` | Laboratory, 3-axis Hurco VM20i | 37 | 19 (163 episodes, 325 segments) |
| `imi_vmx30ui` | Laboratory, 5-axis Hurco VMX30Ui | 19 | 6 (32 episodes, 133 segments) |
| `tmf_vf10` | Real factory, Haas VF-10 (dry cutting) | 13 | 5 (6 episodes, 7 segments) |

Total: 69 runs, 2,575 label segments, 17,078 s (4 h 44 m 38 s) of labelled cutting. These totals match the data paper.

**Labels.** 0 = normal cutting. 1 = abnormal cutting that needs intervention (the primary target). 2 = deliberately defective tool that still cuts normally (kept outside the primary binary task and evaluated separately).

**Signals per run.** Controller (MTConnect) table, two microphones (s0, s2), vibration, and a label file with start/end of each segment.

**Condition.** A condition is defined as machine + tool letter + workpiece material. Tool letters are not physical tool identities (the same letter may be one tool or several), so this is a documented limitation.

Note on tmf_vf10: its 7 abnormal segments are **not** 7 independent events. They are in 5 runs (dataset1, 6, 8, 10, 11) and form 6 episodes (dataset10 has 2 adjacent segments in one episode; dataset11 has 2 separate episodes). Most episodes last 2 to 11 s, three last 50 to 112 s.

---

## 3. Scope of this report

- **Primary machine:** `imi_vm20i`. All 14 notebooks are executed on it and each has a written Findings cell.
- **Not done (needs the raw data and a verified common feature mapping):** the same pipeline for `imi_vmx30ui`, and `tmf_vf10` as a supplementary laboratory-to-industry test. Notebooks 03 to 14 are written for `imi_vm20i`.
- The targets are **anomaly labels** from the dataset. Nothing here claims advance failure prediction.

---

## 4. What was done, step by step

### Phase A - Data understanding (folder `01_data_understanding`)

| # | Notebook | What it does | Result |
|---|---|---|---|
| 01 | Data loading and sensor availability | Loads the three machines, builds the availability tables | 3 machines, 69 runs, 17,078 s labelled. Only `time` and `avail` share a name across controllers, so variables were matched by meaning. Sound (s0, s2) is the only raw extra sensor on all three machines |
| 02 | Run audit (all 69 runs) | Schema, missingness, timestamp order, update intervals, audio-controller length | One schema per machine, no non-monotonic timestamps, speed and load present in every run with 0% missing. Median update interval 0.14 to 0.15 s (imi_vm20i). Longest gap 3.2 s (imi_vm20i), 4.1 s (imi_vmx30ui), 48.6 s (tmf_vf10). Audio length differs by more than 2 s in dataset24 (sound shorter by 3.26 s) and tmf_vf10 dataset7 (sound longer by 9.0 s) |
| 03 | Run inventory | Run - condition - label inventory | 2,575 segments, totals match the paper. Runs with one label type only (imi_vm20i): only normal 15, only abnormal 7, only defective tool 3, mixed 0+1 11, other mix 1 |
| 04 | XML mapping | Checks controller variables against the MTConnect device models | 76 of 81 columns confirmed (not found: `time` and two tmf_vf10 asset columns). Speed is REVOLUTION/MINUTE and load is PERCENT on all machines. Mode, positions and timers stay excluded. imi_vm20i types the load as ROTARY_VELOCITY in the XML (the others use LOAD); the unit and the data support that it is a load, so it is kept and the inconsistency is stated |

### Phase B - Split, whitelist and windows (folder `02_split_and_windows`)

| # | Notebook | What it does | Result |
|---|---|---|---|
| 05 | Split manifest | Builds two folds by held-out machining condition, complete runs in one partition | See section 6. Manifest hash frozen with SHA-256 (`043db3ab...571fd3b0`) |
| 06 | Whitelist and windows | Explicit predictor whitelist, causal trailing windows | Only spindle speed and spindle load allowed. 7,818 windows (5,544 normal, 2,274 abnormal) from 33 runs |
| 07 | Speed leakage check | Tests whether speed identifies the experiment | Speed is a setpoint and identifies the setup (see section 5). The main student uses load only |

### Phase C - Sound (folder `03_audio`)

| # | Notebook | What it does | Result |
|---|---|---|---|
| 08 | Audio-controller alignment (first attempts) | Lag between sound and load by cross-correlation | Clear cluster in 19 runs with lag between -0.3 and -0.8 s (sound earlier). In 16 runs the load is too flat to measure |
| 09 | Audio alignment with labels (final) | Second, independent method: sound against label timing | Offset -0.45 s by both methods (difference 0.00 s). Sound matches labels within 0.1 s in every run. Excluded: dataset5, dataset22 (methods disagree), dataset33 (microphones disagree) |
| 10 | Audio features | 12 features per microphone | 24 sound features on 7,714 windows from 30 runs (34 of 37 runs aligned; 3,123 windows controller-verified) |

### Phase D - Baselines (folder `04_baselines`)

| # | Notebook | What it does |
|---|---|---|
| 11 | Baselines | Student (load only), student ablation (load + speed), teacher (load + sound), standard distillation, confidence-weighted distillation, both folds |
| 12 | LUPI, cost, harmful transfer | LUPI generalized distillation and hallucination, computational cost, per-run comparison with a paired bootstrap over runs |

### Phase E - Proposed method (folder `05_selective_transfer`)

| # | Notebook | What it does |
|---|---|---|
| 13 | Selective transfer | Recoverability r, diagnostic benefit d, selective weights, controls and ablations, paired bootstrap against uniform distillation |

### Phase F - Label 2 (folder `06_label2_evaluation`)

| # | Notebook | What it does |
|---|---|---|
| 14 | Label-2 evaluation | Tests whether the controller-only student flags the defective tool, reported separately from the primary task |

---

## 5. Design decisions and why

**Causal windows.** Windows are 1 s long with a stride of 0.5 s, on a 0.1 s grid. Only data available by the end of the window is used. The last known controller value is carried forward (at most 5 s old). A window is kept only if it lies completely inside one label-0 or label-1 segment, so boundary-crossing windows and unlabelled intervals are dropped. Windows cover 91.6% of the label-0 seconds and 93.0% of the label-1 seconds. No window was dropped for stale controller data. The student and the teacher use the same windows.

**Window features.** For each allowed channel: mean, std, min, max, last, delta (6 features per channel).

**Predictor whitelist.** Only spindle speed and spindle load (`Spindle_Speed` and `S_Axis_Load` on the lab machines, `s_speed` and `s_load` on tmf_vf10). Excluded: externally measured power, vibration, displacement, temperature (even when sent through MTConnect), program names, block numbers, tool identifiers, remarks, stop/intervention indicators, controller mode, X/Y/Z positions and timers. `Rapid_Speed` matched no rule and stays out. `n_updates` and `age_at_end` are quality checks, never inputs.

**Speed is removed from the main student.** Speed is a setpoint: it does not change inside 99.9% of the windows, only 4 of 33 runs keep one speed for the whole run, and each run uses its own setpoints. It identifies the condition. A speed-only model reaches ROC-AUC 0.88 on the fold_2 test (PR-AUC 0.525 against a random 0.053), which is the leakage the supervisor warned about. The load is the informative channel but generalises weakly: load-only ROC-AUC 0.52 on the fold_1 test and 0.60 on the fold_2 test. Speed is kept only in a separate ablation. The controller speed matches the programmed N within 10% in 99.9% of 1,583 checked segments (outlier dataset18).

**Preprocessing without leakage.** Median imputation and standardisation are fitted on training runs only, per fold. No run and no condition is in two partitions (checked by code). Hyper-parameters are chosen on the validation partition of each fold and never carried across folds.

**Alignment.** The sound agrees with the label timing within 0.1 s in every run. The controller reports about 0.45 s after the sound; this was measured by two independent methods that agree to 0.00 s. It was measured in 19 runs. In the other runs (mostly heavy cutting where the load is almost flat) it is **assumed**, and the independent check does not confirm the assumption (burst-to-label gap median 0.98 s against 1.79 s). Therefore all fold_1 teacher results are labelled "assumed offset", and fold_2 is the strict result. No audio is shifted; the offset is handled in the pairing.

Frozen alignment thresholds: `MIN_CORR_REF` 0.25, `LAG_TOL_SEC` 0.3, `RESID_TOL_SEC` 0.4, `MIN_CONTRAST` 0.2, `GAP_RANGE` (-1, 3) for unverified runs only, `OFFSET_SEC` -0.45.

**Label 2.** Excluded from the primary task. dataset2, 3, 4 contain only label 2 (147.8 s) and are excluded from training and evaluation of the primary task. dataset26 contains labels 1 and 2 but no label 0, so it can only be in train.

---

## 6. Folds (imi_vm20i)

Complete runs are assigned before window extraction. Only two condition groups have enough normal and abnormal cutting to be a test group: `A | AA 6061` (7 runs, 874.1 s normal, 1,171.2 s abnormal, abnormal in all 7 runs) and `E | AISI 1018` (7 runs, 450.1 s normal, 34.6 s abnormal, abnormal in 4 runs).

| Fold | Test | Validation | Train runs (with label 1) | Abnormal seconds in train |
|---|---|---|---|---|
| fold_1 | A / AA 6061 (7 runs) | E / AISI 1018 (7 runs) | 20 (8) | 188.2 s |
| fold_2 | E / AISI 1018 (7 runs) | E / AISI 4140 (4 runs) | 23 (14) | 1,309.1 s |

Windows (normal / abnormal):

| | Train | Validation | Test |
|---|---|---|---|
| fold_1 | 3,467 / 284 | 587 / 33 | 1,490 / 1,957 |
| fold_2 | 3,700 / 2,176 | 1,257 / 65 | 587 / 33 |

With sound features (the windows the teacher can use): fold_1 train 3,467 / 269, validation 587 / 33, test 1,452 / 1,906; fold_2 train 3,662 / 2,110, validation 1,257 / 65, test 587 / 33.

Limitations of the folds: the fold_1 validation set is the same set of runs as the fold_2 test set. The fold_1 test is dominated by three runs (dataset24: 453, dataset29: 440, dataset25: 397 abnormal windows, 66% of 1,957). The fold_2 test has 33 abnormal windows from only 3 runs (dataset16: 24, dataset17: 6, dataset18: 3).

---

## 7. Models

All models are logistic regressions with the same causal windows, the same preprocessing and the same seed (20240). Class balancing is "balanced", C = 1, max 2000 iterations.

| Model | Inputs at inference | Description |
|---|---|---|
| Student, load only (main) | 6 load features | Controller-only supervised model. This is the deployed model |
| Student, load + speed (ablation) | 12 features | Shows the effect of speed |
| Teacher | 30 inputs: 6 load + 24 sound | Full reference model. Not deployable |
| Standard distillation | 6 load features | Soft target `q = (1 - lam) * y + lam * p_teacher`. `lam = 0` gives exactly the plain student (verified by an assertion). Teacher probabilities for training windows come from teachers that did not see that run (cross-fitted with GroupKFold) |
| Confidence-weighted distillation | 6 load features | Same, but the teacher counts more where it is confident, confidence = `|2p - 1|` |
| LUPI generalized distillation | 6 load features | Temperature T in (1, 2, 5, 10) and lam chosen on validation |
| LUPI hallucination | 6 load features (+ predicted sound) | A random forest (60 trees, depth 6) predicts the sound features from the load; the classifier uses the load plus the predicted sound |
| Selective transfer (proposed) | 6 load features | See below |

**Selective transfer.**

- Recoverability `r_i`: `1 - error / variance` of a random forest that rebuilds the 24 sound features from the load. `r` near 1 means the controller already contains that sound information.
- Diagnostic benefit `d_i`: log-loss of the controller-only classifier minus log-loss of the controller+sound classifier. Positive means the sound helps.
- Weight: `w = max(d, 0) * (1 - clip(r, 0, 1))`, normalised to mean 1, so total transfer equals uniform distillation.
- Student target: `q_i = (1 - a_i) * y_i + a_i * p_teacher_i`, with `a_i = clip(lam * w_i, 0, 1)`.
- `r` and `d` are estimated on **separate held-out training groups**: the training runs are split into two groups of whole runs (A and B); the quantities of one group come from models fitted on the other. Validation and test runs never enter the weights. At inference only the controller is needed.
- Controls with the same budget: uniform weights, only `r`, only `d`, random weights (5 seeds), weights from shuffled labels. The method counts as better only if the paired bootstrap interval over runs of (selective - uniform) is above zero.

`lam` grid for all methods: 0, 0.25, 0.5, 0.75, 1.0, chosen by validation PR-AUC.

---

## 8. Evaluation protocol (fixed before any model)

- PR-AUC, always next to the random-scorer value (which equals the share of label 1), and ROC-AUC.
- Recall at a false-positive rate fixed on the validation normal windows (5% and 10%), together with the false-positive rate that actually occurs on the test set.
- Calibration: Brier score and ECE.
- Results per run and per condition.
- 95% bootstrap intervals that resample **whole runs** (windows of one run overlap).
- Computational cost: training time, inference time per window, parameters, number of inputs, whether sound is needed.
- Conditions where transfer worsens performance (per run, against the plain student).
- Implemented in `shared/msm_eval.py`; fixed seed in `shared/msm_common.py`.

---

## 9. Results

### 9.1 Baselines

PR-AUC on the test partition (random scorer in brackets), with recall at the validation-fixed false-positive point and the false-positive rate that actually occurred.

**fold_1 (random 0.568, 3,358 test windows, 6 runs)**

| Model | PR-AUC | ROC-AUC | Recall @ 5% | Real FPR @ 5% | Recall @ 10% | Real FPR @ 10% | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| Student, load only | 0.606 | 0.539 | 0.000 | 0.000 | 0.000 | 0.000 | 0.260 | 0.124 |
| Student, load + speed | 0.539 | 0.460 | 0.730 | 0.777 | 1.000 | 1.000 | 0.346 | 0.295 |
| Teacher | 0.968 | 0.960 | 0.999 | 0.632 | 0.999 | 0.809 | 0.177 | 0.196 |
| Standard distillation (lam 1) | 0.596 | 0.522 | 0.000 | 0.001 | 0.001 | 0.001 | 0.266 | 0.142 |
| Confidence-weighted (lam 1) | 0.599 | 0.528 | 0.000 | 0.000 | 0.000 | 0.001 | 0.264 | 0.134 |

**fold_2 (random 0.053, 620 test windows, 6 runs)**

| Model | PR-AUC | ROC-AUC | Recall @ 5% | Real FPR @ 5% | Recall @ 10% | Real FPR @ 10% | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| Student, load only | 0.183 | 0.514 | 0.273 | 0.095 | 0.303 | 0.199 | 0.230 | 0.386 |
| Student, load + speed | 0.252 | 0.707 | 0.455 | 0.072 | 0.697 | 0.099 | 0.055 | 0.099 |
| Teacher | 0.893 | 0.957 | 0.879 | 0.032 | 0.909 | 0.092 | 0.014 | 0.017 |
| Standard distillation (lam 0) | 0.183 | 0.514 | 0.273 | 0.095 | 0.303 | 0.199 | 0.230 | 0.386 |
| Confidence-weighted (lam 0) | 0.183 | 0.514 | 0.273 | 0.095 | 0.303 | 0.199 | 0.230 | 0.386 |

Bootstrap intervals for PR-AUC: fold_1 student 0.37 to 0.89, teacher 0.92 to 0.99. fold_2 student 0.10 to 0.37, teacher 0.32 to 1.00 (wide, because only 33 abnormal test windows).

Observations:

- Adding speed changes the result in an unstable way (worse on fold_1, better on fold_2), consistent with speed identifying the setup. It stays in the ablation only.
- The validation threshold does not carry over to new conditions. For the teacher on fold_1 the real false-positive rate at the 5% point is 0.63. For the load-only student it is 0.00 with recall 0.00. Calibration is poor on fold_1 for every model (ECE 0.12 to 0.30).
- On fold_2 validation chose lam = 0, so distillation is identical to the student.

### 9.2 LUPI baseline

| Fold | Model | PR-AUC | 95% interval | Note |
|---|---|---|---|---|
| 1 | LUPI generalized distillation | 0.596 | 0.358 to 0.884 | Same as standard distillation (T = 1, lam = 1) |
| 1 | LUPI hallucination | 0.630 | 0.459 to 0.846 | Difference to student +0.025, interval -0.057 to +0.105: no evidence of a gain |
| 2 | LUPI generalized distillation | 0.183 | 0.099 to 0.373 | Same as the student (lam = 0) |
| 2 | LUPI hallucination | 0.051 | 0.003 to 0.265 | Worse than the student: difference -0.139, interval -0.336 to -0.024 |

The sound features cannot be rebuilt from the load in a new condition. This is exactly the recoverability problem that motivates the selective transfer.

### 9.3 Conditions where transfer worsens performance

| Fold | Model | Runs evaluable | Runs worse than student | Pooled difference to student | 95% interval |
|---|---|---|---|---|---|
| 1 | Standard distillation | 5 | 2 (dataset28, dataset6, down to -0.035) | -0.008 | -0.025 to +0.009 |
| 1 | Confidence-weighted | 5 | 2 | -0.005 | -0.018 to +0.007 |
| 1 | LUPI hallucination | 5 | 2 (worst -0.097) | +0.025 | -0.057 to +0.105 |
| 2 | Standard / confidence / LUPI-gen | 3 | 0 | 0.000 | 0 to 0 |
| 2 | LUPI hallucination | 3 | 2 (worst -0.350) | -0.139 | -0.336 to -0.024 |

For standard and confidence-weighted distillation the harm on fold_1 is small and not distinguishable from zero. Each fold has one test condition, so the per-condition table repeats the pooled result.

### 9.4 Computational cost (laptop timings of one run, order of magnitude only)

| Model | Parameters / nodes | Inputs at inference | Needs sound | Training time | Inference per window |
|---|---|---|---|---|---|
| Student | 7 | 6 | No | 0.01 s | 0.11 to 0.42 microseconds |
| Teacher | 31 | 30 | Yes | 0.02 to 0.03 s | 0.13 to 0.44 microseconds |
| Distillation (all three variants) | 7 | 6 | No | 0.02 s + 0.09 s cross-fitted teacher | 0.06 to 0.28 microseconds |
| LUPI hallucination | 4,663 to 5,139 nodes | 6 | No | 0.8 to 1.0 s | 12 to 46 microseconds |

The cost of computing the sound features from raw audio is not measured here.

### 9.5 Selective transfer and ablations

| Fold | Comparison | PR-AUC difference | 95% interval | Better? |
|---|---|---|---|---|
| 1 | Selective minus uniform distillation | +0.008 | -0.009 to +0.025 | No |
| 1 | Selective minus only recoverability | +0.008 | -0.009 to +0.025 | No |
| 1 | Selective minus random weights | +0.003 | -0.005 to +0.011 | No |
| 1 | Selective minus shuffled-label weights | +0.003 | -0.005 to +0.010 | No |
| 2 | All comparisons | 0.000 | 0 to 0 | No |

Points to understand:

- Validation chose `lam = 0` for the selective method on both folds (validation PR-AUC 0.575 on fold_1 against 0.627 for uniform distillation; 0.416 on fold_2), so the selective student equals the plain student: PR-AUC 0.606 and 0.183. A test-only lambda sweep (not used for selection) shows the same: 0.606 for every lambda on fold_1, and 0.160 to 0.162 for lambda above 0 on fold_2 (below the student's 0.183).
- On fold_1 the abnormal training windows have very low recoverability (mean r = -3.3, against 0.14 for normal windows) and high benefit (mean d 2.1 against 0.4). The weights therefore concentrate on the abnormal class (mean weight 5.2 against 0.7), so they act mostly as a class re-weighting, not as a window-level selection. On fold_2 the weights are close to uniform (0.9 normal, 1.1 abnormal).
- Ablations: only recoverability gives the same result as uniform distillation (0.596 on fold_1); only benefit gives the student (lam = 0); random weights give 0.602 +- 0.002 over 5 seeds on fold_1 and 0.183 on fold_2; shuffled-label weights give 0.603 and 0.183. All differences are inside the intervals, so on this data the ablations cannot separate recoverability estimation from transfer selection.
- Likely reason for no gain (interpretation, not tested): `d` is computed against the true labels, so it is positive where the sound model is right. The teacher's soft label differs from the true label mainly where the teacher is wrong, and there `d` is not positive, so the weight is zero. The selected transfer therefore carries almost the same information as the labels themselves.

### 9.6 Label 2 (defective tool)

On the unseen label-2 runs (dataset2, 3, 4; 232 windows) the load-only student flags 0.0% (fold_1) and 4.3% (fold_2) of windows at the 5% point, and 2.2% and 17.2% at the 10% point. It flags 9.7% and 19.9% of the normal fold_2 test windows at the same points, so label-2 windows are not flagged more often than normal cutting. ROC-AUC of label 2 against label 0: 0.51 (fold_1) and 0.61 (fold_2). dataset26 is not evidence (it is a training run in both folds). No teacher result exists for label 2 because these runs have no usable sound windows. The three label-2 runs belong to another tool and condition than the label-0 and label-1 test windows, so a score difference would mix tool defect and condition.

---

## 10. Interpretation

1. **Sound helps; the controller load alone does not.** The teacher separates the classes well (PR-AUC 0.97 and 0.89), while the load-only student is near chance on a new condition.
2. **Transfer did not close the gap.** Every distillation or LUPI variant stayed at the student's level or below. The student has only 7 parameters and 6 inputs, so there may be little capacity or signal to absorb the teacher's knowledge.
3. **The proposed selective weighting did not beat uniform distillation.** It is not claimed to work on this data.
4. **Recoverability is low exactly where it matters.** The abnormal windows are the least recoverable from the load (mean r = -3.3), which supports the premise of the method, but this did not translate into better detection.
5. **Speed is a shortcut.** It identifies the experimental setup and can look useful on one fold and harmful on another.

---

## 11. Limitations (stated openly)

- fold_2 has 33 abnormal test windows from 3 runs, so intervals are wide and results must be read per run.
- The validation partitions have only 33 and 65 abnormal windows, so lambda is chosen on very little data.
- The controller offset was measured in 19 of 37 runs only. fold_1 teacher results use an assumed offset (no verified windows in the fold_1 test). In fold_2, only 50 of 2,110 abnormal training windows with sound are verified, so the verified-only teacher is used for evaluation, not training.
- The validation threshold does not transfer to new conditions.
- In fold_1, 5 of the 6 abnormal training runs contain only abnormal windows, which limits the cross-fitting groups of the selective transfer.
- Each fold has one test condition; there are few independent abnormal runs. Tool letters are not physical tool identities.
- Only one machine (imi_vm20i) was run end to end.
- Timings are from one laptop run.

---

## 12. Open items

- Repeat the pipeline for `imi_vmx30ui` and add `tmf_vf10` as a supplementary laboratory-to-industry evaluation (needs the raw data and a verified common feature mapping; this evaluation changes tools, materials, acquisition and environment, so it cannot isolate a machine effect).
- Replace the single validation split with grouped cross-validation over runs to choose lambda.
- Test more controller features after their meaning and units are verified (position coordinates, timers and operating modes stay excluded until then).
- Phase I documents: EDA interpretation and preprocessing description.

---

## 13. Repository layout

```
README.md                    this file
PROGRESS_REPORT.md           Phase I progress report
.gitignore
docs/
    DATA_README.md           plain-language data guide
    MSM_Project_Done.md      what is finished
    MSM_Project_Remaining.md what is remaining
Data/                        the dataset (not in the repository)
MSM_Project/
    run_all.py               runs the notebooks in order
    shared/                  helper code
        msm_common.py        feature lists, window and fold loading, train-only preprocessing, overlap check
        msm_audio.py         sound envelope, controller on a time grid, label indicator, lag search
        msm_eval.py          seed, PR-AUC, threshold at fixed FPR, recall at FPR, Brier, ECE, bootstrap over runs
        msm_paths.py         finds Data/ and routes each output file to its task folder
        msm_transfer.py      soft-label student, cross-fitted teacher, recoverability, diagnostic benefit, weights, paired bootstrap
    01_data_understanding/   notebooks 01-04, outputs/
    02_split_and_windows/    notebooks 05-07, outputs/
    03_audio/                notebooks 08-10, outputs/   (final alignment: alignment_imi_vm20i_final.csv)
    04_baselines/            notebooks 11-12, outputs/
    05_selective_transfer/   notebook 13, outputs/
    06_label2_evaluation/    notebook 14, outputs/
```

Each task folder holds its notebooks, its own `outputs/` folder and a short `README.md`. The notebooks write `OUT_DIR / "file.csv"`; `shared/msm_paths.py` sends each file to `<task folder>/outputs/`, and reads work the same way, so a notebook finds the files of earlier tasks.

---

## 14. How to run

Requirements: Python 3, numpy, pandas, scipy, scikit-learn, matplotlib, nbformat/Jupyter.

```
cd MSM_Project
python run_all.py              # all notebooks 01 to 14 (needs the raw Data/ folder)
python run_all.py --no-raw     # only 11 to 14 (no raw data needed)
python run_all.py --from 12    # start at notebook 12 and run to the end
python run_all.py --only 13    # run one notebook
```

- Run order is the notebook number, 01 to 14. Each notebook runs from its own folder and stops at the first error.
- Raw data (`Data/`) is needed only for notebooks 01 to 03 and 08 to 10. Notebooks 11 to 14 run from the saved window, split-manifest and audio-feature files that are included in the project folder.
- `Data/` can sit inside `MSM_Project/` or in the folder above it, or set the environment variable `MSM_DATA_DIR`. Set `MSM_PROJECT_DIR` to move the project root.
- To get the data: download it from the Kaggle link in section 2 and place the extracted `Data/` folder next to `MSM_Project/`.

**Reproducibility.** Fixed seed 20240 for every model. Frozen split manifest with SHA-256 hash. Preprocessing fitted on training runs only. Complete runs and conditions kept in one partition. Frozen alignment thresholds (section 5).
