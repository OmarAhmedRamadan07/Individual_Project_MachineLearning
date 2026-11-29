# Literature Comparison and Selective-Transfer Specification (draft)

Individual Project, CET351 - Omar Ahmed Ramadan Ramadan, ID 240102684

Status: draft for the supervisor. Nothing here is implemented. The reference list was checked by search for existence and title only; every statement about a paper marked (read first) must be verified against the paper before it goes into the report.

## 1. Focused literature comparison

| Work | What is transferred | What the teacher sees | Transfer is | What it does not address for this task |
|---|---|---|---|---|
| Hinton, Vinyals, Dean 2015, "Distilling the knowledge in a neural network" (arXiv 1503.02531) | Soft output probabilities (temperature) | Same inputs as the student, bigger model | Uniform over all samples | The teacher has no extra information, so it cannot show a benefit of sound |
| Vapnik and Vashist 2009, "A new learning paradigm: learning using privileged information", Neural Networks 22 | Extra information available only in training (SVM+) | Privileged features | Uniform | No test of whether the student could recover the privileged information from its own inputs |
| Lopez-Paz, Bottou, Scholkopf, Vapnik 2016, "Unifying distillation and privileged information", ICLR (arXiv 1511.03643) | Soft labels of a teacher trained on privileged features, mixed with true labels by an imitation weight | Privileged features | Uniform weight for all samples | Same: one global imitation weight, no per-window decision |
| Gupta, Hoffman, Malik 2016, "Cross modal distillation for supervision transfer", CVPR (arXiv 1507.00448) | Learned representations from a labelled modality to an unlabelled one, using paired data | Another modality (depth, RGB) | Uniform over paired samples | Assumes the pairing is correct; no handling of misaligned or setup-confounded signals |
| Dataset paper, "A multimodal dataset for process monitoring and anomaly detection in industrial CNC milling" (PMC12621317) | None (benchmark: controller signals and sound with labels) | n/a | n/a | Defines the data; the transfer question is not studied (read first, confirm what baselines it reports) |
| Recent work found by search, titles only so far: "CPFD: Confidence-aware Privileged Feature Distillation" (arXiv 2410.03038); "Rethinking Knowledge Transfer in Learning Using Privileged Information" (arXiv 2408.14319); "Information-Theoretic Criteria for Knowledge Distillation in Multimodal Learning" (arXiv 2510.13182) | (read first) | (read first) | Possibly sample-dependent | These are the closest to a selective transfer; they must be read and compared before the contribution is claimed |

How this project differs, as a claim to test and not yet to assert: the cited methods transfer the teacher's knowledge for all samples with one global weight (or a teacher-confidence weight). In a deployment where the student only has controller signals, a transfer is wasted when the student could recover the same information from its own inputs, and is useful only when the sound adds diagnostic information that the controller cannot supply. The project asks whether weighting the transfer by those two quantities beats uniform distillation under held-out machining conditions.

## 2. Baselines that must exist first (already defined by the supervisor)

1. Controller-only student: load features only (main) and load plus speed (ablation, speed identifies the setup).
2. Teacher: controller plus sound (s0, s2) on the same windows.
3. Standard distillation: student trained with the teacher's soft labels (single global weight chosen on validation).

Same causal trailing windows for all, preprocessing fitted on training runs only, complete runs in one partition, held-out machining conditions (two frozen folds). Metrics: PR-AUC, recall at the false-positive rate fixed on the validation normal windows, Brier score and ECE, results per run and per condition, bootstrap over runs. Fixed seed in `msm_common.SEED`. fold_2 is the strict result (all offsets measured); fold_1 teacher results are labelled "assumed offset".

## 3. Specification of the two quantities (to implement only after the baselines and this comparison are approved)

Notation: window i has controller features c_i, sound features s_i, label y_i. Only training runs are used. The training runs of a fold are split by whole run into two groups, A and B (cross-fitting; swap the roles and average).

Recoverability r_i (can the controller supply what the sound says?). Fit a model g on group A that predicts the teacher's sound representation (or the teacher logit) from c_i. On group B:
r_i = 1 - err_i / V, where err_i is the squared error of g(c_i) for window i and V is the variance of the target in group B. r_i near 1 means the sound content is recoverable from the controller; near 0 or below means it is not.

Diagnostic benefit d_i (does the sound help the decision?). Fit a controller-only classifier h_c and a controller-plus-sound classifier h_cs on group A. On group B:
d_i = loss(h_c(c_i), y_i) - loss(h_cs(c_i, s_i), y_i). Positive d_i means the sound improves the decision for that window.

Transfer weight (hypothesis): w_i = normalised( max(d_i, 0) * (1 - clip(r_i, 0, 1)) ), mean-normalised to 1 so that the total transfer is comparable with uniform distillation. The student objective is cross-entropy on the labels plus lambda times the weighted distillation term, lambda chosen on validation.

Controls that decide whether the idea works (all with the same total transfer budget): uniform weights (standard distillation), random weights, only r, only d, and weights computed on shuffled labels. The contribution is claimed only if the selective version beats uniform distillation on the held-out folds by more than the run-level bootstrap interval.

Guards against leakage: group A and B are whole runs of the training partition; validation and test runs never enter w; speed features are not used by any of g, h_c, h_cs; windows are matched by `run, seg_idx, t0, t1`; weights are computed once per fold and saved with the fold manifest hash.

Known risks to state in the report: few abnormal runs per fold (fold_2 test has 33 abnormal windows from 3 runs), overlapping windows (not independent), tool letters are not physical tool identities, and the controller offset is assumed in runs where it could not be measured.
