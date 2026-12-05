# Progress Report (Phase I)

Project: Deployment-Compatible Knowledge Transfer for Industrial Machine Monitoring
Student: Omar Ahmed Ramadan Ramadan, ID 240102684. Supervisor: Eng. Ashraf A. Mohamed. Report date: 5 December 2026. Machine: imi_vm20i.

## 1. Completed tasks
| Area | Work | Result |
|---|---|---|
| Data understanding | Data loading, audit of all 69 runs, run-condition-label inventory, XML mapping | One schema per machine, monotonic timestamps, speed and load in every run; 2,575 label segments; 76 of 81 controller columns confirmed |
| Split and windows | Frozen split manifest (SHA-256), explicit predictor whitelist, causal windows, speed leakage check | Two folds with complete runs and conditions in one partition; 7,818 windows; speed identifies the setup, so the main student uses load only |
| Sound | Alignment with the controller and with the labels, 24 sound features | Controller reports about 0.45 s after the sound; 7,714 windows from 30 runs have sound features |
| Baselines | Student, speed ablation, teacher, standard and confidence-weighted distillation | Teacher PR-AUC 0.968 / 0.893 against student 0.606 / 0.183 (fold_1 / fold_2) |
| LUPI, cost, harm | Generalized distillation, hallucination, training and inference cost, per-run comparison | No LUPI variant beats the student with confidence; every student has 7 parameters and 6 inputs |
| Selective transfer | Recoverability, diagnostic benefit, weighted distillation, ablations, paired bootstrap | Not better than uniform distillation on either fold |
| Label 2 | The student on defective-tool windows | Not flagged more often than normal cutting |

## 2. Main finding
The sound carries information that the controller load does not carry for a new machining condition, but none of the transfer methods tried (standard, confidence-weighted, LUPI, selective) moves that information into the controller-only student. The student stays close to chance on held-out conditions (ROC-AUC 0.54 and 0.51).

## 3. Challenges
- fold_2 has only 33 abnormal test windows from 3 runs, so its intervals are wide.
- The validation partitions have 33 and 65 abnormal windows, so lambda is selected on very little data.
- The controller offset was measured in 19 runs only and is assumed in the others, so fold_1 teacher results are labelled "assumed offset".
- Speed is a setpoint that identifies the experiment, so it cannot be used by the main student.
- In fold_1 five of the six abnormal training runs contain only abnormal windows, which limits the cross-fitting groups of the selective transfer.

## 4. Next steps
1. Repeat the pipeline for imi_vmx30ui (needs the raw data).
2. tmf_vf10 as a supplementary laboratory-to-industry evaluation after a verified common feature mapping (needs the raw data).
3. Replace the single validation split by grouped cross-validation over runs for the choice of lambda.
4. Test other controller features after their meaning is verified, since the load alone gives a student near chance.
5. Complete the Phase I documentation (EDA interpretation and preprocessing description).
