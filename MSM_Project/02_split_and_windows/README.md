# 02 Split and windows
How the data is divided and cut into windows for the models.

| Notebook | What it does | Main outputs (`outputs/`) |
|---|---|---|
| 05_MSM_Split_Manifest | which runs are train, validation and test (frozen, with a hash) | split_manifest_*, split_summary_* |
| 06_MSM_Whitelist_and_Windows | allowed predictors (speed and load only) and the causal windows | predictor_whitelist, windows_*, windows_lost_*, windows_label2_* |
| 07_MSM_Speed_Leakage_Check | shows that speed identifies the experimental setup | speed_leakage_* |
