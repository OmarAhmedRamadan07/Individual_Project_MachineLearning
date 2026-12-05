# 05 Selective transfer
Implementation of the specification in `Literature_and_Selective_Transfer_Spec.md` (section 3).

| Notebook | What it does | Main outputs (`outputs/`) |
|---|---|---|
| 13_MSM_Selective_Transfer | recoverability r, diagnostic benefit d, transfer weights, student trained with the weights, ablations (uniform, random, only r, only d, shuffled labels) and a paired bootstrap over runs | selective_results_*, selective_comparison_*, selective_per_run_*, selective_diagnostics_*, selective_settings_*, selective_window_weights_* |

Helper code: `shared/msm_transfer.py`. Result on this data: not better than uniform distillation (see the Findings cell).
