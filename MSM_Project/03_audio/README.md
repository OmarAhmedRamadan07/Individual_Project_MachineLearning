# 03 Audio
Sound is used only to train the teacher.

| Notebook | What it does | Main outputs (`outputs/`) |
|---|---|---|
| 08_MSM_Audio_Controller_Alignment | first alignment attempts (sound against controller load) | alignment_<machine>, alignment_<machine>_v2 (old) |
| 09_MSM_Audio_Alignment_Labels | final alignment using the labels | alignment_<machine>_final (use this one), windows_audio_status_*, envelope_cache/ |
| 10_MSM_Audio_Features | 24 sound features per window | audio_features_* |
