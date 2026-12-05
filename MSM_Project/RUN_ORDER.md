# Run order (imi_vm20i)

Run the notebooks in the order of their numbers, each one from its own folder (the raw data `Data/` is needed for 01 to 03, 08 to 10 only).

1. 01 to 04 in `01_data_understanding/` (needs Data/)
2. 05 to 07 in `02_split_and_windows/` (needs Data/)
3. 08 to 10 in `03_audio/` (needs Data/; 08 is the first attempt, 09 gives the final alignment)
4. 11 and 12 in `04_baselines/`
5. 13 in `05_selective_transfer/`
6. 14 in `06_label2_evaluation/`

Notebooks 11 to 14 need only the saved window and audio-feature files, not the raw data. The windows, split manifest and audio-feature files are included in the project folder, so these four notebooks can be re-run without the 36 GB dataset.
