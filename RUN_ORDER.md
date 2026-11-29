# Run order after the fixes (imi_vm20i)

1. Copy the files of `code/` into your project `code/` folder (replace the old ones, including msm_common.py).
2. MSM_Audio_Alignment_Labels.ipynb  (gap rule fixed; dataset12 comes back, expected 34 of 37 runs usable)
3. MSM_Audio_Features.ipynb  (must be re-run: it stopped at the old rule; it now stops by itself if it is stale)
4. MSM_XML_Mapping.ipynb  (closes the "to confirm" controller variables)
5. Paste the printed numbers of steps 2 to 4 back, and fill the Findings cells.
