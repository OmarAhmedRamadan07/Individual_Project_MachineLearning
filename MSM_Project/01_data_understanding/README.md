# 01 Data understanding
What is in the data. Nothing here trains a model.

| Notebook | What it does | Main outputs (`outputs/`) |
|---|---|---|
| 01_MSM_Data_Loading_and_Sensor_Availability | which files and sensors each machine has | file_availability_by_machine, label_counts, mtc_columns_by_machine, controller_variables_by_meaning, extra_sensor_availability |
| 02_MSM_Run_Audit | quality check of all 69 runs | run_audit, run_audit_summary, run_audit_plots.png |
| 03_MSM_Run_Inventory | every label segment, run type and condition | run_inventory, all_label_segments, label1_episodes, condition_summary |
| 04_MSM_XML_Mapping | matches controller columns to the machine XML models (run after 03) | controller_variables_xml_check |
