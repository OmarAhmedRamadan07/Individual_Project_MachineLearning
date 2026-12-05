"""
Project layout (one folder per task; each folder holds its notebooks AND its outputs):

    Data/                           the dataset (not in the repository). It can sit inside this project folder or one folder above it.
    shared/                         helper code used by several notebooks (msm_common, msm_audio, msm_eval, msm_paths)
    01_data_understanding/          MSM_Data_Loading_and_Sensor_Availability, MSM_Run_Audit, MSM_Run_Inventory, MSM_XML_Mapping
        outputs/
    02_split_and_windows/           MSM_Split_Manifest, MSM_Whitelist_and_Windows, MSM_Speed_Leakage_Check
        outputs/
    03_audio/                       MSM_Audio_Controller_Alignment, MSM_Audio_Alignment_Labels, MSM_Audio_Features
        outputs/
    04_baselines/                   MSM_Baselines, MSM_LUPI_Cost_Harm
        outputs/
    05_selective_transfer/          MSM_Selective_Transfer
        outputs/
    06_label2_evaluation/           MSM_Label2_Evaluation
        outputs/

The notebooks keep writing `OUT_DIR / "some_file.csv"`. `routed()` looks at the file NAME and returns the path
<task folder>/outputs/<file>. Reading works the same way, so a notebook always finds the file that an earlier
notebook wrote, even when it sits in another task folder.

To add a new output file name: add one line to RULES (first matching rule wins).
"""
import os
import re
from pathlib import Path

TASKS = {
    "data": "01_data_understanding/outputs",
    "split": "02_split_and_windows/outputs",
    "audio": "03_audio/outputs",
    "baselines": "04_baselines/outputs",
    "selective": "05_selective_transfer/outputs",
    "extra": "06_label2_evaluation/outputs",
}

# (regular expression on the file name, task key). First match wins.
RULES = [
    (r"^envelope_cache$", "audio"),
    (r"^alignment_.*", "audio"),
    (r"^windows_audio_status_.*", "audio"),
    (r"^audio_features_.*", "audio"),
    (r"^windows_.*", "split"),
    (r"^predictor_whitelist\.csv$", "split"),
    (r"^speed_leakage_.*", "split"),
    (r"^split_(manifest|summary)_.*", "split"),
    (r"^run_audit.*", "data"),
    (r"^(run_inventory|all_label_segments|label1_episodes|condition_summary)\.csv$", "data"),
    (r"^controller_variables_xml_check\.csv$", "data"),
    (r"^(file_availability_by_machine|label_counts|mtc_columns_by_machine|controller_variables_by_meaning|extra_sensor_availability)\.csv$", "data"),
    (r"^baseline_.*", "baselines"),
    (r"^selective_.*", "selective"),
    (r"^label2_.*", "extra"),
]


def folder_for(name):
    """'<task folder>/outputs' for a file name, or None if no rule matches."""
    for pattern, key in RULES:
        if re.match(pattern, name):
            return TASKS[key]
    return None


class RoutedOut:
    """Stands in for the old `outputs/` folder: `OUT_DIR / name` gives <project>/<task>/outputs/<name>."""

    def __init__(self, project_root):
        self.base = Path(project_root)

    def __truediv__(self, name):
        name = str(name)
        sub = folder_for(Path(name).name) if "/" not in name and "\\" not in name else None
        target = self.base / sub if sub else self.base / "outputs_unsorted"
        target.mkdir(parents=True, exist_ok=True)
        return target / name

    def mkdir(self, *args, **kwargs):
        self.base.mkdir(parents=True, exist_ok=True)

    def exists(self):
        return self.base.exists()

    def resolve(self):
        return RoutedOut(self.base.resolve())

    def iterdir(self):
        """All output files of all tasks (the cache folder is skipped)."""
        for sub in sorted(set(TASKS.values())):
            d = self.base / sub
            if d.exists():
                for p in sorted(d.rglob("*")):
                    if p.is_file() and "envelope_cache" not in p.parts:
                        yield p

    def __fspath__(self):
        return str(self.base)

    def __str__(self):
        return str(self.base)

    __repr__ = __str__


def routed(project_root):
    return project_root if isinstance(project_root, RoutedOut) else RoutedOut(project_root)


def project_root():
    """The folder that contains shared/ (found by going up from the notebook's folder)."""
    here = Path.cwd().resolve()
    for p in (here, *here.parents):
        if (p / "shared" / "msm_paths.py").exists():
            return p
    raise FileNotFoundError("Project folder (the one that contains shared/) not found. Open the notebook from its task folder.")


def find_data_dir():
    """Data folder: MSM_DATA_DIR if set, else a folder called Data inside the project folder or in any folder above it."""
    if os.environ.get("MSM_DATA_DIR"):
        return Path(os.environ["MSM_DATA_DIR"])
    root = project_root()
    for p in (root, *root.parents[:3]):
        if (p / "Data").is_dir():
            return p / "Data"
    return root / "Data"          # not found: the notebook's assert prints this path
