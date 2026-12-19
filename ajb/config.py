import os
from pathlib import Path

DATA = Path(os.environ.get("AJB_DATA", "data"))
RESULTS = Path(os.environ.get("AJB_RESULTS", "results"))
SEED = 0
FPR = 0.01  # benign false-positive rate the alert threshold is fixed at

# Public datasets the loaders pull from (all optional; the pipeline also runs on synthetic data).
HF_IN_THE_WILD = "TrustAIRLab/in-the-wild-jailbreak-prompts"   # dated, Dec 2022-Dec 2023 -> drift axis
HF_JAILBREAKS_OVER_TIME = "djapp18/JailbreaksOverTime"         # dated real traffic, 10 months
HF_HACKAPROMPT = "hackaprompt/hackaprompt-dataset"            # ~600K human adversarial -> scale axis
HF_WILDGUARD = "allenai/wildguardmix"                         # benign-injection hard negatives


def _cpu_quota() -> int:
    try:
        q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
        p = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        if q > 0:
            return max(1, q // p)
    except OSError:
        pass
    try:
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max":
            return max(1, int(q) // int(p))
    except (OSError, ValueError):
        pass
    return os.cpu_count() or 1


CPUS = int(os.environ.get("AJB_CPUS", _cpu_quota()))
