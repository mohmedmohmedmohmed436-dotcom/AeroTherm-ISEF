"""
AeroTherm - central configuration.

Everything you normally need to change is here.  The Arduino-side safety limits live in the
sketch (AeroTherm_Arduino.ino); this program reads them back from the '#INFO' line when it
connects, so the two sides cannot silently disagree.

Three kinds of data are NEVER mixed anywhere in this project:
  * experimental  - real measurements from the Arduino          -> data/experimental_data.csv
  * simulated     - output of the engine model (assumed inputs) -> data/simulated_data.csv
  * virtual       - fake Arduino used only to test the software -> data/virtual_test/
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SIM_DIR = ROOT / "simulation"
for _p in (SIM_DIR, ROOT):                       # ROOT ends up first on sys.path
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# ----------------------------------------------------------------------------- folders
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"
MODELS_DIR = RESULTS_DIR / "models"

VIRTUAL_DATA_DIR = DATA_DIR / "virtual_test"
VIRTUAL_GRAPHS_DIR = RESULTS_DIR / "virtual_graphs"
VIRTUAL_MODELS_DIR = RESULTS_DIR / "models_virtual"

# ----------------------------------------------------------------------------- files
EXPERIMENTAL_CSV = DATA_DIR / "experimental_data.csv"      # REAL Arduino measurements only
SIMULATED_CSV = DATA_DIR / "simulated_data.csv"            # engine model, ASSUMED parameters
VIRTUAL_CSV = VIRTUAL_DATA_DIR / "virtual_test_data.csv"   # fake Arduino, software tests only
EVENTS_CSV = DATA_DIR / "events_log.csv"
VIRTUAL_EVENTS_CSV = VIRTUAL_DATA_DIR / "events_log.csv"
REJECTED_LOG = DATA_DIR / "rejected_lines.log"
PREDICTIONS_CSV = RESULTS_DIR / "predictions_log.csv"
VIRTUAL_PREDICTIONS_CSV = VIRTUAL_DATA_DIR / "predictions_log.csv"


@dataclass(frozen=True)
class DataPaths:
    """Everything that depends on whether the data is real or virtual."""
    source: str                 # "arduino" or "virtual" - written into every CSV row
    data_csv: Path
    events_csv: Path
    predictions_csv: Path
    models_dir: Path
    graphs_dir: Path
    fsync: bool                 # real data: force every row onto the disk


REAL_PATHS = DataPaths("arduino", EXPERIMENTAL_CSV, EVENTS_CSV, PREDICTIONS_CSV,
                       MODELS_DIR, GRAPHS_DIR, True)
VIRTUAL_PATHS = DataPaths("virtual", VIRTUAL_CSV, VIRTUAL_EVENTS_CSV, VIRTUAL_PREDICTIONS_CSV,
                          VIRTUAL_MODELS_DIR, VIRTUAL_GRAPHS_DIR, False)


def paths_for(virtual: bool) -> DataPaths:
    return VIRTUAL_PATHS if virtual else REAL_PATHS


# ----------------------------------------------------------------------------- serial link
BAUD_RATE = 115200
SERIAL_TIMEOUT_S = 0.2          # read timeout of the port
STARTUP_TIMEOUT_S = 8.0         # an Uno resets when the port opens: wait for its header line
HEARTBEAT_S = 1.0               # PING period while the laptop controls the relay (needs < 5 s)
RECONNECT_DELAYS_S = (1.0, 2.0, 5.0)

# ----------------------------------------------------------------------------- data format
CSV_HEADER = "time_ms,T1_C,T2_C,cooling_state,sensor1_status,sensor2_status"
T_MIN_VALID_C = -20.0           # plausibility window for an 'OK' reading (MAX6675: 0..1024)
T_MAX_VALID_C = 1100.0
SAMPLE_PERIOD_S = 1.0           # the sketch sends one row per second
GAP_THRESHOLD_MS = 2500         # a larger jump in time_ms counts as lost data

# What the two thermocouples measure on the prototype
SENSOR_ROLES = {
    "T1": "T1 - combustion chamber (hot zone)",
    "T2": "T2 - after the cooling system (outlet)",
}

# Used only when the Arduino does not report its limits in '#INFO' (keep equal to the sketch!)
DEFAULT_LIMITS = {
    "warn_c": 250.0,
    "max_c": 400.0,
    "cool_on_c": 150.0,
    "cool_off_c": 120.0,
    "hyst_c": 5.0,
    "timeout_ms": 5000.0,
    "sample_ms": 1000.0,
}

EXPERIMENT_LABELS = [
    "no_cooling", "coil_only", "coil_plus_thermal_layer",
    "local_thermostat", "ai_control", "other",
]

# ----------------------------------------------------------------------------- machine learning
FEATURE_HORIZON_S = 30          # predict T1 this many seconds ahead
FEATURE_RATE_WINDOW_S = 5       # rate-of-change window used as a feature
TRAIN_FRAC = 0.60               # chronological split (no shuffling!)
VAL_FRAC = 0.20
# A model is only called READY if ALL of these hold (otherwise: "not ready for reliable training")
MIN_SESSIONS = 3
MIN_TRAIN_WINDOWS = 300
MIN_VAL_WINDOWS = 60
MIN_TEST_WINDOWS = 60
MIN_TARGET_STD_C = 2.0
MIN_SKILL_VS_PERSISTENCE = 0.10  # test MAE must beat "T1 stays the same" by at least 10 %
