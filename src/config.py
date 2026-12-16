from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "appliances_energy_prediction.zip"
CSV_NAME = "energydata_complete.csv"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
BEST_MODEL = MODELS / "best_model.joblib"
MODEL_CARD = MODELS / "best_model.json"

TARGET = "Appliances"
TIME = "date"
INDOOR_TEMPS = [f"T{i}" for i in [1, 2, 3, 4, 5, 7, 8, 9]]  # T6 is outside the house
INDOOR_HUMIDITY = [f"RH_{i}" for i in [1, 2, 3, 4, 5, 7, 8, 9]]
SENSORS = (
    ["lights"]
    + [name for i in range(1, 10) for name in (f"T{i}", f"RH_{i}")]
    + ["T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint"]
)
NOISE = ["rv1", "rv2"]
EXPECTED_COLUMNS = [TIME, TARGET, *SENSORS, *NOISE]

STEPS_PER_HOUR = 6  # one row every 10 minutes
TEST_FRACTION = 0.2
CV_SPLITS = 5
RANDOM_STATE = 42
