import numpy as np

from src.config import (
    INDOOR_HUMIDITY,
    INDOOR_TEMPS,
    NOISE,
    STEPS_PER_HOUR,
    TARGET,
    TEST_FRACTION,
    TIME,
)

# Each lag looks back a whole number of 10-minute steps, so it only uses readings
# that were already recorded when the prediction is made.
LAGS = {
    "lag_10min": 1,
    "lag_20min": 2,
    "lag_1h": STEPS_PER_HOUR,
    "lag_3h": 3 * STEPS_PER_HOUR,
    "lag_24h": 24 * STEPS_PER_HOUR,
}
ROLLING = {"roll_mean_1h": STEPS_PER_HOUR, "roll_mean_3h": 3 * STEPS_PER_HOUR}
DAY = 24 * STEPS_PER_HOUR

TIME_FEATURES = ["hour", "day_of_week", "is_weekend", "month", "hour_sin", "hour_cos"]
HISTORY = [*LAGS, *ROLLING, "roll_std_1h"]
OUTDOOR = ["T_out", "RH_out", "Windspeed", "Visibility", "Tdewpoint", "Press_mm_hg"]
# Indoor sensors enter as the change against their own trailing 24-hour mean.
# The absolute readings drift with the season: May is warmer than any training day,
# and trees then mistake "warm house" for "busy house". A short-term rise in the
# kitchen temperature or bathroom humidity is what signals cooking or a shower.
INDOOR_CHANGE = [f"{name}_vs_24h" for name in [*INDOOR_TEMPS, *INDOOR_HUMIDITY]]
FEATURES = [*TIME_FEATURES, *HISTORY, "lights", *OUTDOOR, "T_in_out_diff", *INDOOR_CHANGE]
BASELINE = "lag_10min"  # naive forecast: the previous reading


def build_features(data):
    """Add calendar, lag, rolling and temperature features, then drop the warm-up rows.

    rv1 and rv2 are removed: the dataset authors generated them as random numbers
    to test feature selection (in this file they are even identical), so they carry
    no information about energy use and would only let a flexible model fit noise.
    """
    frame = data.drop(columns=NOISE).sort_values(TIME).reset_index(drop=True)
    stamp = frame[TIME]
    fractional_hour = stamp.dt.hour + stamp.dt.minute / 60

    frame["hour"] = stamp.dt.hour
    frame["day_of_week"] = stamp.dt.day_of_week
    frame["is_weekend"] = (frame["day_of_week"] >= 5).astype(int)
    frame["month"] = stamp.dt.month
    frame["hour_sin"] = np.sin(2 * np.pi * fractional_hour / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * fractional_hour / 24)

    energy = frame[TARGET]
    for name, steps in LAGS.items():
        frame[name] = energy.shift(steps)
    previous = energy.shift(1)  # rolling windows end at the previous reading
    for name, steps in ROLLING.items():
        frame[name] = previous.rolling(steps).mean()
    frame["roll_std_1h"] = previous.rolling(STEPS_PER_HOUR).std()

    frame["T_in_mean"] = frame[INDOOR_TEMPS].mean(axis=1)
    frame["T_in_out_diff"] = frame["T_in_mean"] - frame["T_out"]
    for sensor in [*INDOOR_TEMPS, *INDOOR_HUMIDITY]:
        trailing = frame[sensor].shift(1).rolling(DAY).mean()
        frame[f"{sensor}_vs_24h"] = frame[sensor] - trailing

    # The first 24 hours have no lag_24h or 24-hour mean; drop them instead of imputing.
    frame = frame.dropna(subset=FEATURES).reset_index(drop=True)
    return frame[[TIME, *FEATURES, "T_in_mean", TARGET]]


def time_split(frame, test_fraction=TEST_FRACTION):
    """Train on the earliest rows and test on the latest rows, without shuffling."""
    frame = frame.sort_values(TIME).reset_index(drop=True)
    cut = int(len(frame) * (1 - test_fraction))
    training, test = frame.iloc[:cut], frame.iloc[cut:]
    if training[TIME].max() >= test[TIME].min():
        raise ValueError("The training period must end before the test period starts.")
    return training, test
