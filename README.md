# Household Appliance Energy Consumption Prediction

Predict the energy used by household appliances in the next 10-minute interval (Wh) from indoor temperature and humidity, outdoor weather, time of day and recent energy use. The data come from one low-energy house in Belgium, recorded every 10 minutes for four and a half months.

**Live demo:** [abhishek-household-energy.streamlit.app](https://abhishek-household-energy.streamlit.app)

This INT234 Predictive Analytics project compares Linear Regression, Ridge, Random Forest, Gradient Boosting and XGBoost with a naive "previous value" baseline. The practical questions are whether sensor and calendar data improve on simply repeating the last reading, and which conditions drive consumption.

## Run the project

Use Python 3.11. From this folder run:

```bash
python -m pip install -r requirements.txt
python scripts/download_data.py      # fetches and checksums the UCI archive into data/
python main.py                       # EDA charts, features, tuning, evaluation, SHAP (about 5–10 min)
python -m pytest -v                  # leakage, NaN, baseline and app checks
streamlit run app/app.py             # interactive demo
```

`python main.py --quick` runs a smaller random search for a fast check.

1. `scripts/download_data.py` downloads the official UCI ZIP into `data/` and verifies its SHA-256.
2. `main.py` runs the full pipeline. It reads and validates the 19,735 readings, builds features, splits the timeline, tunes five models, and saves every chart and table in `reports/` and the best model in `models/`.
3. `src/` holds the pipeline code: `data.py` (loading and checks), `features.py` (feature engineering and the time split), `models.py` (models, search spaces and metrics), `charts.py` (plots) and `explain.py` (feature importance and SHAP).
4. `notebooks/01_eda.ipynb` explores the target, missing values, correlations, outliers and daily and weekly patterns. `notebooks/02_modeling.ipynb` walks through the features, the split, the model comparison and the drivers for a classroom demonstration.
5. `streamlit run app/app.py` opens the demo. The landing page (`app/landing.py`) shows four moments in a drawn home with the model's real predictions, an average day, how the trees reach their answer, question by question, and a game with real test readings. The predictor (`app/predictor.py`) has sliders for recent use, time and conditions, and seven tabs. Wattson, an electricity meter, explains what each change did and leads a short tour. Every chart comes with a summary, an explanation and its Python code. `app/shared.py` holds what both pages use, and the Q&A answers are in `app/questions.md`.
6. `tests/test_pipeline.py` checks that the training period precedes the test period, that there are no NaNs after the lags, that the best model beats the naive baseline, that the app starts and explains changes correctly, and that the numbers on the landing page match the data and the model.
7. `data/README.md` documents the original UCI dataset, field meanings, license and checksum.

## Dataset

[UCI Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction): 19,735 readings at 10-minute intervals from 11 January to 27 May 2016. The target `Appliances` is the energy used by appliances in each interval, in Wh. The inputs are temperature and humidity in nine areas inside and around the house (ZigBee sensors), lighting energy, and six weather variables from the nearest airport. There are no missing values, duplicate timestamps or gaps.

The target is strongly right-skewed: the median is 60 Wh, the mean 98 Wh, the maximum 1,080 Wh, and the skew 3.39. About 11% of intervals are IQR outliers, but they are real appliance bursts and are kept. Use peaks around 18:00 on every day of the week.

![Raw and log-transformed distribution of appliance energy](reports/01_target_distribution.png)

![Average energy use by hour and by day of week](reports/02_daily_weekly_pattern.png)

## Method

**Features (38).** Calendar: hour, day of week, weekend flag, month, and the sin/cos of the hour. Recent use: lags of 10 min, 20 min, 1 h, 3 h and 24 h, the rolling mean over 1 h and 3 h, and the rolling standard deviation over 1 h. Every window ends at the previous reading. Weather: outdoor temperature, humidity, wind speed, visibility, dew point and pressure. Also lighting energy, the indoor-minus-outdoor temperature difference, and each indoor sensor's change against its own trailing 24-hour mean. The first day is dropped because it has no 24-hour lag, which leaves 19,591 rows with no NaNs.

**Dropped variables.** `rv1` and `rv2` are random numbers that the dataset authors added to test feature selection. In this file the two columns are identical, and their correlation with energy use is −0.01, so they could only add noise.

**Why indoor sensors enter as changes.** The test month (May) is warmer than any training day: 72% of test intervals have a mean indoor temperature above the training maximum. With absolute indoor temperatures, the tree models learned "warm house = busy house" from winter data and over-predicted all of May. XGBoost reached a test R² of −1.29 on the raw target. A rise against the last 24 hours keeps the useful signal, such as cooking heat or shower humidity, without the seasonal drift.

**Split.** The earliest 80% of the timeline is used for training (12 Jan – 30 Apr 12:50, 15,672 rows) and the latest 20% for testing (30 Apr 13:00 – 27 May, 3,919 rows), with no shuffling. Hyperparameters are tuned with `RandomizedSearchCV` (8 draws) over `TimeSeriesSplit(5)` inside the training period, so every validation fold comes after the rows it was trained on. The best model is chosen by cross-validated RMSE, not by its test score.

**Models.** All five learn `log(1 + Wh)` to reduce the pull of spikes, and predictions are converted back to Wh before scoring. Linear Regression and Ridge use standardized inputs. The baseline predicts that the next 10 minutes equal the last 10.

![Time-ordered training and test periods](reports/06_time_split.png)

## Results

Scores are measured on the 3,919 test intervals (30 April – 27 May 2016). MAPE is the mean absolute percentage error.

| Model | Tuned setting | RMSE (Wh) | MAE (Wh) | R² | MAPE | CV RMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** | 152 trees, depth 10, min leaf 8, 70% of features | **56.81** | **22.82** | **0.582** | **19.1%** | **65.43** |
| XGBoost | 585 trees, depth 4, learning rate 0.032 | 56.90 | 23.30 | 0.580 | 19.7% | 66.83 |
| Gradient Boosting | 199 trees, depth 2, learning rate 0.034 | 58.77 | 23.43 | 0.552 | 19.1% | 66.77 |
| Ridge | α = 567 | 66.59 | 26.64 | 0.425 | 22.2% | 80.56 |
| Linear Regression | – | 69.00 | 27.90 | 0.383 | 23.8% | 88.25 |
| Naive (previous value) | y(t) = y(t − 10 min) | 65.19 | 26.05 | 0.449 | 21.9% | – |

![Test RMSE and R² for five regressors and the naive baseline](reports/07_model_comparison.png)

The Random Forest cuts RMSE by 13% and MAE by 12% against the naive baseline, and explains 58% of the variance against 45%. XGBoost is practically tied with it. The linear models do not beat the baseline on RMSE. Energy use depends on interactions, such as a high last reading at 18:00 versus at 03:00, that a linear model cannot express.

![Actual versus predicted energy for the Random Forest](reports/08_actual_vs_predicted.png)

![Residuals of the Random Forest](reports/09_residuals.png)

Errors grow with the size of the burst. The mean absolute error is 8 Wh for intervals at or below 60 Wh (half of the test set), 29 Wh for 100–200 Wh, and 250 Wh above 400 Wh. The model follows the shape of each spike but usually one interval late, and it underestimates the peak.

## Top drivers

Ranked by mean |SHAP| for the Random Forest on 1,000 test intervals. SHAP values are on the log-Wh scale, and a positive value raises the prediction.

![SHAP summary for the Random Forest](reports/11_shap_summary.png)

| Rank | Driver | Share | Interpretation |
| ---: | --- | ---: | --- |
| 1 | `lag_10min` | 55% | Use in the previous 10 minutes is the strongest signal: appliances run in bursts. |
| 2 | `roll_mean_1h` | 14% | The average over the last hour sets the current activity level, such as a cooking or laundry session. |
| 3 | `lag_20min` | 5% | At the same last reading, a high value 20 minutes ago slightly *lowers* the forecast: a spike that has already lasted is likely ending. |
| 4 | `roll_std_1h` | 4% | A volatile hour, with appliances switching on and off, pushes the prediction up. |
| 5 | `hour_cos` | 4% | Time of day: daytime and the evening peak raise the forecast, and night hours lower it. |
| 6 | `roll_mean_3h` | 3% | A longer memory that separates a busy afternoon from a single spike. |
| 7 | `hour_sin` | 2% | Together with `hour_cos`, places the interval on the 24-hour clock. |
| 8 | `hour` | 1% | Refines the cyclic pair around the 17:00–19:00 peak. |
| 9 | `RH_2_vs_24h` | 0.8% | Rising living-room humidity against its 24-hour mean signals people in the room. |
| 10 | `T3_vs_24h` | 0.8% | Rising laundry-room temperature suggests the washer or dryer is running. |

Recent use accounts for about 80% of the explanation and time of day for about 8%. The indoor sensors help as occupancy signals, through humidity and temperature changes in particular rooms. The weather barely matters over a 10-minute horizon. The built-in Random Forest importance gives the same top four ([`reports/feature_importance.csv`](reports/feature_importance.csv)).

## Output tables

`test_scores.csv` is the comparison table above, and `cv_scores.csv` lists every random-search candidate with its cross-validated RMSE. `shap_importance.csv` and `feature_importance.csv` rank the drivers. Running `main.py` also writes `test_predictions.csv`, with every test interval's actual value and each model's prediction. `models/best_model.joblib` is the fitted Random Forest pipeline, and `models/best_model.json` records its features, periods, scores and the typical input values the app starts from.

## How to demo (viva)

1. `streamlit run app/app.py`. Pick a moment on the landing page, then click **Take the tour** for a guided start, or **Open the predictor**. The Prediction tab predicts 60 Wh for a quiet Wednesday at 18:00.
2. Drag **Previous 10 minutes** to 800 Wh. The forecast rises to about 520 Wh, not 800. Wattson says what changed and why, and the "What happens when you change it" chart shows the forecast for every other value.
3. Click **Cooking dinner** (271 Wh), then **Burst just ended** (97 Wh): the forecast falls quickly once the latest reading drops. Then move **Hour of day** to see that time matters, but less than recent use.
4. Open **Model comparison**. Under each chart, the tabs explain what is happening, how to read it and the Python code. Tree ensembles beat the naive "previous value" baseline (RMSE 56.8 vs 65.2), but the linear models do not.
5. Use **Dataset** and **Q&A** to answer questions: type a word such as "leakage" to find the answer.
6. Open **Drivers (SHAP)**: recent use dominates, then time of day. Explain why indoor sensors are used as 24-hour changes: the warmer test month would otherwise break the model.

## Limitations

- **One house, 4.5 months.** The data cover a single low-energy house from January to May. The model has not seen summer or other households, and month 5 never appears in training.
- **Short horizon.** The model forecasts only the next 10 minutes and relies on knowing the last reading. Without recent meter data it loses most of its accuracy, and it is not a day-ahead forecast.
- **Spikes stay hard.** Large bursts above 400 Wh are underestimated by about 250 Wh on average and are predicted one interval late. RMSE is dominated by these few events.
- **Log target.** Fitting on `log(1 + Wh)` lowers MAE and MAPE but biases predictions toward the median, which costs some RMSE on peaks.
- **Light tuning.** Eight random draws per model on one time split. XGBoost and Random Forest are within 0.1 Wh RMSE of each other, so the "best model" ranking is not decisive.
- **Simple app inputs.** By default the app estimates the 1-hour and 3-hour averages from three recent readings. One slider moves every room's temperature or humidity change together, and the 3-hour lag is approximated by the 3-hour mean.

Dataset attribution and license are in [data/README.md](data/README.md). The project structure follows the [fan vibration classification](https://github.com/Arjun-Walia/fan-vibration-classification) coursework reference.
