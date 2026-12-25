# UCI Appliances Energy Prediction data

`appliances_energy_prediction.zip` is an unmodified copy of the official UCI download, fetched by `scripts/download_data.py`. The archive contains one CSV, `energydata_complete.csv`, with 19,735 rows recorded every 10 minutes from 2016-01-11 17:00 to 2016-05-27 18:00 in a low-energy house in Stambruges, Belgium.

| Column | Meaning |
| --- | --- |
| `date` | Timestamp of the 10-minute interval (`YYYY-MM-DD HH:MM:SS`). |
| `Appliances` | **Target.** Energy used by appliances in the interval, in Wh. |
| `lights` | Energy used by light fixtures in the interval, in Wh. |
| `T1` … `T9` | Indoor temperatures in °C: kitchen, living room, laundry, office, bathroom, outside north side (`T6`), ironing room, teenager room, parents room. |
| `RH_1` … `RH_9` | Relative humidity in % for the same areas. |
| `T_out`, `RH_out` | Outdoor temperature (°C) and humidity (%) from the Chièvres airport weather station. |
| `Press_mm_hg`, `Windspeed`, `Visibility`, `Tdewpoint` | Pressure (mm Hg), wind speed (m/s), visibility (km) and dew point (°C) from the same station. |
| `rv1`, `rv2` | Random variables that the authors added to test feature selection. In this file the two columns are identical. |

Indoor readings come from a ZigBee wireless sensor network and appliance energy from m-bus meters. The weather station data were merged by date and linearly interpolated to the 10-minute grid.

- Dataset credit: L. M. Candanedo, *Appliances Energy Prediction*, UCI Machine Learning Repository, 2017. [DOI](https://doi.org/10.24432/C5VC8G).
- Paper: L. M. Candanedo, V. Feldheim and D. Deramaix, "Data driven prediction models of energy use of appliances in a low-energy house", *Energy and Buildings* 140 (2017) 81–97.
- [Official dataset page](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction)
- [Original ZIP](https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip)
- Data license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Archive SHA-256: `2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a`

The app's Dataset tab uses two small files made from this archive: `columns.csv` (meaning, unit and range of each column) and `sample_rows.csv` (the first 12 rows, rounded to 2 decimals).
