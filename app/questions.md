# Shown in the Q&A tab. "##" starts a group, "###" a question, and the text below it is the answer.

## The project

### What does this project do?
It predicts how much energy a home's appliances will use in the **next 10 minutes**, in watt-hours (Wh). It uses recent energy use, the time, room sensors and the weather.

### Is this classification or regression?
**Regression**, because the answer is a number (Wh) and not a category. It is also a **time-series** problem, because the order of the readings matters.

### Where could this be useful?
A home energy system could use it to expect a busy period, shift flexible loads such as a washing machine, or notice use that is unusually high. It would first need data from that home.

### Which tools did you use?
**Python**, with pandas for the data, scikit-learn and XGBoost for the models, SHAP for the explanations, matplotlib, seaborn and Altair for the charts, and Streamlit for this app.

## The data

### Where does the data come from?
From the **UCI Machine Learning Repository**: "Appliances Energy Prediction" by L. M. Candanedo. It has 19,735 readings from one low-energy house in Stambruges, Belgium, taken every 10 minutes from 11 January to 27 May 2016.

*Show: the Dataset tab.*

### How did you clean the data?
The code checks for missing values, repeated times, gaps and wrong columns, and it found none. I then removed two random columns (`rv1`, `rv2`) and the first day, because that day has no "same time yesterday" value.

*Show: About → How the model was built.*

### Why did you remove rv1 and rv2?
The authors added them as **random numbers** to test whether people would notice. They say nothing about energy, so they could only add noise.

### There are outliers. Why did you keep them?
About 10.8% of readings are above the outlier limit of 175 Wh. They are **real events**, such as cooking, and not mistakes. Removing them would hide the bursts that the model needs to learn.

*Show: Data patterns → Are the spikes errors?*

## The features

### What are the features?
There are **38**: time (hour, day, month), recent use (10 minutes to 24 hours ago, plus averages), lights, the weather, and how much each room changed compared with its last 24 hours.

*Show: Prediction → Feature values sent to the model.*

### What is a lag feature?
A past value given to the model as an input. For example, `lag_10min` is the energy used 10 minutes ago. It is the strongest feature, with 55% of the total effect.

### Why do you use sine and cosine for the hour?
To a model, 23 and 0 look far apart, although 23:00 and 00:00 are only one hour apart. Sine and cosine place the hours on a **circle**, so midnight sits next to 23:00.

### Why not use the room temperatures directly?
The test month, May, is **warmer than the training months**. With raw temperatures the models learned "warm house means busy house" and predicted too much in May. Using the change against the last 24 hours fixed this.

### How did you prevent data leakage?
In three ways. The data is split **by date** and never shuffled. Every lag and average uses only past readings. The settings are tuned inside the training period only. Automatic tests check the split and the lags.

*Show: Data patterns → Training and testing.*

## The model

### Which models did you compare?
Linear Regression, Ridge, Random Forest, Gradient Boosting and XGBoost, plus a **simple guess** that repeats the last reading. A useful model must beat that guess.

*Show: Model comparison.*

### Why did you choose Random Forest?
It had the **lowest cross-validation error**: 65.4 Wh, against 66.8 for the next best. On the test data its RMSE is 56.8 Wh. XGBoost is almost tied at 56.9, so the difference between them is very small.

### How does a Random Forest work?
It builds many decision trees, here **152**, each on a random part of the data. Each tree gives an answer, and the forest takes the **average**. This is steadier than one tree, because the trees make different mistakes.

### Why do you take the log of the energy?
Most readings are small and a few are very large. Learning `log(1 + Wh)` stops those few from dominating the training. Predictions are converted back to Wh before they are scored.

### How did you choose the model settings?
With a **random search**: 8 combinations for each model that has settings, each checked with 5 time-series folds. Every fold is checked on data that comes **after** its training data.

### What do RMSE, MAE, R² and MAPE mean?
- **RMSE (56.8 Wh):** typical error, with big misses counted extra.
- **MAE (22.8 Wh):** average error.
- **R² (0.58):** the model explains 58% of the ups and downs.
- **MAPE (19.1%):** average error as a percentage.

### Is an R² of 0.58 good?
It is reasonable for this problem. People switch appliances on without warning, so part of the use **cannot be predicted**. The simple guess reaches only 0.45. About 78% of test predictions are within 20 Wh of the real value.

### Is the model overfitting?
**Not badly.** Its RMSE is 55.8 Wh on the training data and 56.8 Wh on the test data. R² does fall from 0.72 to 0.58, so it fits the training period somewhat better. Limiting the depth to 10 and keeping at least 8 readings per leaf helps to control this.

### What is SHAP?
A method that shows how much each feature **pushed one prediction** up or down. All the pushes together, added to the average prediction, give the final answer (on the log scale).

*Show: Prediction → What pushed this prediction up or down.*

## Limits and next steps

### What are the weaknesses?
- It has seen only **one house** and no summer or autumn.
- It underestimates big bursts: above 400 Wh the average error is about 250 Wh.
- It usually notices a spike one reading (10 minutes) late.

### Can it predict tomorrow's use?
**No.** It predicts only the next 10 minutes and needs the latest readings. A day-ahead forecast would need different features and a new model.

### Would it work in another house?
Not directly. Another house has other appliances and habits. The **method** can be reused, but the model should be trained again on that house's data.

### How would you improve it?
Use a full year of data and more homes, add signals for when an appliance is switched on, and test more settings. I would also try a model that first predicts **whether** a burst will start, and then how big it will be.
