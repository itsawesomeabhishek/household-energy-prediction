import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from src.config import NOISE, SENSORS, TARGET, TIME

# Validated categorical slots (blue, orange, aqua) on a white surface.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, TEXT, MUTED = "#9c9c9c", "#191919", "#666666"
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#1b64be", "#efefef", "#ec4647"])

plt.rcParams.update({
    "axes.edgecolor": "#c8c8c8",
    "axes.labelcolor": TEXT,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#ececec",
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "font.size": 9,
    "legend.frameon": False,
    "lines.linewidth": 2,
})


def save(figure, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / f"{name}.png", dpi=170, facecolor="white")
    plt.close(figure)


def month_axis(axis):
    axis.xaxis.set_major_locator(mdates.MonthLocator())
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b"))


# ---------------------------------------------------------------- exploration
def plot_target_distribution(data, folder):
    energy = data[TARGET]
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 3.5), layout="constrained")
    axes[0].hist(energy, bins=80, color=BLUE, edgecolor="white", linewidth=0.4)
    axes[0].axvline(energy.median(), color=TEXT, lw=1, ls="--")
    axes[0].annotate(f"median {energy.median():.0f} Wh", (energy.median(), axes[0].get_ylim()[1] * 0.9),
                     xytext=(6, 0), textcoords="offset points", color=TEXT, fontsize=8)
    axes[0].set(title=f"Raw Wh: long right tail (skew {energy.skew():.2f})",
                xlabel="Appliance energy per 10 minutes (Wh)", ylabel="Intervals")
    logged = np.log1p(energy)
    axes[1].hist(logged, bins=60, color=BLUE, edgecolor="white", linewidth=0.4)
    axes[1].set(title=f"log(1 + Wh): closer to symmetric (skew {logged.skew():.2f})",
                xlabel="log(1 + Wh)")
    figure.suptitle("Most intervals are low-use; a few spikes dominate the scale")
    save(figure, folder, "01_target_distribution")


def plot_time_patterns(data, folder):
    frame = data.assign(hour=data[TIME].dt.hour, day=data[TIME].dt.day_of_week)
    frame["weekend"] = frame["day"] >= 5
    by_hour = frame.groupby(["weekend", "hour"])[TARGET].mean().unstack(0)

    figure, axes = plt.subplots(1, 2, figsize=(9.6, 3.5), layout="constrained",
                                gridspec_kw={"width_ratios": [1.5, 1]})
    for column, label, color in [(False, "Weekday", BLUE), (True, "Weekend", ORANGE)]:
        axes[0].plot(by_hour.index, by_hour[column], color=color, marker="o", ms=3, label=label)
    axes[0].legend(loc="upper left")
    axes[0].set(title="Average use by hour of day", xlabel="Hour", ylabel="Mean Wh per 10 min",
                xticks=range(0, 24, 3))

    by_day = frame.groupby("day")[TARGET].mean()
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    axes[1].bar(names, by_day, color=[BLUE] * 5 + [ORANGE] * 2, width=0.7)
    for x, value in enumerate(by_day):
        axes[1].annotate(f"{value:.0f}", (x, value), xytext=(0, 3), textcoords="offset points",
                         ha="center", fontsize=8, color=TEXT)
    axes[1].set(title="Average use by day of week", ylabel="Mean Wh per 10 min")
    axes[1].grid(axis="x", visible=False)
    figure.suptitle("Use peaks around 18:00 every day; weekend mornings are busier than weekday mornings")
    save(figure, folder, "02_daily_weekly_pattern")


def plot_correlations(data, folder):
    columns = [TARGET, *SENSORS, *NOISE]
    correlation = data[columns].corr(method="spearman")[TARGET].drop(TARGET).sort_values()
    figure, axis = plt.subplots(figsize=(7.4, 6.2), layout="constrained")
    colors = [GRAY if name in NOISE else (BLUE if value > 0 else ORANGE)
              for name, value in correlation.items()]
    axis.barh(correlation.index, correlation, color=colors, height=0.7)
    axis.axvline(0, color=TEXT, lw=0.8)
    axis.set(title="Spearman correlation of each raw variable with appliance energy",
             xlabel="Spearman rank correlation")
    axis.grid(axis="y", visible=False)
    for name in NOISE:
        axis.annotate("random noise", (0, name), xytext=(8, 0),
                      textcoords="offset points", va="center", fontsize=8, color=MUTED)
    save(figure, folder, "03_target_correlation")

    figure, axis = plt.subplots(figsize=(9.6, 8), layout="constrained")
    matrix = data[[TARGET, *SENSORS]].corr()
    sns.heatmap(matrix, cmap=DIVERGING, vmin=-1, vmax=1, center=0, square=True, ax=axis,
                cbar_kws={"shrink": 0.7, "label": "Pearson correlation"},
                linewidths=0.5, linecolor="white")
    axis.set_title("Indoor temperatures move together; humidity forms a second block")
    save(figure, folder, "04_correlation_heatmap")


def plot_outliers(data, folder):
    frame = data.assign(hour=data[TIME].dt.hour)
    q1, q3 = data[TARGET].quantile([0.25, 0.75])
    fence = q3 + 1.5 * (q3 - q1)
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 3.5), layout="constrained",
                                gridspec_kw={"width_ratios": [1.6, 1]})
    sns.boxplot(data=frame, x="hour", y=TARGET, ax=axes[0], color="#b6d5f8",
                fliersize=1.2, linewidth=0.8, flierprops={"markerfacecolor": BLUE,
                                                          "markeredgecolor": BLUE, "alpha": 0.4})
    axes[0].set(title="Spikes occur at every hour, most often in the evening",
                xlabel="Hour", ylabel="Wh per 10 min")
    axes[0].set_xticks(range(0, 24, 3))
    daily = data.set_index(TIME)[TARGET].resample("D").mean()
    axes[1].plot(daily.index, daily, color=BLUE, lw=1.4)
    axes[1].set(title="Daily mean over the study period", ylabel="Mean Wh per 10 min")
    month_axis(axes[1])
    share = (data[TARGET] > fence).mean()
    figure.suptitle(f"{share:.1%} of intervals exceed the IQR fence of {fence:.0f} Wh. "
                    "They are kept as real events.")
    save(figure, folder, "05_outliers")


def plot_time_split(training, test, folder):
    figure, axis = plt.subplots(figsize=(9.6, 3), layout="constrained")
    for rows, label, color in [(training, "Training", BLUE), (test, "Test", ORANGE)]:
        daily = rows.set_index(TIME)[TARGET].resample("D").mean().dropna()
        axis.plot(daily.index, daily, color=color, lw=1.6)
        axis.annotate(f"{label}\n{rows[TIME].min():%d %b %H:%M} – {rows[TIME].max():%d %b %H:%M}",
                      (daily.index[len(daily) // 2], daily.max()), xytext=(0, 6),
                      textcoords="offset points", ha="center", fontsize=8, color=TEXT)
    axis.axvline(test[TIME].min(), color=TEXT, lw=1, ls="--")
    axis.set(title="Time-ordered split: the model never sees the future during training",
             ylabel="Daily mean Wh per 10 min")
    axis.margins(y=0.25)
    month_axis(axis)
    save(figure, folder, "06_time_split")


# ---------------------------------------------------------------- results
def plot_model_comparison(test_scores, best, folder):
    ordered = test_scores.sort_values("RMSE", ascending=False)
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), layout="constrained", sharey=True)
    for axis, metric, fmt in [(axes[0], "RMSE", "{:.1f}"), (axes[1], "R2", "{:.3f}")]:
        colors = [BLUE if name == best else GRAY for name in ordered["model"]]
        axis.barh(ordered["model"], ordered[metric], color=colors, height=0.65)
        for y, value in enumerate(ordered[metric]):
            axis.annotate(fmt.format(value), (value, y), xytext=(3, 0), textcoords="offset points",
                          va="center", fontsize=8, color=TEXT)
        axis.grid(axis="y", visible=False)
        axis.margins(x=0.15)
    axes[0].set(title="Test RMSE (Wh, lower is better)")
    axes[1].set(title="Test R² (higher is better)")
    figure.suptitle(f"{best} (blue) has the lowest cross-validated error")
    save(figure, folder, "07_model_comparison")


def plot_actual_vs_predicted(predictions, best, folder):
    actual, predicted = predictions[TARGET], predictions[best]
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), layout="constrained",
                                gridspec_kw={"width_ratios": [1, 1.6]})
    axes[0].scatter(actual, predicted, s=8, alpha=0.25, color=BLUE, edgecolors="none")
    top = max(actual.max(), predicted.max())
    axes[0].plot([0, top], [0, top], color=TEXT, lw=1, ls="--")
    axes[0].annotate("perfect prediction", (top * 0.55, top * 0.6), rotation=38, fontsize=8, color=MUTED)
    axes[0].set(title="All test intervals", xlabel="Actual Wh", ylabel="Predicted Wh")

    week = predictions.set_index(TIME).iloc[: 7 * 144]
    axes[1].plot(week.index, week[TARGET], color=GRAY, lw=1.2, label="Actual")
    axes[1].plot(week.index, week[best], color=BLUE, lw=1.2, label="Predicted")
    axes[1].legend(loc="upper right", ncol=2)
    axes[1].set(title="First week of the test period", ylabel="Wh per 10 min")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    axes[1].tick_params(axis="x", rotation=30)
    figure.suptitle(f"{best}: actual versus predicted appliance energy")
    save(figure, folder, "08_actual_vs_predicted")


def plot_residuals(predictions, best, folder):
    residual = predictions[TARGET] - predictions[best]
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 3.5), layout="constrained")
    axes[0].scatter(predictions[best], residual, s=8, alpha=0.25, color=BLUE, edgecolors="none")
    axes[0].axhline(0, color=TEXT, lw=1)
    axes[0].set(title="Residual by predicted value", xlabel="Predicted Wh",
                ylabel="Actual − predicted (Wh)")
    axes[1].hist(residual, bins=80, color=BLUE, edgecolor="white", linewidth=0.4)
    axes[1].axvline(0, color=TEXT, lw=1)
    axes[1].set(title=f"Residual distribution (median {residual.median():.1f} Wh)",
                xlabel="Actual − predicted (Wh)", ylabel="Intervals")
    figure.suptitle("Errors are small for typical use and large for sudden spikes")
    save(figure, folder, "09_residuals")


def plot_feature_importance(importance, best, folder, top=15):
    ranked = importance.head(top).iloc[::-1]
    figure, axis = plt.subplots(figsize=(7.4, 4.8), layout="constrained")
    axis.barh(ranked["feature"], ranked["importance"], color=BLUE, height=0.65)
    axis.grid(axis="y", visible=False)
    axis.set(title=f"{best}: built-in feature importance (top {top})", xlabel="Share of total importance")
    save(figure, folder, "10_feature_importance")
