# -*- coding: utf-8 -*-
"""
@author: Nabila
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

flux = pd.read_csv(r"D:\Germany MS\Thesis_MS\ICOSETC_DE-Gri_FLUXES_L2.csv")
meteo = pd.read_csv(r"D:\Germany MS\Thesis_MS\ICOSETC_DE-Gri_METEO_L2.csv")

flux["TIMESTAMP_START"] = pd.to_datetime(
    flux["TIMESTAMP_START"], format="%Y%m%d%H%M"
)

meteo["TIMESTAMP_START"] = pd.to_datetime(
    meteo["TIMESTAMP_START"], format="%Y%m%d%H%M"
)


df = pd.merge_asof(
    flux.sort_values("TIMESTAMP_START"),
    meteo.sort_values("TIMESTAMP_START"),
    on="TIMESTAMP_START"
)

df.replace(-9999, np.nan, inplace=True)

LAMBDA = 2.45e6  

df["AET_mm_h"] = (df["LE"] / LAMBDA) * 3600


df_day = df.resample("D", on="TIMESTAMP_START").mean(numeric_only=True)

df_day["AET_mm_day"] = df.resample(
    "D", on="TIMESTAMP_START"
)["AET_mm_h"].sum()


T = df_day["TA"]
RH = df_day["RH"]
u2 = df_day["WS"]

Rn = df_day["SW_IN"] * 0.0864
G = 0
gamma = 0.066

es = 0.6108 * np.exp((17.27 * T) / (T + 237.3))
ea = es * RH / 100
VPD = es - ea

Delta = 4098 * es / ((T + 237.3) ** 2)

df_day["PET_mm_day"] = (
    (0.408 * Delta * (Rn - G)
     + gamma * (900 / (T + 273)) * u2 * VPD)
    /
    (Delta + gamma * (1 + 0.34 * u2))
)

df_day["SWC"] = df_day["SWC_1"]


df_day = df_day.loc[
    (df_day.index.year >= 2020) &
    (df_day.index.year <= 2025) &
    (df_day.index.month >= 3) &
    (df_day.index.month <= 10)
]


df_day["PET_minus_AET"] = (
    df_day["PET_mm_day"] - df_day["AET_mm_day"]
)

df_day = df_day.dropna(
    subset=["TA", "SWC", "PET_minus_AET"]
)

T90 = df_day["TA"].quantile(0.90)
SWC10 = df_day["SWC"].quantile(0.10)

df_day["heat_spell"] = df_day["TA"] > T90
df_day["dry_spell"] = df_day["SWC"] < SWC10


df_month = df_day.resample("M").mean(numeric_only=True)

heat_month = df_day[df_day["heat_spell"]].resample("M").size()
dry_month = df_day[df_day["dry_spell"]].resample("M").size()


# BAR PLOT

plt.figure(figsize=(14,6))


year_colors = {
    2020: "#ff9999",
    2021: "#66b3ff",
    2022: "#99ff99",
    2023: "#ffcc99",
    2024: "#c2c2f0",
    2025: "#ffb3e6"
}

colors = [year_colors[d.year] for d in df_month.index]


plt.bar(
    df_month.index,
    df_month["PET_minus_AET"],
    color=colors,
    edgecolor="black",
    width=20
)


plt.scatter(
    heat_month.index,
    df_month.loc[heat_month.index, "PET_minus_AET"],
    color="red",
    s=60,
    label="Heat stress months"
)


plt.scatter(
    dry_month.index,
    df_month.loc[dry_month.index, "PET_minus_AET"],
    color="lime",
    s=60,
    label="Dry stress months"
)


plt.axhline(0, color="gray", linestyle="--")

year_legend = [
    Patch(facecolor=year_colors[y], label=str(y))
    for y in year_colors
]

plt.legend(
    handles=year_legend,
    title="Year",
    loc="upper left"
)


plt.title(
    "Monthly Water Stress (PET − AET)\nGrillenburg (March–October 2020–2025)",
    fontsize=15,
    fontweight="bold",
    color="#C71585"
)

plt.xlabel(
    "Month",
    fontsize=12,
    fontweight="bold",
    color="#C71585"
)

plt.ylabel(
    "Monthly PET − AET (mm day⁻¹)",
    fontsize=12,
    fontweight="bold",
    color="#C71585"
)

plt.xticks(rotation=45, color="#C71585")
plt.yticks(color="#C71585")

plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()