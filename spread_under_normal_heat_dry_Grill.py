# -*- coding: utf-8 -*-
"""
@author: Nabila
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

flux = pd.read_csv(r"D:\Germany MS\Thesis_MS\ICOSETC_DE-Gri_FLUXES_L2.csv")
meteo = pd.read_csv(r"D:\Germany MS\Thesis_MS\ICOSETC_DE-Gri_METEO_L2.csv")

flux["TIMESTAMP_START"] = pd.to_datetime(flux["TIMESTAMP_START"], format="%Y%m%d%H%M")
meteo["TIMESTAMP_START"] = pd.to_datetime(meteo["TIMESTAMP_START"], format="%Y%m%d%H%M")

df = pd.merge_asof(
    flux.sort_values("TIMESTAMP_START"),
    meteo.sort_values("TIMESTAMP_START"),
    on="TIMESTAMP_START"
)

df.replace(-9999, np.nan, inplace=True)

# Actual ET 

LAMBDA = 2.45e6
df["AET_mm_h"] = (df["LE"] / LAMBDA) * 3600



df_day = df.resample("D", on="TIMESTAMP_START").mean(numeric_only=True)
df_day["AET_mm_day"] = df.resample("D", on="TIMESTAMP_START")["AET_mm_h"].sum()


# PET (Penman–Monteith)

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


# Soil moisture

if "SWC_1" not in df_day.columns:
    raise ValueError("SWC_1 not found in dataset")

df_day["SWC"] = df_day["SWC_1"]



df_day = df_day.loc[
    (df_day.index.year >= 2020) &
    (df_day.index.year <= 2025) &
    (df_day.index.month >= 3) &
    (df_day.index.month <= 10)
]


df_day["PET_minus_AET"] = df_day["PET_mm_day"] - df_day["AET_mm_day"]

# Drop missing values
df_day = df_day.dropna(subset=["TA", "SWC", "PET_minus_AET"])



T90 = df_day["TA"].quantile(0.90)
SWC10 = df_day["SWC"].quantile(0.10)

df_day["heat_spell"] = df_day["TA"] > T90
df_day["dry_spell"] = df_day["SWC"] < SWC10


spread_normal = df_day.loc[
    (~df_day["heat_spell"]) & (~df_day["dry_spell"]),
    "PET_minus_AET"
]

spread_heat = df_day.loc[
    df_day["heat_spell"],
    "PET_minus_AET"
]

spread_dry = df_day.loc[
    df_day["dry_spell"],
    "PET_minus_AET"
]

print("Counts:")
print("Normal:", spread_normal.count())
print("Heat:", spread_heat.count())
print("Dry:", spread_dry.count())


# Boxplot

plt.figure(figsize=(9, 5))

box = plt.boxplot(
    [spread_normal, spread_heat, spread_dry],
    labels=["Normal", "Heat spells", "Dry spells"],
    patch_artist=True,
    showmeans=True,
    meanprops=dict(marker='o', markerfacecolor='black', markeredgecolor='black', markersize=7),
    flierprops=dict(marker='x', markerfacecolor='red', markersize=6, alpha=0.7),
    medianprops=dict(color='black', linewidth=1.5)
)


colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(box["boxes"])))
for patch, color in zip(box["boxes"], colors):
    patch.set_facecolor(color)


plt.ylabel("PET − AET (mm day⁻¹)", fontsize=13, fontweight="bold", color="#2c3e50")
plt.xlabel("Environmental Condition", fontsize=13, fontweight="bold", color="#2c3e50")
plt.title("Water Stress Response under Normal, Heat & Dry Conditions (Grillenburg)\n(Mar–Oct, 2020–2025)",
          fontsize=14, fontweight="bold", color="teal")


plt.grid(True, axis="y", linestyle="--", alpha=0.5)


from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker='o', color='w', label='Mean',
           markerfacecolor='black', markersize=7),
    Line2D([0], [0], color='black', lw=1.5, label='Median'),
    Line2D([0], [0], marker='x', color='w', label='Outliers',
           markerfacecolor='red', markersize=7)
]
plt.legend(handles=legend_elements, loc="upper right", frameon=False)

plt.tight_layout()
plt.show()