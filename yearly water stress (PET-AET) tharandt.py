# -*- coding: utf-8 -*-
"""
Created on Wed Mar 18 09:06:17 2026

@author: Nabila
"""


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

 
flux = pd.read_csv(r"D:\Germany MS\Thesis_MS\Tharandt\data\ICOSETC_DE-Tha_FLUXES_INTERIM_L2\ICOSETC_DE-Tha_FLUXES_INTERIM_L2\ICOSETC_DE-Tha_FLUXES_INTERIM_L2.csv")
meteo = pd.read_csv(r"D:\Germany MS\Thesis_MS\Tharandt\data\ICOSETC_DE-Tha_METEO_INTERIM_L2\ICOSETC_DE-Tha_METEO_INTERIM_L2\ICOSETC_DE-Tha_METEO_INTERIM_L2.csv")

flux["TIMESTAMP_START"] = pd.to_datetime(flux["TIMESTAMP_START"], format="%Y%m%d%H%M")
meteo["TIMESTAMP_START"] = pd.to_datetime(meteo["TIMESTAMP_START"], format="%Y%m%d%H%M")

df = pd.merge_asof(
    flux.sort_values("TIMESTAMP_START"),
    meteo.sort_values("TIMESTAMP_START"),
    on="TIMESTAMP_START"
)

df.replace(-9999, np.nan, inplace=True)
 
LAMBDA = 2.45e6
df["AET_mm_h"] = (df["LE"] / LAMBDA) * 3600

 
df_day = df.resample("D", on="TIMESTAMP_START").mean(numeric_only=True)
df_day["AET_mm_day"] = df.resample("D", on="TIMESTAMP_START")["AET_mm_h"].sum()

 
T = df_day["TA"]
RH = df_day["RH"]
if "WS" in df_day.columns:
    u2 = df_day["WS"]
else:
    print("⚠️ WARNING: 'WS' not found → using default wind speed = 2 m/s")
    u2 = 2 
Rn = df_day["SW_IN"] * 0.0864

gamma = 0.066
es = 0.6108 * np.exp((17.27 * T) / (T + 237.3))
ea = es * RH / 100
VPD = es - ea
Delta = 4098 * es / ((T + 237.3) ** 2)

df_day["PET_mm_day"] = (
    (0.408 * Delta * Rn
     + gamma * (900 / (T + 273)) * u2 * VPD)
    /
    (Delta + gamma * (1 + 0.34 * u2))
)

 
df_day["PET_minus_AET"] = df_day["PET_mm_day"] - df_day["AET_mm_day"]
 
df_day = df_day.loc[
    (df_day.index.year >= 2020) &
    (df_day.index.year <= 2025) &
    (df_day.index.month >= 3) &
    (df_day.index.month <= 10)
]

df_day = df_day.dropna(subset=["PET_minus_AET"])

 
df_day["Year"] = df_day.index.year

y_min = 0
y_max = 10
 
plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df_day,
    x="Year",
    y="PET_minus_AET",
    palette="Set2"
)

plt.axhline(0, color="black", linestyle="--", linewidth=1)

plt.xlabel("Year (Mar–Oct)", fontsize=13, fontweight="bold", color= "#50394c")
plt.ylabel("PET − AET (mm day⁻¹)", fontsize=13, fontweight="bold", color= "#50394c")
plt.ylim(y_min, y_max)

plt.title(
    "Yearly Distribution of Water Stress (PET − AET)\nTharandt (2020–2025)",
    fontsize=16,
    fontweight="bold",
    color= "#50394c"
)

plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()