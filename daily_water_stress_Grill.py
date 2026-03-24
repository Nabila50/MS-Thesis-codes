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

 

LAMBDA = 2.45e6
df["AET_mm_h"] = (df["LE"] / LAMBDA) * 3600

 

df_day = df.resample("D", on="TIMESTAMP_START").mean(numeric_only=True)
df_day["AET_mm_day"] = df.resample("D", on="TIMESTAMP_START")["AET_mm_h"].sum()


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


df_day["PET_minus_AET"] = df_day["PET_mm_day"] - df_day["AET_mm_day"]
df_day = df_day.dropna(subset=["TA", "SWC", "PET_minus_AET"])

y_min = -6
y_max = 10
 

T90 = df_day["TA"].quantile(0.90)
SWC10 = df_day["SWC"].quantile(0.10)

df_day["heat_spell"] = df_day["TA"] > T90
df_day["dry_spell"] = df_day["SWC"] < SWC10

 

plt.figure(figsize=(14, 6))

 
plt.plot(
    df_day.index,
    df_day["PET_minus_AET"],
    color="#FFD700",
    linewidth=1,
    label="PET − AET"
)


plt.scatter(
    df_day.index[df_day["heat_spell"]],
    df_day.loc[df_day["heat_spell"], "PET_minus_AET"],
    color="red",
    s=15,
    label="Heat spells (TA > 90th pct.)"
)


plt.scatter(
    df_day.index[df_day["dry_spell"]],
    df_day.loc[df_day["dry_spell"], "PET_minus_AET"],
    color="Lime",
    s=15,
    label="Dry spells (SWC < 10th pct.)"
)

plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
plt.xticks(color="#C71585")
plt.yticks(color="#C71585")
plt.xlabel("Months (Mar–Oct)",color="#C71585", fontsize= 12, fontweight="bold")
plt.ylabel("PET − AET (mm day⁻¹)",color="#C71585", fontsize= 12, fontweight="bold")
plt.ylim(y_min, y_max)
plt.title("Daily Water Stress (PET − AET)\nGrillenburg (2020–2025)" ,color="#C71585", fontsize=15, fontweight="bold")

plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
