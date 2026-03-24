# -*- coding: utf-8 -*-
"""
Created on Sat Jan 24 11:48:27 2026

@author: Nabila
"""


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

 
meteo = pd.read_csv(r"D:\Germany MS\Thesis_MS\Tharandt\data\ICOSETC_DE-Tha_METEO_INTERIM_L2.csv")

meteo["TIMESTAMP_START"] = pd.to_datetime(
    meteo["TIMESTAMP_START"], format="%Y%m%d%H%M"
)

meteo.replace(-9999, np.nan, inplace=True)

df_day = meteo.resample("D", on="TIMESTAMP_START").mean(numeric_only=True)

 

df_day["TA"] = df_day["TA"]         
df_day["SWC"] = df_day["SWC_1"]       


df_day = df_day.loc[
    (df_day.index.year >= 2020) &
    (df_day.index.year <= 2025) &
    (df_day.index.month >= 3) &
    (df_day.index.month <= 10)
]

df_day = df_day.dropna(subset=["TA", "SWC"])


T90 = df_day["TA"].quantile(0.90)
SWC10 = df_day["SWC"].quantile(0.10)


fig, ax1 = plt.subplots(figsize=(14, 6))

 
ax1.plot(
    df_day.index,
    df_day["TA"],
    color="SteelBlue",
    linewidth=1,
    label="Air temperature (TA)"
)

ax1.axhline(
    T90,
    color="SteelBlue",
    linestyle="--",
    linewidth=1.5,
    label="90th percentile (heat threshold)"
)

ax1.set_ylabel("Air temperature (°C)", color="SteelBlue", fontweight="bold", fontsize=12)
ax1.tick_params(axis="y", labelcolor="SteelBlue")

 
ax2 = ax1.twinx()

ax2.plot(
    df_day.index,
    df_day["SWC"],
    color="DarkOrange",
    linewidth=1,
    label="Soil water content (SWC)"
)

ax2.axhline(
    SWC10,
    color="DarkOrange",
    linestyle="--",
    linewidth=1.5,
    label="10th percentile (dry threshold)"
)

ax2.set_ylabel("Soil water content (m³ m⁻³)", color="DarkOrange", fontweight="bold", fontsize=12)
ax2.tick_params(axis="y", labelcolor="DarkOrange")

 
fig.suptitle(
    "Identification of Heat and Dry Spells (Tharandt)\nMar–Oct, 2020–2025",
    fontsize=16,
    y=0.97,    
    color="MidnightBlue"
)

 
fig.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, 0.90),  
    ncol=2,
    frameon=False
)

ax1.grid(True, linestyle="--", alpha=0.5)

 
plt.tight_layout(rect=[0, 0, 1, 0.88])

plt.show()
