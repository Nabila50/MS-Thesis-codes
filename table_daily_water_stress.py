# -*- coding: utf-8 -*-
"""
Created on Mon Mar 23 15:42:09 2026

@author: Nabila
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


flux = pd.read_csv(r"D:\Germany MS\Thesis_MS\ICOSETC_DE-Gri_FLUXES_L2.csv")
meteo = pd.read_csv(r"D:\Germany MS\Thesis_MS\ICOSETC_DE-Gri_METEO_L2.csv")


flux["TIMESTAMP_START"] = pd.to_datetime(
    flux["TIMESTAMP_START"].astype(str),
    format="%Y%m%d%H%M",
    errors="coerce"
)

meteo["TIMESTAMP_START"] = pd.to_datetime(
    meteo["TIMESTAMP_START"].astype(str),
    format="%Y%m%d%H%M",
    errors="coerce"
)

flux = flux.dropna(subset=["TIMESTAMP_START"])
meteo = meteo.dropna(subset=["TIMESTAMP_START"])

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

df_day["PET_mm_day"] = df_day["PET_mm_day"].clip(lower=0)

df_day["SWC"] = df_day["SWC_1"]


df_day = df_day.loc[
    (df_day.index.year >= 2020) &
    (df_day.index.year <= 2025) &
    (df_day.index.month >= 3) &
    (df_day.index.month <= 10)
]


# WATER STRESS

df_day["PET_minus_AET"] = (
    df_day["PET_mm_day"] - df_day["AET_mm_day"]
)

df_day = df_day.dropna(
    subset=["TA", "SWC", "PET_minus_AET"]
)


# HEAT & DRY SPELLS

T90 = df_day["TA"].quantile(0.90)
SWC10 = df_day["SWC"].quantile(0.10)

df_day["heat_spell"] = df_day["TA"] > T90
df_day["dry_spell"] = df_day["SWC"] < SWC10


# TABLE

summary = df_day.copy()

summary["Year"] = summary.index.year
summary["Month"] = summary.index.month

table = summary.groupby("Year").agg(
    Mean_PET_AET=("PET_minus_AET", "mean"),
    Max_PET_AET=("PET_minus_AET", "max"),
    Min_PET_AET=("PET_minus_AET", "min"),
    Heat_Spell_Days=("heat_spell", "sum"),
    Dry_Spell_Days=("dry_spell", "sum"),
    Mean_Temperature=("TA", "mean"),
    Mean_Soil_Moisture=("SWC", "mean")
)

print("\nGrillenburg Water Stress Summary Table\n")
print(table.round(2))


table.to_excel(
    r"D:\Germany MS\Thesis_MS\Grillenburg\script\Grillenburg_Water_Stress_Table.xlsx"
)


# PLOT

plt.figure(figsize=(14,6))

plt.plot(
    df_day.index,
    df_day["PET_minus_AET"],
    color="#FFD700",
    linewidth=1,
    label="PET − AET"
)

# Heat spells
plt.scatter(
    df_day.index[df_day["heat_spell"]],
    df_day.loc[df_day["heat_spell"], "PET_minus_AET"],
    color="red",
    s=15,
    label="Heat spells"
)

# Dry spells
plt.scatter(
    df_day.index[df_day["dry_spell"]],
    df_day.loc[df_day["dry_spell"], "PET_minus_AET"],
    color="lime",
    s=15,
    label="Dry spells"
)

plt.axhline(0, color="gray", linestyle="--")

plt.xlabel(
    "Months (Mar–Oct)",
    fontsize=12,
    fontweight="bold",
    color="#C71585"
)

plt.ylabel(
    "PET − AET (mm day⁻¹)",
    fontsize=12,
    fontweight="bold",
    color="#C71585"
)

plt.title(
    "Daily Water Stress (PET − AET)\nGrillenburg (2020–2025)",
    fontsize=15,
    fontweight="bold",
    color="#C71585"
)

plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()