"""
Generate a SYNTHETIC demonstration dataset for the DGAT-TFT model.

This script creates an `Input_Data.xlsx` file with the same column
structure as the real dataset used in the manuscript, populated with
synthetic data that mimic the seasonal behavior of a large
reservoir-regulated river. The synthetic data allow users to verify
that the code runs end to end.

The synthetic data are NOT real observations and must NOT be used for
any scientific analysis or conclusion. The real hydrological data are
subject to national data-sharing regulations and are available from
the data providers upon reasonable request (see README.md).
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

dates = pd.date_range("1993-01-01", "2025-08-24", freq="D")
n = len(dates)
doy = dates.dayofyear.to_numpy()
frac = 2.0 * np.pi * doy / 365.25

# Synthetic near-reservoir air temperature (degC): seasonal cycle + noise
air_temperature = 17.0 + 10.0 * np.sin(frac - 2.1) + rng.normal(0, 2.0, n)

# Synthetic reservoir water level (m): drawdown in flood season, refill afterwards
reservoir_water_level = 160.0 - 15.0 * np.sin(frac - 2.4) + rng.normal(0, 0.5, n)
water_level_change = np.gradient(reservoir_water_level)

# Synthetic upstream discharge (m3/s): monsoon peak in July
upstream_discharge = (
    14000.0 + 16000.0 * np.sin(frac - 1.2) + rng.normal(0, 1500.0, n)
).clip(3000.0)

# Synthetic upstream water temperature (degC): follows air temperature with inertia
upstream_water_temp = 16.5 + 8.5 * np.sin(frac - 2.6) + rng.normal(0, 0.6, n)

# Synthetic downstream discharge (m3/s): regulated, damped seasonality
downstream_discharge = (
    14000.0 + 10000.0 * np.sin(frac - 1.5) + rng.normal(0, 1200.0, n)
).clip(4000.0)

# Synthetic downstream water temperature (degC): damped and lagged versus upstream
downstream_water_temp = (
    17.5 + 6.5 * np.sin(frac - 3.0) + rng.normal(0, 0.5, n)
)

demo = pd.DataFrame({
    "Date": dates,
    "Air temperature": np.round(air_temperature, 2),
    "Reservoir water level": np.round(reservoir_water_level, 2),
    "Reservoir water level change": np.round(water_level_change, 3),
    "Upstream  discharge": np.round(upstream_discharge, 1),
    "Upstream water temperature": np.round(upstream_water_temp, 2),
    "Downstream discharge": np.round(downstream_discharge, 1),
    "Downstream water temperature": np.round(downstream_water_temp, 2),
})

demo.to_excel("Input_Data.xlsx", index=False)
print(f"Synthetic demo dataset written to Input_Data.xlsx ({n} rows).")
print("NOTE: synthetic data for code verification only, not real observations.")
