"""
Riverine / atmospheric heatwave identification and statistics.

This script implements the heatwave definition in Section 2.3.2 of the
manuscript: a heatwave is a period during which the daily temperature
exceeds a local, seasonally varying 90th percentile threshold for at
least five consecutive days. The threshold for each day of year is the
90th percentile computed within a centered 31-day window (15 calendar
days on either side) for each baseline year, then averaged across the
baseline period 1993-2002.

Input:  an Excel file (default "Input_Data.xlsx") with TWO columns and
        NO header row: [date, temperature]. Works for both water
        temperature and air temperature series.
Output: Result1_Heatwave_Statistics.xlsx (overview metrics, event
        details, annual statistics, DOY thresholds) and diagnostic
        figures (Result2-Result4, PNG).
"""

#%% Load packages
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
try:
    import mkl
    mkl.set_num_threads(1)
except ImportError:
    # Intel MKL is optional; NumPy works fine without it.
    pass
import warnings

warnings.filterwarnings("ignore")
file_path = os.getcwd()
print('Current working file path:', file_path)
os.chdir(file_path)

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

#%% Delete the previous Result file
for root, dirs, files in os.walk(file_path):
    for name in files:
        if name.startswith("Result"):
            os.remove(os.path.join(root, name))
            print("Delete File: " + os.path.join(root, name))

#%% Set parameters
# Heatwave parameters
PERCENTILE = 90
CLIM_WINDOW = 31          # centered 31-day window
HALF_WIN = CLIM_WINDOW // 2   # 15 calendar days on either side
MIN_CONSEC_DAYS = 5
BASE_START_YR = 1993
BASE_END_YR = 2002

# File parameters
INPUT_FILE = "Input_Data.xlsx"
OUTPUT_EXCEL = "Result1_Heatwave_Statistics.xlsx"

# Figure parameters
set_font_type = 'Times New Roman'
set_font_size = 16
set_dpi = 300
set_figure_title = "Yichang hydrometric station"  # meteorological, hydrometric

#%% Define sub-functions
def cal_doy_threshold(full_df):
    df = full_df.copy()
    df["year"] = df["date"].dt.year
    df["doy"] = df["date"].dt.dayofyear
    base_mask = (df["year"] >= BASE_START_YR) & (df["year"] <= BASE_END_YR)
    base_df = df[base_mask].dropna(subset=["temp"])

    yearly_pct_storage = {d: [] for d in range(1, 367)}

    for yr in range(BASE_START_YR, BASE_END_YR + 1):
        year_df = base_df[base_df["year"] == yr].copy()
        if len(year_df) == 0:
            continue

        for target_doy in range(1, 367):
            window_doys = []
            for offset in range(-HALF_WIN, HALF_WIN + 1):
                w_doy = target_doy + offset
                if w_doy < 1:
                    w_doy += 366
                elif w_doy > 366:
                    w_doy -= 366
                window_doys.append(w_doy)

            win_temp = year_df[year_df["doy"].isin(window_doys)]["temp"].dropna().values
            if len(win_temp) > 0:
                p90 = np.percentile(win_temp, PERCENTILE)
                yearly_pct_storage[target_doy].append(p90)

    final_doy_thresh = {}
    for doy, pct_list in yearly_pct_storage.items():
        if len(pct_list) > 0:
            final_doy_thresh[doy] = np.mean(pct_list)
        else:
            final_doy_thresh[doy] = np.nan
    return final_doy_thresh

def extract_heatwave_events(data_df, thresh_col, min_dur):
    exceed_flag = (data_df["temp"] > data_df[thresh_col]).astype(int).values
    temp_arr = data_df["temp"].values
    thresh_arr = data_df[thresh_col].values
    n = len(exceed_flag)
    heatwave_list = []
    i = 0
    while i < n:
        if exceed_flag[i] == 1:
            start_idx = i
            while i < n and exceed_flag[i] == 1:
                i += 1
            end_idx = i - 1
            duration = end_idx - start_idx + 1
            if duration >= min_dur:
                sub_t = temp_arr[start_idx:end_idx+1]
                sub_th = thresh_arr[start_idx:end_idx+1]
                single_intensity = round(np.mean(sub_t - sub_th), 2)
                subdf = data_df.iloc[start_idx:end_idx+1]
                heatwave_list.append({
                    "Start date of heatwave": subdf["date"].min(),
                    "End date of heatwave": subdf["date"].max(),
                    "Heatwave duration": duration,
                    "Average intensity of a heatwave (℃)": single_intensity,
                    "Peak temperature (℃)": round(sub_t.max(), 2),
                    "Year": subdf["date"].dt.year.iloc[0],
                    "Start DOY": subdf["date"].dt.dayofyear.iloc[0]
                })
        else:
            i += 1
    return pd.DataFrame(heatwave_list)

def main():
    raw_df = pd.read_excel(INPUT_FILE, header=None, names=["date", "temp"])
    raw_df["date"] = pd.to_datetime(raw_df["date"])
    raw_df = raw_df.sort_values("date").reset_index(drop=True)
    raw_df = raw_df.dropna(subset=["temp"])
    raw_df["doy"] = raw_df["date"].dt.dayofyear
    print(f"Length of time series: {len(raw_df)}")
    print(f"Data start and end dates: {raw_df['date'].min().date()} ~ {raw_df['date'].max().date()}")
    print(f"Historical baseline period: {BASE_START_YR}–{BASE_END_YR}")

    doy_thresh = cal_doy_threshold(raw_df)
    raw_df["Threshold for each DOY"] = raw_df["doy"].map(doy_thresh)
    raw_df["Whether exceed DOY threshold"] = raw_df["temp"] > raw_df["Threshold for each DOY"]

    hw_detail_df = extract_heatwave_events(raw_df, "Threshold for each DOY", MIN_CONSEC_DAYS)
    total_hw_num = len(hw_detail_df)
    print(f"Total number of heatwave events: {total_hw_num}")

    if total_hw_num > 0:
        total_hw_days = hw_detail_df["Heatwave duration"].sum()
        avg_dur = round(hw_detail_df["Heatwave duration"].mean(), 2)
        max_dur = hw_detail_df["Heatwave duration"].max()
        avg_all_int = round(hw_detail_df["Average intensity of a heatwave (℃)"].mean(), 2)
        max_single_int = hw_detail_df["Average intensity of a heatwave (℃)"].max()
    else:
        total_hw_days = avg_dur = max_dur = avg_all_int = max_single_int = 0

    summary_df = pd.DataFrame({
        "Statistical metrics": [
            "Total number of heatwaves",
            "Cumulative number of days with heatwaves",
            "Average duration of heatwaves",
            "Maximum duration of heatwaves",
            "Average intensity of heatwaves (℃)",
            "Maximum intensity of heatwaves (℃)"
            ],
        "Values": [total_hw_num, total_hw_days, avg_dur, max_dur, avg_all_int, max_single_int]
    })

    if total_hw_num > 0:
        annual_df = hw_detail_df.groupby("Year").agg(
            freq=("Heatwave duration", "count"),
            total_days=("Heatwave duration", "sum"),
            avg_dur=("Heatwave duration", "mean"),
            avg_int=("Average intensity of a heatwave (℃)", "mean"),
            max_int=("Average intensity of a heatwave (℃)", "max")
        ).round(2).reset_index()

        annual_df = annual_df.rename(columns={
            "freq": "Annual heatwave frequency",
            "total_days": "Annual total days of heatwave",
            "avg_dur": "Annual average heatwave duration",
            "avg_int": "Annual average heatwave intensity",
            "max_int": "Annual maximum heatwave intensity"})

        # Keep years without any heatwave: frequency/total days = 0,
        # duration/intensity are undefined and stay NaN.
        all_years = np.arange(int(raw_df["date"].dt.year.min()),
                              int(raw_df["date"].dt.year.max()) + 1)
        annual_df = (annual_df.set_index("Year")
                     .reindex(all_years)
                     .rename_axis("Year").reset_index())
        annual_df["Annual heatwave frequency"] = (
            annual_df["Annual heatwave frequency"].fillna(0).astype(int))
        annual_df["Annual total days of heatwave"] = (
            annual_df["Annual total days of heatwave"].fillna(0).astype(int))
    else:
        annual_df = pd.DataFrame(columns=[
            "Year",
            "Annual heatwave frequency",
            "Annual total days of heatwave",
            "Annual average heatwave duration",
            "Annual average heatwave intensity",
            "Annual maximum heatwave intensity"])

    # DOY-specific P90 threshold: one value for each day of year (1-366),
    # for later reuse in identifying heatwaves on other series.
    threshold_df = pd.DataFrame({
        "DOY": list(range(1, 367)),
        "P90 threshold (℃)": [round(doy_thresh[d], 4) for d in range(1, 367)]
    })

    with pd.ExcelWriter(OUTPUT_EXCEL, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Overview metrics", index=False)
        hw_detail_df.to_excel(writer, sheet_name="Heatwave details", index=False)
        annual_df.to_excel(writer, sheet_name="Annual heatwave statistics", index=False)
        threshold_df.to_excel(writer, sheet_name="DOY threshold", index=False)
    print(f"Export results to Excel: {OUTPUT_EXCEL}")

    # Figure 1: Temperature + DOY threshold + heatwave marker
    plt.rcParams['font.family'] = set_font_type
    plt.rcParams['font.size'] = set_font_size
    fig1, ax1 = plt.subplots(figsize=(16, 6))
    ax1.plot(raw_df["date"], raw_df["temp"],
             c="#b58900", lw=0.8, label="Daily temperature")
    ax1.plot(raw_df["date"], raw_df["Threshold for each DOY"],
             c="red", ls="--", lw=1.4, label="Heatwave threshold")

    for _, row in hw_detail_df.iterrows():
        ax1.axvspan(row["Start date of heatwave"], row["End date of heatwave"],
                    alpha=0.25, color="orange")

    heatwave_patch = Patch(color="orange", alpha=0.25, label="Heatwave marker")
    handles, labels = ax1.get_legend_handles_labels()
    handles.append(heatwave_patch)
    labels.append("Heatwave marker")
    ax1.legend(handles=handles, labels=labels, loc="upper left")

    ax1.set_title(set_figure_title, fontsize=set_font_size)
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Temperature (℃)")
    plt.tight_layout()
    plt.savefig("Result2_Temperature_DOY Threshold_Heatwave marker.png",
                dpi=set_dpi)
    plt.close()

    # Figure 2: Annual heatwave frequency and duration
    if total_hw_num > 0:
        plt.rcParams['font.family'] = set_font_type
        plt.rcParams['font.size'] = set_font_size
        fig2, ax2 = plt.subplots(figsize=(14, 6))
        bar = ax2.bar(annual_df["Year"], annual_df["Annual heatwave frequency"],
                      color="#ee7733", alpha=0.8, label="Annual heatwave frequency")
        ax2.set_xlabel("Year")
        ax2.set_ylabel("Heatwave frequency")
        ax2.tick_params(axis="y")
        ax2.set_xticks([y for y in annual_df["Year"] if y % 5 == 0])
        ax2_twin = ax2.twinx()
        ax2_twin.plot(annual_df["Year"], annual_df["Annual average heatwave intensity"],
                      c="#aa1111", marker="o", lw=2, label="Annual average heatwave intensity")
        ax2_twin.set_ylabel("Average heatwave intensity (℃)")
        ax2_twin.tick_params(axis="y")

        handles_1, labels_1 = ax2.get_legend_handles_labels()
        handles_2, labels_2 = ax2_twin.get_legend_handles_labels()
        all_handles = handles_1 + handles_2
        all_labels = labels_1 + labels_2
        ax2.legend(all_handles, all_labels, loc="upper left", bbox_to_anchor=(0, 0.98))
        ax2.set_title(set_figure_title, fontsize=set_font_size)
        plt.tight_layout()
        plt.savefig("Result3_Annual heatwave frequency & intensity.png",
                    dpi=set_dpi)
        plt.close()

    # Figure 3: Distribution of heatwave duration
    if total_hw_num > 0:
        plt.rcParams['font.family'] = set_font_type
        plt.rcParams['font.size'] = set_font_size
        fig3, ax3 = plt.subplots(figsize=(10, 6))
        bins_range = range(MIN_CONSEC_DAYS,
                           int(hw_detail_df["Heatwave duration"].max()) + 2)
        ax3.hist(hw_detail_df["Heatwave duration"],
                 bins=bins_range,
                 color="#ddaa33",
                 edgecolor="white")

        ax3.set_title(set_figure_title, fontsize=set_font_size)
        ax3.set_xlabel("Heatwave duration (days)")
        ax3.set_ylabel("Number of heatwave events")
        plt.tight_layout()
        plt.savefig("Result4_Heatwave_duration_distribution.png",
                    dpi=set_dpi)
        plt.close()

    print("\n======= Program ran successfully! =======")

if __name__ == "__main__":
    main()
