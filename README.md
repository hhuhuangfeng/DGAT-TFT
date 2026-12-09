# DGAT-TFT: A Graph-Based Deep Learning Model for Simulating Water Temperature in Reservoir-Regulated Rivers

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24995869.svg)](https://doi.org/10.5281/zenodo.24995869)

This repository provides the official implementation of the **DGAT-TFT** water temperature model described in:

> Huang, F., Li, Q., Li, Y., Zhi, W., Gao, C., Qian, B., Ochoa, C.G. *Reservoir regulation redistributes riverine heatwaves from summer to the cold season: A counterfactual analysis of the Three Gorges Reservoir using a graph-based deep learning model.* (submitted to Journal of Hydrology)

## Model overview

DGAT-TFT couples **dual Graph Attention Network (GAT) encoders** with a **Temporal Fusion Transformer (TFT)**:

- **GAT-Q encoder** learns time-varying hydrological connectivity from upstream to downstream over an explicit directed river-network graph, pre-trained to reproduce downstream discharge.
- **GAT-T encoder** learns time-varying thermal connectivity, pre-trained to reproduce downstream water temperature.
- Physical consistency constraints on the pre-impoundment period ensure that the learned edge attention coefficients are physically interpretable (stronger connectivity in the flood season; positive correlation between hydrological and thermal connectivity).
- The **TFT module** combines variable selection networks, gated residual units, and interpretable multi-head temporal attention, and outputs quantile estimates (0.025, 0.5, 0.975) of daily downstream water temperature.
- Composite MSE + pinball loss, encoder-noise injection, variable-selection regularization, and attention monotonicity regularization improve robustness under iterative rolling simulation.

The model supports **counterfactual scenario simulation**: replacing the observed reservoir water level with a constant no-regulation level while keeping meteorological and upstream forcing identical, thereby isolating the marginal effect of reservoir regulation on downstream water temperature and riverine heatwaves.

## Repository contents

| File | Description |
| --- | --- |
| `DGAT_TFT_model.py` | Complete pipeline: data preprocessing, GAT pre-training with physical consistency constraints, two-stage grid search, TFT training, evaluation (one-step and iterative rolling), ablation-ready structure, interpretability export, and counterfactual scenario simulation |
| `heatwave_analysis.py` | Heatwave identification and statistics following the definition in Section 2.3.2 of the manuscript (seasonally varying 90th percentile threshold from a centered 31-day window averaged over the 1993–2002 baseline; events are exceedances lasting at least five consecutive days). Reports event frequency, total days, duration, and intensity |
| `ablation_gat_only.py` | Ablation baseline (Section 2.3.1): dual GAT encoder with a feed-forward head, no TFT |
| `ablation_tft_only.py` | Ablation baseline (Section 2.3.1): TFT only, no dual GAT spatial encoder |
| `ablation_embedding_only.py` | Ablation baseline (Section 2.3.1): GAT embeddings as the only TFT inputs, raw forcing channels removed |
| `ablation_mlp.py` | Ablation baseline (Section 2.3.1): plain feed-forward network on a lagged window, no graph and no temporal attention |
| `make_demo_data.py` | Generates a **synthetic** demonstration dataset (`Input_Data.xlsx`) so the pipeline can be verified end to end |
| `requirements.txt` | Python dependencies |
| `LICENSE` | MIT License |

## Quick start

```bash
# 1. Create an environment (Python 3.10+ recommended) and install dependencies
pip install -r requirements.txt

# 2. Generate the synthetic demonstration dataset
python make_demo_data.py

# 3. Run the full pipeline
python DGAT_TFT_model.py
```

All outputs (scaler parameters, grid search results, best hyperparameters, training history, evaluation metrics, edge attention coefficients, TFT variable importance, and scenario comparisons) are written to `Results_DGAT_TFT/`.

**Tips:** set `MAX_EPOCHS = 50` and `DO_GRID_SEARCH = False` at the top of `DGAT_TFT_model.py` for a quick test run.

## Heatwave analysis

`heatwave_analysis.py` takes a two-column Excel file without a header row (`date`, `temperature`) and identifies heatwave events on either water temperature or air temperature series:

```bash
python heatwave_analysis.py
```

It writes `Result1_Heatwave_Statistics.xlsx` (overview metrics, event details, annual statistics, and the day-of-year thresholds) plus diagnostic figures. In the manuscript, this script was applied to the observed and simulated water temperature series exported by `DGAT_TFT_model.py` (for example `scenario_simulation_comparison.xlsx`) and to the observed air temperature series.

## Input data requirements

The model reads a single Excel file `Input_Data.xlsx` with daily records and the following columns:

| Column | Unit | Description |
| --- | --- | --- |
| `Date` | – | Calendar date (daily) |
| `Air temperature` | °C | Near-reservoir daily mean air temperature |
| `Reservoir water level` | m | Daily reservoir water level |
| `Reservoir water level change` | m/day | Daily change of reservoir water level |
| `Upstream  discharge` | m³/s | Daily discharge at the upstream boundary station (note: double space in the column name, kept for backward compatibility) |
| `Upstream water temperature` | °C | Daily water temperature at the upstream boundary station |
| `Downstream discharge` | m³/s | Daily discharge at the downstream target station |
| `Downstream water temperature` | °C | Daily water temperature at the downstream target station (simulation target) |

The default temporal split is training 1993–2019, validation 2020–2022, and test 2023–2025, as in the manuscript; adjust the year bounds in Section 1 of `DGAT_TFT_model.py` for other datasets.

## Data availability

The meteorological data used in the manuscript are available from the Global Surface Summary of the Day (GSOD) produced by NOAA NCEI. The hydrological data are subject to national data-sharing regulations and are available from the Hydrology Bureau of the Yangtze River Water Resources Commission upon reasonable request and with permission of the data providers. The synthetic dataset generated by `make_demo_data.py` is for code verification only and is not real observation data.

## Citation

If you use this code, please cite:

```bibtex
@software{huang_dgat_tft_2026,
  author  = {Huang, Feng and Li, Qiongfang and Li, Yiping and Zhi, Wei and Gao, Cheng and Qian, Bao and Ochoa, Carlos G.},
  title   = {DGAT-TFT: A graph-based deep learning model for simulating water temperature in reservoir-regulated rivers},
  year    = {2026},
  publisher = {Zenodo},
  doi     = {10.5281/zenodo.24995869},
  url     = {https://doi.org/10.5281/zenodo.24995869}
}
```

## License

This project is released under the MIT License (see `LICENSE`).

## Contact

Feng Huang, College of Hydrology and Water Resources, Hohai University, Nanjing, China. Email: huangfeng1987@hhu.edu.cn
