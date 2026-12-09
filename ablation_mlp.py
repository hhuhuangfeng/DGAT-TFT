# -*- coding: utf-8 -*-
"""
================================================================================
Ablation Study: MLP baseline (no graph, no temporal attention)
================================================================================
This is one of the ablation models for the DGAT-TFT paper. It removes BOTH the
dual GAT spatial encoder and the Temporal Fusion Transformer, and replaces them
with a plain feed-forward network on a lagged window.

Input design (kept identical in information content to the TFT-based models):
  * Encoder window of length seq_len: for each lagged day, the 7 known forcing
    variables plus the observed downstream water temperature history.
  * Decoder step: the 7 known forcing variables at the prediction day.
  * Flattened into one vector: dim = seq_len * (7 + 1) + 7 = 8 * seq_len + 7.
  * Output: three quantiles (0.025, 0.5, 0.975), same MSE + pinball loss as the
    full DGAT-TFT model.

Training protocol is aligned with the full DGAT-TFT model:
  * identical 1993-2019 / 2020-2022 / 2023-2025 split and training-only scaler;
  * Gaussian noise (std = ENCODER_NOISE_STD) injected into the target-history
    positions of every training batch;
  * Adam + ReduceLROnPlateau + early stopping (patience 20) + grad clip 0.1;
  * hyper-parameter search on the validation period, selected by maximum KGE
    (reported to 6 decimals);
  * one-step and independent iterative rolling simulations for the three
    periods. NO long-term scenario simulation in the ablation experiments.
================================================================================
"""

#%% ===================== Load packages =====================
import os
import shutil
import itertools
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from prettytable import PrettyTable

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False

#%% ================== Training Configuration ==================
# Set to a small number (e.g. 3) for a quick smoke test; set to 1000 for the
# formal experiment so early stopping decides the actual number of epochs.
MAX_EPOCHS = 1000

#%% ===================== Grid Search Config =====================
# True : run the two-stage hyper-parameter search.
# False: use DEFAULT_PARAMS directly.
DO_GRID_SEARCH = True

# Stage-1 core grid: lag length x hidden width x learning rate (3*3*3 = 27).
CORE_GRID = {
    'seq_len': [15, 30, 60],
    'hidden': [32, 64, 128],
    'learning_rate': [2e-4, 5e-4, 1e-3],
}
# Stage-2 fine grid (core params fixed): depth x dropout x batch size (3*3*3=27).
FINE_GRID = {
    'n_layers': [1, 2, 3],
    'dropout': [0.05, 0.1, 0.2],
    'batch_size': [32, 64, 128],
}
# Used when DO_GRID_SEARCH = False.
DEFAULT_PARAMS = {
    'seq_len': 30, 'hidden': 64, 'n_layers': 2, 'dropout': 0.1,
    'learning_rate': 5e-4, 'batch_size': 64, 'max_epochs': MAX_EPOCHS,
}

#%% ===================== 0. Hyperparameters & Paths =====================
SEED = 42
DATA_PATH = "Input_Data.xlsx"
OUTPUT_DIR = "Results_MLP_Ablation"

ENCODER_NOISE_STD = 0.05      # Gaussian noise std on target history (standardized)
GRAD_CLIP = 0.1               # gradient clipping threshold
ES_PATIENCE = 20              # early stopping patience (epochs)
ES_MIN_DELTA = 1e-5           # minimum validation-loss improvement
LR_SCHED_PATIENCE = 4         # ReduceLROnPlateau patience
LR_SCHED_FACTOR = 0.5
QUANTILES = (0.025, 0.5, 0.975)
N_KNOWN = 7                   # number of known forcing variables

if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

set_seed(SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")

#%% ===================== 1. Data Loading & Preprocessing =====================
df = pd.read_excel(DATA_PATH)
df = df.rename(columns={
    'Date': 'date',
    'Air temperature': 'air_temperature',
    'Reservoir water level': 'reservoir_water_level',
    'Reservoir water level change': 'water_level_change',
    'Upstream  discharge': 'upstream_discharge',
    'Upstream water temperature': 'upstream_water_temp',
    'Downstream discharge': 'downstream_discharge',
    'Downstream water temperature': 'downstream_water_temp'
})
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date').reset_index(drop=True)
df['time_idx'] = np.arange(len(df))

# DOY cyclical encoding
df['doy'] = df['date'].dt.dayofyear
df['doy_sin'] = np.sin(2 * np.pi * df['doy'] / 365.25)
df['doy_cos'] = np.cos(2 * np.pi * df['doy'] / 365.25)

# Known forcing variables fed to the MLP (same set as the TFT-only ablation)
KNOWN_COLS = [
    'air_temperature', 'reservoir_water_level', 'water_level_change',
    'upstream_discharge', 'upstream_water_temp', 'doy_sin', 'doy_cos'
]
TARGET = 'downstream_water_temp'

# Year-based split (identical to the full DGAT-TFT model)
n_train = len(df[df['date'].dt.year.between(1993, 2019)])
n_val = len(df[df['date'].dt.year.between(2020, 2022)])
n_test = len(df[df['date'].dt.year.between(2023, 2025)])
n_total = len(df)
print(f"Data split: train={n_train}, val={n_val}, test={n_test}, total={n_total}")

# Scaler feature list kept identical to the full DGAT-TFT model (downstream_discharge is scaled
# for consistency although the MLP does not consume it).
feature_cols = [
    'air_temperature', 'reservoir_water_level', 'water_level_change',
    'upstream_discharge', 'upstream_water_temp',
    'downstream_discharge', 'downstream_water_temp'
]
scaler = StandardScaler()
scaler.fit(df.loc[:n_train - 1, feature_cols])
df_scaled = df.copy()
df_scaled[feature_cols] = scaler.transform(df[feature_cols])
df_scaled['doy_sin'] = df['doy_sin'].values
df_scaled['doy_cos'] = df['doy_cos'].values
pd.DataFrame({
    'Feature': feature_cols,
    'Mean': scaler.mean_,
    'Scale': scaler.scale_,
}).to_excel(f"{OUTPUT_DIR}/scaler_parameters.xlsx", index=False)

# Denormalization parameters for the target
t_mean = scaler.mean_[feature_cols.index(TARGET)]
t_std = scaler.scale_[feature_cols.index(TARGET)]

# Extreme-event thresholds (training set only)
train_obs = df.iloc[:n_train]
t_high_thresh = np.percentile(train_obs[TARGET], 90)
t_low_thresh = np.percentile(train_obs[TARGET], 10)

# ===================== Performance Metrics (identical to the full DGAT-TFT model) =====================
def calc_metrics(y_true, y_pred, high_thresh, low_thresh):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    pbias = np.sum(y_pred - y_true) / np.sum(y_true) * 100
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    high_mask = y_true > high_thresh
    ehvd = np.sqrt(np.mean((y_true[high_mask] - y_pred[high_mask]) ** 2)) if np.sum(high_mask) > 0 else np.nan
    low_mask = y_true < low_thresh
    elvd = np.sqrt(np.mean((y_true[low_mask] - y_pred[low_mask]) ** 2)) if np.sum(low_mask) > 0 else np.nan
    nse = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)
    r = np.corrcoef(y_true, y_pred)[0, 1]
    beta = np.mean(y_pred) / np.mean(y_true)
    cv_sim = np.std(y_pred, ddof=1) / np.mean(y_pred) if np.mean(y_pred) != 0 else 0.0
    cv_obs = np.std(y_true, ddof=1) / np.mean(y_true) if np.mean(y_true) != 0 else 0.0
    gamma = cv_sim / cv_obs if cv_obs != 0 else 0.0
    kge = 1 - np.sqrt((r - 1) ** 2 + (beta - 1) ** 2 + (gamma - 1) ** 2)
    errors = y_pred - y_true
    sd_error = np.std(errors, ddof=1)
    u95 = 1.96 * np.sqrt(sd_error ** 2 + rmse ** 2)
    return [round(pbias, 6), round(rmse, 6), round(ehvd, 6), round(elvd, 6),
            round(nse, 6), round(kge, 6), round(u95, 6)]

def calc_ci_coverage(y_true, y_lower, y_upper):
    y_true = np.asarray(y_true)
    inside = (y_true >= np.asarray(y_lower)) & (y_true <= np.asarray(y_upper))
    return round(float(np.mean(inside)) * 100, 2)

# Fast numpy matrices in standardized space
hist_mat = df_scaled[KNOWN_COLS + [TARGET]].values.astype(np.float32)  # [N, 8]
known_mat = df_scaled[KNOWN_COLS].values.astype(np.float32)           # [N, 7]
target_mat = df_scaled[TARGET].values.astype(np.float32)             # [N]

def build_windows(i_start, i_end, seq_len):
    """Build flattened lagged-window samples for prediction indices [i_start, i_end).

    Each sample concatenates seq_len history rows (8 features each, oldest ->
    newest) with the 7 known forcing values at the prediction day.
    """
    n = i_end - i_start
    x_dim = seq_len * (N_KNOWN + 1) + N_KNOWN
    X = np.empty((n, x_dim), dtype=np.float32)
    y = np.empty(n, dtype=np.float32)
    for k, t in enumerate(range(i_start, i_end)):
        X[k, :seq_len * (N_KNOWN + 1)] = hist_mat[t - seq_len:t].reshape(-1)
        X[k, seq_len * (N_KNOWN + 1):] = known_mat[t]
        y[k] = target_mat[t]
    return X, y

#%% ===================== 2. MLP Quantile Model =====================
class MLPQuantile(nn.Module):
    """Feed-forward network with n_layers hidden layers and 3 quantile outputs."""
    def __init__(self, in_dim, hidden, n_layers, dropout):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        layers += [nn.Linear(d, len(QUANTILES))]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

def mse_quantile_loss(pred, y):
    """MSE on the median (q=0.5) + pinball quantile loss (weight 1.0)."""
    mse = torch.mean((pred[:, 1] - y) ** 2)
    q = torch.tensor(QUANTILES, device=pred.device, dtype=pred.dtype)
    err = y.unsqueeze(1) - pred
    pinball = torch.mean(torch.max(q * err, (q - 1.0) * err))
    return mse + pinball

def target_history_columns(seq_len):
    """Flattened-column indices occupied by target history (noise injection)."""
    return [j * (N_KNOWN + 1) + N_KNOWN for j in range(seq_len)]

#%% ===================== 3. Training / Evaluation =====================
def train_mlp(params, X_tr, y_tr, X_va, y_va, verbose=False):
    """Train one MLP with early stopping; return model and training history."""
    set_seed(SEED)
    seq_len = int(params['seq_len'])
    hidden = int(params['hidden'])
    n_layers = int(params['n_layers'])
    dropout = float(params['dropout'])
    lr = float(params['learning_rate'])
    batch_size = int(params['batch_size'])
    max_epochs = int(params.get('max_epochs', MAX_EPOCHS))

    train_ds = TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr))
    val_ds = TensorDataset(torch.tensor(X_va), torch.tensor(y_va))
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          num_workers=0, drop_last=False)
    val_dl = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=0)

    model = MLPQuantile(X_tr.shape[1], hidden, n_layers, dropout).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=LR_SCHED_FACTOR, patience=LR_SCHED_PATIENCE)

    noise_idx = target_history_columns(seq_len)
    best_val = np.inf
    best_state = None
    wait = 0
    hist = {'epoch': [], 'train_loss': [], 'val_loss': []}

    for epoch in range(max_epochs):
        # ---- train ----
        model.train()
        train_losses = []
        for xb, yb in train_dl:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            if ENCODER_NOISE_STD > 0:
                xb = xb.clone()
                xb[:, noise_idx] += (torch.randn(xb.shape[0], seq_len,
                                                 device=xb.device) * ENCODER_NOISE_STD)
            optimizer.zero_grad()
            pred = model(xb)
            loss = mse_quantile_loss(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            train_losses.append(loss.item())
        # ---- validation ----
        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_dl:
                pred = model(xb.to(DEVICE))
                val_losses.append(mse_quantile_loss(pred, yb.to(DEVICE)).item())
        tr_loss = float(np.mean(train_losses))
        va_loss = float(np.mean(val_losses))
        scheduler.step(va_loss)
        hist['epoch'].append(epoch)
        hist['train_loss'].append(tr_loss)
        hist['val_loss'].append(va_loss)
        if verbose and (epoch % 20 == 0):
            print(f"    Epoch {epoch}: train_loss={tr_loss:.5f}, val_loss={va_loss:.5f}")
        # ---- early stopping (keep best weights) ----
        if va_loss < best_val - ES_MIN_DELTA:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= ES_PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, hist, epoch + 1

def predict_quantiles(model, X, batch=1024):
    """Batched quantile prediction in standardized space."""
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, len(X), batch):
            xb = torch.tensor(X[s:s + batch], device=DEVICE)
            outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs, axis=0)

def evaluate_validation(model, seq_len):
    """Validation-period metrics in original units (used for model selection)."""
    X_va, _ = build_windows(n_train, n_train + n_val, seq_len)
    p = predict_quantiles(model, X_va)
    pred_med = np.round(p[:, 1] * t_std + t_mean, 1)
    obs = df.iloc[n_train:n_train + n_val][TARGET].values
    tm = calc_metrics(obs, pred_med, t_high_thresh, t_low_thresh)
    return {'val_pbias_t': tm[0], 'val_rmse_t': tm[1], 'val_ehvd_t': tm[2],
            'val_elvd_t': tm[3], 'val_nse_t': tm[4], 'val_kge_t': tm[5],
            'val_u95_t': tm[6]}

#%% ===================== 4. Hyper-parameter Search =====================
def run_grid_search():
    # ---------- Stage 1: core grid ----------
    core_keys = list(CORE_GRID.keys())
    core_combos = list(itertools.product(*[CORE_GRID[k] for k in core_keys]))
    print("\n" + "=" * 60)
    print(f"STAGE 1: Core Parameter Search (total {len(core_combos)} combinations)")
    print("=" * 60)
    core_rows = []
    for ci, combo in enumerate(core_combos, 1):
        params = dict(zip(core_keys, combo))
        params.update({'n_layers': DEFAULT_PARAMS['n_layers'],
                       'dropout': DEFAULT_PARAMS['dropout'],
                       'batch_size': DEFAULT_PARAMS['batch_size'],
                       'max_epochs': MAX_EPOCHS})
        t0 = time.time()
        X_tr, y_tr = build_windows(params['seq_len'], n_train, params['seq_len'])
        X_va, y_va = build_windows(n_train, n_train + n_val, params['seq_len'])
        model, _, epochs = train_mlp(params, X_tr, y_tr, X_va, y_va)
        res = evaluate_validation(model, params['seq_len'])
        row = {**{k: params[k] for k in core_keys}, **res,
               'epochs': epochs, 'seconds': round(time.time() - t0, 1)}
        core_rows.append(row)
        print(f"  [{ci}/{len(core_combos)}] seq={params['seq_len']}, "
              f"hidden={params['hidden']}, lr={params['learning_rate']:g}, "
              f"epochs={epochs}, KGE(T)={res['val_kge_t']:.6f}")
        del model
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
    core_df = pd.DataFrame(core_rows)
    core_df.to_excel(f"{OUTPUT_DIR}/grid_search_stage1_core.xlsx", index=False)
    best_core_idx = core_df['val_kge_t'].idxmax()
    best_core = {k: core_df.loc[best_core_idx, k] for k in core_keys}
    print(f"  Best core: {best_core}, "
          f"KGE(water temp)={core_df.loc[best_core_idx, 'val_kge_t']:.6f}")

    # ---------- Stage 2: fine grid ----------
    fine_keys = list(FINE_GRID.keys())
    fine_combos = list(itertools.product(*[FINE_GRID[k] for k in fine_keys]))
    print("\n" + "=" * 60)
    print(f"STAGE 2: Fine Parameter Search (total {len(fine_combos)} combinations)")
    print("=" * 60)
    fine_rows = []
    for fi, combo in enumerate(fine_combos, 1):
        params = {**best_core, **dict(zip(fine_keys, combo)),
                  'max_epochs': MAX_EPOCHS}
        t0 = time.time()
        X_tr, y_tr = build_windows(int(best_core['seq_len']), n_train,
                                   int(best_core['seq_len']))
        X_va, y_va = build_windows(n_train, n_train + n_val,
                                   int(best_core['seq_len']))
        model, _, epochs = train_mlp(params, X_tr, y_tr, X_va, y_va)
        res = evaluate_validation(model, int(best_core['seq_len']))
        row = {**best_core, **{k: params[k] for k in fine_keys}, **res,
               'epochs': epochs, 'seconds': round(time.time() - t0, 1)}
        fine_rows.append(row)
        print(f"  [{fi}/{len(fine_combos)}] layers={params['n_layers']}, "
              f"dropout={params['dropout']:g}, batch={params['batch_size']}, "
              f"epochs={epochs}, KGE(T)={res['val_kge_t']:.6f}")
        del model
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
    fine_df = pd.DataFrame(fine_rows)
    fine_df.to_excel(f"{OUTPUT_DIR}/grid_search_stage2_fine.xlsx", index=False)
    best_fine_idx = fine_df['val_kge_t'].idxmax()
    best_fine = {k: fine_df.loc[best_fine_idx, k] for k in fine_keys}
    print(f"  Best fine: {best_fine}, "
          f"KGE(water temp)={fine_df.loc[best_fine_idx, 'val_kge_t']:.6f}")

    best_params = {**best_core, **best_fine, 'max_epochs': MAX_EPOCHS}
    full_df = pd.concat([core_df, fine_df], ignore_index=True)
    full_df.to_excel(f"{OUTPUT_DIR}/grid_search_full_results.xlsx", index=False)
    return best_params

if DO_GRID_SEARCH:
    best_params = run_grid_search()
else:
    best_params = dict(DEFAULT_PARAMS)
    print("\nGrid search disabled; using default parameters:", best_params)

best_params_df = pd.DataFrame([{'Parameter': k, 'Value': v}
                               for k, v in best_params.items()])
best_params_df.to_excel(f"{OUTPUT_DIR}/best_parameters.xlsx", index=False)
print("\nFinal best parameters:", best_params)

#%% ===================== 5. Final Model Training =====================
print("\n" + "=" * 60)
print("Final model training")
print("=" * 60)
OPT_SEQ = int(best_params['seq_len'])
X_tr, y_tr = build_windows(OPT_SEQ, n_train, OPT_SEQ)
X_va, y_va = build_windows(n_train, n_train + n_val, OPT_SEQ)
final_model, final_hist, final_epochs = train_mlp(
    best_params, X_tr, y_tr, X_va, y_va, verbose=True)
print(f"Final model training completed ({final_epochs} epochs).")

# Save model and training metadata
torch.save({'model_state_dict': final_model.state_dict(),
            'params': {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                       for k, v in best_params.items()},
            'known_cols': KNOWN_COLS, 'quantiles': QUANTILES},
           f"{OUTPUT_DIR}/mlp_model.pt")
pd.DataFrame(final_hist).to_excel(f"{OUTPUT_DIR}/training_history.xlsx", index=False)
pd.DataFrame([
    {'Item': 'Model', 'Value': 'MLP ablation (lagged-window feed-forward)'},
    {'Item': 'Random seed', 'Value': SEED},
    {'Item': 'Device', 'Value': str(DEVICE)},
    {'Item': 'Encoder noise std', 'Value': ENCODER_NOISE_STD},
    {'Item': 'Gradient clip', 'Value': GRAD_CLIP},
    {'Item': 'Early stopping patience', 'Value': ES_PATIENCE},
    {'Item': 'Actual training epochs', 'Value': final_epochs},
    {'Item': 'Training samples', 'Value': len(X_tr)},
    {'Item': 'Validation samples', 'Value': len(X_va)},
    {'Item': 'Input dimension', 'Value': X_tr.shape[1]},
]).to_excel(f"{OUTPUT_DIR}/training_metadata.xlsx", index=False)

# Training loss curve
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(final_hist['epoch'], final_hist['train_loss'], label='Train loss')
ax.plot(final_hist['epoch'], final_hist['val_loss'], label='Validation loss')
ax.set_xlabel('Epoch'); ax.set_ylabel('Loss (standardized)')
ax.set_title('MLP Training Loss'); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/training_loss.png", dpi=300, bbox_inches='tight')
plt.close()

#%% ===================== 6. Full-period One-step Simulation =====================
X_all, _ = build_windows(OPT_SEQ, n_total, OPT_SEQ)
pred_all = predict_quantiles(final_model, X_all)
pred_t = pred_all[:, 1]
pred_t_lower = pred_all[:, 0]
pred_t_upper = pred_all[:, 2]

pred_t_original = np.round(pred_t * t_std + t_mean, 1)
pred_t_lower_orig = np.round(pred_t_lower * t_std + t_mean, 1)
pred_t_upper_orig = np.round(pred_t_upper * t_std + t_mean, 1)

result_df = df.iloc[OPT_SEQ:].reset_index(drop=True).copy()
result_df['downstream_water_temp_sim'] = pred_t_original
result_df['watertemp_lower_95'] = pred_t_lower_orig
result_df['watertemp_upper_95'] = pred_t_upper_orig
result_df['period'] = ''
result_df.loc[result_df.index < n_train - OPT_SEQ, 'period'] = 'Training'
vs = n_train - OPT_SEQ
ve = n_train + n_val - OPT_SEQ
result_df.loc[(result_df.index >= vs) & (result_df.index < ve), 'period'] = 'Validation'
result_df.loc[result_df.index >= ve, 'period'] = 'Test'

#%% ===================== 7. One-step Performance Evaluation =====================
periods = ['Training', 'Validation', 'Test']
metrics_cols = ['PBIAS(%)', 'RMSE', 'EHVD', 'ELVD', 'NSE', 'KGE', 'U95%']

table_t = PrettyTable()
table_t.field_names = ['Water Temp Metric'] + periods
for i, col in enumerate(metrics_cols):
    row_t = [col]
    for p in periods:
        mask = result_df['period'] == p
        row_t.append(calc_metrics(result_df.loc[mask, TARGET],
                                  result_df.loc[mask, 'downstream_water_temp_sim'],
                                  t_high_thresh, t_low_thresh)[i])
    table_t.add_row(row_t)
print("\n===== One-step: Water Temperature Performance =====")
print(table_t)

metrics_df = pd.DataFrame(index=metrics_cols)
for p in periods:
    mask = result_df['period'] == p
    metrics_df[f'{p}_WaterTemp'] = calc_metrics(
        result_df.loc[mask, TARGET],
        result_df.loc[mask, 'downstream_water_temp_sim'],
        t_high_thresh, t_low_thresh)
for p in periods:
    mask = result_df['period'] == p
    metrics_df.loc['CI_Coverage(%)', f'{p}_WaterTemp'] = calc_ci_coverage(
        result_df.loc[mask, TARGET],
        result_df.loc[mask, 'watertemp_lower_95'],
        result_df.loc[mask, 'watertemp_upper_95'])

# Export one-step comparison
sim_df = result_df[['date', 'period', 'downstream_discharge', TARGET,
                    'downstream_water_temp_sim',
                    'watertemp_lower_95', 'watertemp_upper_95']]
sim_df.to_excel(f"{OUTPUT_DIR}/observed_simulated_comparison.xlsx", index=False)

#%% ===================== 8. Visualization =====================
# 8.1 Scatter plots (1x3)
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
colors = {'Training': '#1f77b4', 'Validation': '#ff7f0e', 'Test': '#2ca02c'}
for j, p in enumerate(periods):
    ax = axes[j]
    mask = result_df['period'] == p
    yt = result_df.loc[mask, TARGET]
    yp = result_df.loc[mask, 'downstream_water_temp_sim']
    ax.scatter(yt, yp, s=4, alpha=0.4, color=colors[p])
    lo = min(yt.min(), yp.min()); hi = max(yt.max(), yp.max())
    ax.plot([lo, hi], [lo, hi], 'k--', lw=1)
    tm = calc_metrics(yt, yp, t_high_thresh, t_low_thresh)
    ax.set_title(f'{p} (KGE={tm[5]:.3f}, NSE={tm[4]:.3f})', fontsize=12)
    ax.set_xlabel('Observed (degC)'); ax.set_ylabel('Simulated (degC)')
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/scatter_1to1.png", dpi=300, bbox_inches='tight')
plt.close()

# 8.2 95% confidence interval on test period
test_mask = result_df['period'] == 'Test'
test_df = result_df[test_mask].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(test_df['date'], test_df[TARGET], 'k-', label='Observed', lw=1.2)
ax.plot(test_df['date'], test_df['downstream_water_temp_sim'], 'b-',
        label='Median simulation', lw=1.0)
ax.fill_between(test_df['date'], test_df['watertemp_lower_95'],
                test_df['watertemp_upper_95'], alpha=0.2, color='blue',
                label='95% CI')
ax.set_ylabel('Water Temperature (degC)'); ax.set_xlabel('Date')
ax.set_title('One-step Simulation with 95% CI (Test)')
ax.legend(fontsize=11); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/confidence_interval_95.png", dpi=300, bbox_inches='tight')
plt.close()

#%% ===================== 9. Iterative Rolling Simulation =====================
def run_rolling(start_idx, n_steps):
    """Independent iterative rolling with median feedback (standardized space)."""
    # Observed warm-up window immediately preceding the target period
    win = hist_mat[start_idx - OPT_SEQ:start_idx].copy()   # [L, 8]
    t_med, t_lo, t_hi = [], [], []
    x_dim = OPT_SEQ * (N_KNOWN + 1) + N_KNOWN
    for step in range(n_steps):
        t = start_idx + step
        x = np.empty(x_dim, dtype=np.float32)
        x[:OPT_SEQ * (N_KNOWN + 1)] = win.reshape(-1)
        x[OPT_SEQ * (N_KNOWN + 1):] = known_mat[t]
        q = predict_quantiles(final_model, x[None, :])[0]
        t_lo.append(float(q[0])); t_med.append(float(q[1])); t_hi.append(float(q[2]))
        # Slide window: newest row uses observed known forcing + simulated target
        new_row = np.concatenate([known_mat[t], [np.float32(q[1])]])
        win = np.vstack([win[1:], new_row[None, :]])
    return {'t_med': np.array(t_med), 't_lo': np.array(t_lo), 't_hi': np.array(t_hi)}

print("\n" + "=" * 60)
print("Running Iterative Rolling Simulation")
print("=" * 60)
period_specs = [
    ('Training', OPT_SEQ, n_train - OPT_SEQ),
    ('Validation', n_train, n_val),
    ('Test', n_train + n_val, n_test),
]
roll_pieces = []
for pname, start, steps in period_specs:
    print(f"  {pname} period: {steps} steps ...", end=" ", flush=True)
    res = run_rolling(start, steps)
    roll_pieces.append((pname, start, steps, res))
    print("done.")

roll_t_med = np.concatenate([r[3]['t_med'] for r in roll_pieces])
roll_t_lo = np.concatenate([r[3]['t_lo'] for r in roll_pieces])
roll_t_hi = np.concatenate([r[3]['t_hi'] for r in roll_pieces])

result_df['downstream_water_temp_sim_rolling'] = np.round(roll_t_med * t_std + t_mean, 1)
result_df['watertemp_rolling_lower95'] = np.round(roll_t_lo * t_std + t_mean, 1)
result_df['watertemp_rolling_upper95'] = np.round(roll_t_hi * t_std + t_mean, 1)

print("\n===== Rolling Simulation: Water Temperature Performance =====")
roll_table_t = PrettyTable()
roll_table_t.field_names = ['Water Temp Metric'] + periods
for i, col in enumerate(metrics_cols):
    row_t = [col]
    for p in periods:
        mask = result_df['period'] == p
        row_t.append(calc_metrics(result_df.loc[mask, TARGET],
                                  result_df.loc[mask, 'downstream_water_temp_sim_rolling'],
                                  t_high_thresh, t_low_thresh)[i])
    roll_table_t.add_row(row_t)
print(roll_table_t)

roll_metrics_df = pd.DataFrame(index=metrics_cols)
for p in periods:
    mask = result_df['period'] == p
    roll_metrics_df[f'{p}_WaterTemp'] = calc_metrics(
        result_df.loc[mask, TARGET],
        result_df.loc[mask, 'downstream_water_temp_sim_rolling'],
        t_high_thresh, t_low_thresh)
for p in periods:
    mask = result_df['period'] == p
    roll_metrics_df.loc['CI_Coverage(%)', f'{p}_WaterTemp'] = calc_ci_coverage(
        result_df.loc[mask, TARGET],
        result_df.loc[mask, 'watertemp_rolling_lower95'],
        result_df.loc[mask, 'watertemp_rolling_upper95'])

# One Excel workbook with both evaluation modes (identical layout to the full DGAT-TFT model)
with pd.ExcelWriter(f"{OUTPUT_DIR}/performance_metrics.xlsx") as writer:
    metrics_df.to_excel(writer, sheet_name="One-step")
    roll_metrics_df.to_excel(writer, sheet_name="Rolling")

roll_export = result_df[['date', 'period', 'downstream_discharge', TARGET,
                         'downstream_water_temp_sim_rolling',
                         'watertemp_rolling_lower95',
                         'watertemp_rolling_upper95']].copy()
roll_export.to_excel(f"{OUTPUT_DIR}/rolling_simulation_comparison.xlsx", index=False)

# One-step vs rolling comparison plot (test period)
test_mask = result_df['period'] == 'Test'
test_df = result_df[test_mask].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(test_df['date'], test_df[TARGET], 'k-', label='Observed', lw=1.5)
ax.plot(test_df['date'], test_df['downstream_water_temp_sim'], 'b-', alpha=0.7,
        label='One-step simulation', lw=1.0)
ax.plot(test_df['date'], test_df['downstream_water_temp_sim_rolling'], 'r-', alpha=0.7,
        label='Rolling simulation', lw=1.0)
ax.fill_between(test_df['date'], test_df['watertemp_rolling_lower95'],
                test_df['watertemp_rolling_upper95'],
                alpha=0.15, color='red', label='Rolling 95% CI')
ax.set_ylabel('Water Temperature (degC)', fontsize=12)
ax.set_xlabel('Date', fontsize=12)
ax.set_title('MLP Ablation: One-step vs Rolling Simulation (Test)', fontsize=14)
ax.legend(fontsize=11); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/rolling_vs_onestep.png", dpi=300, bbox_inches='tight')
plt.close()

#%% ==================== Succeed ====================
print(f"\nAll results saved to {OUTPUT_DIR}/")
