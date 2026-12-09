# -*- coding: utf-8 -*-
"""
================================================================================
Ablation Study: GAT-only model (dual GAT encoder + feed-forward head, NO TFT)
================================================================================
This ablation removes the Temporal Fusion Transformer while keeping the dual GAT
spatial encoder. The pretrained, frozen GAT connectivity embeddings (gat_q_enc,
gat_t_enc) and the seven raw forcing variables are fed to the SAME lagged-window
feed-forward head used in the MLP ablation, so that GAT-only vs MLP is a strict
single-factor comparison (presence of GAT) and Full vs GAT-only isolates the
contribution of the TFT temporal mechanism.

Information set (identical to the full DGAT-TFT):
  * per lagged day: 7 raw known forcings + gat_q_enc + gat_t_enc + target history
    -> 10 features per day;
  * prediction day: the same 9 known values;
  * flattened input dim = 10 * seq_len + 9;
  * output: three quantiles (0.025, 0.5, 0.975), MSE + pinball loss.

Search design (equal budget to the other ablations):
  * Stage 1: GAT architecture grid (hidden x dropout = 9 combos). Each candidate
    GAT is pretrained with the physical consistency check, and its quality is
    evaluated by training the DEFAULT feed-forward head and comparing the
    validation KGE (symmetric to the full model, which evaluates GAT with a
    default TFT).
  * Stage 2: with the best GAT fixed and frozen, search the head parameters
    (core 27 + fine 27 = 54 combos), selected by maximum validation KGE.
  * No long-term scenario simulation in the ablation experiments.
================================================================================
"""

#%% ===================== Load packages =====================
import os
import shutil
import copy
import itertools
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from prettytable import PrettyTable
from torch_geometric.nn import GATConv
from torch_geometric.data import Data, Batch

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False

#%% ================== Training Configuration ==================
MAX_EPOCHS = 1000
# GAT pretraining hyperparameters (fixed across the search, identical to the full DGAT-TFT model)
GAT_PRETRAIN_EPOCHS = 200
GAT_PRETRAIN_PATIENCE = 20
GAT_PRETRAIN_BS = 128
GAT_PRETRAIN_LR = 5e-4
# Gaussian noise std on target history during head training (standardized)
ENCODER_NOISE_STD = 0.05
GRAD_CLIP = 0.1
ES_PATIENCE = 20
ES_MIN_DELTA = 1e-5
LR_SCHED_PATIENCE = 4
LR_SCHED_FACTOR = 0.5
QUANTILES = (0.025, 0.5, 0.975)

#%% ===================== Grid Search Config =====================
DO_GRID_SEARCH = True

# Stage 1: GAT architecture grid (heads fixed at 1, identical to the full DGAT-TFT model)
STAGE1_GAT_GRID = {
    'gat_hidden_dim': [8, 16, 32],
    'gat_dropout': [0.05, 0.1, 0.2],
}
# Stage 2 core: lag length x head width x learning rate (3*3*3 = 27)
HEAD_CORE_GRID = {
    'seq_len': [15, 30, 60],
    'hidden': [32, 64, 128],
    'learning_rate': [2e-4, 5e-4, 1e-3],
}
# Stage 2 fine: depth x dropout x batch size (3*3*3 = 27)
HEAD_FINE_GRID = {
    'n_layers': [1, 2, 3],
    'head_dropout': [0.05, 0.1, 0.2],
    'batch_size': [32, 64, 128],
}
DEFAULT_PARAMS = {
    'gat_hidden_dim': 16, 'gat_heads': 1, 'gat_dropout': 0.1,
    'seq_len': 30, 'hidden': 64, 'n_layers': 2, 'head_dropout': 0.1,
    'learning_rate': 5e-4, 'batch_size': 64, 'max_epochs': MAX_EPOCHS,
}

#%% ===================== 0. Hyperparameters & Paths =====================
SEED = 42
DATA_PATH = "Input_Data.xlsx"
OUTPUT_DIR = "Results_GAT_Only_Ablation"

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
df['doy'] = df['date'].dt.dayofyear
df['doy_sin'] = np.sin(2 * np.pi * df['doy'] / 365.25)
df['doy_cos'] = np.cos(2 * np.pi * df['doy'] / 365.25)

RAW_KNOWN = [
    'air_temperature', 'reservoir_water_level', 'water_level_change',
    'upstream_discharge', 'upstream_water_temp', 'doy_sin', 'doy_cos'
]
TARGET = 'downstream_water_temp'

n_train = len(df[df['date'].dt.year.between(1993, 2019)])
n_val = len(df[df['date'].dt.year.between(2020, 2022)])
n_test = len(df[df['date'].dt.year.between(2023, 2025)])
n_total = len(df)
print(f"Data split: train={n_train}, val={n_val}, test={n_test}, total={n_total}")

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
pd.DataFrame({'Feature': feature_cols, 'Mean': scaler.mean_,
              'Scale': scaler.scale_}).to_excel(
    f"{OUTPUT_DIR}/scaler_parameters.xlsx", index=False)

t_mean = scaler.mean_[feature_cols.index(TARGET)]
t_std = scaler.scale_[feature_cols.index(TARGET)]
train_obs = df.iloc[:n_train]
t_high_thresh = np.percentile(train_obs[TARGET], 90)
t_low_thresh = np.percentile(train_obs[TARGET], 10)

# Pre-impoundment window (1993-2002) for the GAT physical consistency check
pre_imp_mask = df['date'].dt.year.between(1993, 2002)
n_pre_imp = int(pre_imp_mask.sum())

# ===================== Performance Metrics (identical to the full DGAT-TFT model) =====================
def calc_metrics(y_true, y_pred, high_thresh, low_thresh):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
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

#%% ===================== 2. Dual GAT Encoder (identical to the full DGAT-TFT model) =====================
class DualGATEncoder(nn.Module):
    """Dual parallel GAT encoders. Graph: 2 nodes, edges [0->0, 0->1, 1->1]."""
    def __init__(self, in_dim=3, hid_dim=16, heads=1, dropout=0.1):
        super().__init__()
        self.gat_q = GATConv(in_channels=in_dim, out_channels=hid_dim,
                             heads=heads, concat=False, dropout=dropout,
                             add_self_loops=False)
        self.gat_t = GATConv(in_channels=in_dim, out_channels=hid_dim,
                             heads=heads, concat=False, dropout=dropout,
                             add_self_loops=False)
        self.edge_index = torch.tensor([[0, 0, 1], [0, 1, 1]], dtype=torch.long)
        self.proj_q = nn.Linear(hid_dim, 1)
        self.proj_t = nn.Linear(hid_dim, 1)

    def forward(self, x_q, x_t):
        edge_index = self.edge_index.to(x_q.device)
        bs = x_q.shape[0]
        batch_q = Batch.from_data_list([Data(x=x_q[i], edge_index=edge_index) for i in range(bs)])
        batch_t = Batch.from_data_list([Data(x=x_t[i], edge_index=edge_index) for i in range(bs)])
        h_q, (_, attn_q) = self.gat_q(batch_q.x, batch_q.edge_index,
                                      return_attention_weights=True)
        h_t, (_, attn_t) = self.gat_t(batch_t.x, batch_t.edge_index,
                                      return_attention_weights=True)
        h_q_down = h_q.view(bs, 2, -1)[:, 1, :]
        h_t_down = h_t.view(bs, 2, -1)[:, 1, :]
        gat_q = self.proj_q(h_q_down).squeeze(-1)
        gat_t = self.proj_t(h_t_down).squeeze(-1)
        attn_12_q = attn_q.view(bs, 3, -1)[:, 1, :].mean(dim=-1)
        attn_12_t = attn_t.view(bs, 3, -1)[:, 1, :].mean(dim=-1)
        return gat_q, gat_t, attn_12_q, attn_12_t

class GATTimeDataset(Dataset):
    def __init__(self, df_s, start, end):
        self.df = df_s.iloc[start:end].reset_index(drop=True)
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        x_q = torch.tensor([
            [r['upstream_discharge'], r['reservoir_water_level'], r['water_level_change']],
            [0.0, r['reservoir_water_level'], r['water_level_change']]
        ], dtype=torch.float32)
        x_t = torch.tensor([
            [r['upstream_water_temp'], r['reservoir_water_level'], r['water_level_change']],
            [0.0, r['reservoir_water_level'], r['water_level_change']]
        ], dtype=torch.float32)
        y_q = torch.tensor(r['downstream_discharge'], dtype=torch.float32)
        y_t = torch.tensor(r['downstream_water_temp'], dtype=torch.float32)
        return x_q, x_t, y_q, y_t

def pretrain_gat(params, seed=SEED):
    """Pretrain dual GAT on downstream discharge / water temperature proxy task."""
    set_seed(seed)
    hid_dim = int(params['gat_hidden_dim'])
    heads = int(params['gat_heads'])
    dropout = params['gat_dropout']
    train_ds = GATTimeDataset(df_scaled, 0, n_train)
    val_ds = GATTimeDataset(df_scaled, n_train, n_train + n_val)
    train_dl = DataLoader(train_ds, batch_size=GAT_PRETRAIN_BS, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=GAT_PRETRAIN_BS, shuffle=False, num_workers=0)
    model = DualGATEncoder(3, hid_dim, heads, dropout).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=GAT_PRETRAIN_LR)
    best_val = float('inf'); wait = 0; best_state = None
    history = {'epoch': [], 'train_loss': [], 'val_loss': []}
    for epoch in range(GAT_PRETRAIN_EPOCHS):
        model.train()
        for x_q, x_t, y_q, y_t in train_dl:
            x_q, x_t = x_q.to(DEVICE), x_t.to(DEVICE)
            y_q, y_t = y_q.to(DEVICE), y_t.to(DEVICE)
            pq, pt, _, _ = model(x_q, x_t)
            loss = F.mse_loss(pq, y_q) + F.mse_loss(pt, y_t)
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        tr_sum, tr_n = 0.0, 0
        with torch.no_grad():
            for x_q, x_t, y_q, y_t in train_dl:
                x_q, x_t = x_q.to(DEVICE), x_t.to(DEVICE)
                y_q, y_t = y_q.to(DEVICE), y_t.to(DEVICE)
                pq, pt, _, _ = model(x_q, x_t)
                tr_sum += F.mse_loss(pq, y_q).item() + F.mse_loss(pt, y_t).item(); tr_n += 1
        vl, vl_n = 0.0, 0
        with torch.no_grad():
            for x_q, x_t, y_q, y_t in val_dl:
                x_q, x_t = x_q.to(DEVICE), x_t.to(DEVICE)
                y_q, y_t = y_q.to(DEVICE), y_t.to(DEVICE)
                pq, pt, _, _ = model(x_q, x_t)
                vl += F.mse_loss(pq, y_q).item() + F.mse_loss(pt, y_t).item(); vl_n += 1
        tr_loss = tr_sum / tr_n; vl /= vl_n
        history['epoch'].append(epoch + 1)
        history['train_loss'].append(tr_loss)
        history['val_loss'].append(vl)
        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"    GAT epoch {epoch+1}/{GAT_PRETRAIN_EPOCHS}, val MSE: {vl:.6f}, "
                  f"best: {min(best_val, vl):.6f}", flush=True)
        if vl < best_val - 1e-5:
            best_val = vl; wait = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= GAT_PRETRAIN_PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"  GAT pretraining finished at epoch {epoch+1}, best val MSE: {best_val:.6f}")
    return model, pd.DataFrame(history)

def compute_gat_features(model, df_s):
    """Fixed GAT embeddings and edge attention for all timesteps."""
    model.eval()
    n = len(df_s)
    up_q = df_s['upstream_discharge'].values.astype(np.float32)
    up_t = df_s['upstream_water_temp'].values.astype(np.float32)
    wl = df_s['reservoir_water_level'].values.astype(np.float32)
    wlc = df_s['water_level_change'].values.astype(np.float32)
    x_q = torch.zeros(n, 2, 3, dtype=torch.float32)
    x_t = torch.zeros(n, 2, 3, dtype=torch.float32)
    x_q[:, 0, 0] = torch.from_numpy(up_q)
    x_q[:, 0, 1] = torch.from_numpy(wl); x_q[:, 0, 2] = torch.from_numpy(wlc)
    x_q[:, 1, 1] = torch.from_numpy(wl); x_q[:, 1, 2] = torch.from_numpy(wlc)
    x_t[:, 0, 0] = torch.from_numpy(up_t)
    x_t[:, 0, 1] = torch.from_numpy(wl); x_t[:, 0, 2] = torch.from_numpy(wlc)
    x_t[:, 1, 1] = torch.from_numpy(wl); x_t[:, 1, 2] = torch.from_numpy(wlc)
    gat_q, gat_t, attn_q, attn_t = [], [], [], []
    with torch.no_grad():
        for i in range(0, n, 512):
            gq, gt, aq, at = model(x_q[i:i+512].to(DEVICE), x_t[i:i+512].to(DEVICE))
            gat_q.append(gq.cpu()); gat_t.append(gt.cpu())
            attn_q.append(aq.cpu()); attn_t.append(at.cpu())
    return (torch.cat(gat_q).numpy(), torch.cat(gat_t).numpy(),
            torch.cat(attn_q).numpy(), torch.cat(attn_t).numpy())

def compute_gat_single(model, upstream_q, upstream_t, wl, wlc):
    """GAT embedding for one timestep (used in rolling simulation)."""
    x_q = torch.tensor([[[upstream_q, wl, wlc], [0.0, wl, wlc]]],
                       dtype=torch.float32).to(DEVICE)
    x_t = torch.tensor([[[upstream_t, wl, wlc], [0.0, wl, wlc]]],
                       dtype=torch.float32).to(DEVICE)
    model.eval()
    with torch.no_grad():
        gq, gt, aq, at = model(x_q, x_t)
    return gq.item(), gt.item(), aq.item(), at.item()

def check_gat_physical_consistency(gat_model, df_s, pre_imp_len):
    """Pre-impoundment edge attention: flood season stronger, Q-T positive corr."""
    _, _, aq, at = compute_gat_features(gat_model, df_s.iloc[:pre_imp_len])
    months = df_s.iloc[:pre_imp_len]['date'].dt.month.values
    flood = (months >= 5) & (months <= 10)
    aq_f, aq_n = float(np.mean(aq[flood])), float(np.mean(aq[~flood]))
    at_f, at_n = float(np.mean(at[flood])), float(np.mean(at[~flood]))
    corr = float(np.corrcoef(aq, at)[0, 1]) if (len(aq) > 1 and np.std(aq) > 1e-12
                                                and np.std(at) > 1e-12) else 0.0
    passed = (aq_f > aq_n) and (at_f > at_n) and (corr > 0.0)
    details = {'aq_flood': aq_f, 'aq_nonflood': aq_n, 'at_flood': at_f,
               'at_nonflood': at_n, 'correlation': corr}
    return passed, details

def pretrain_gat_with_check(params, max_retries=50, label="GAT"):
    attempt = 0
    while True:
        attempt += 1
        trial_seed = SEED + attempt - 1
        retry_str = f"/{max_retries}" if max_retries is not None else ""
        print(f"\n  [{label}] GAT pretraining attempt {attempt}{retry_str} "
              f"(seed={trial_seed})...", flush=True)
        gat_model, gat_history = pretrain_gat(params, seed=trial_seed)
        passed, details = check_gat_physical_consistency(gat_model, df_scaled, n_pre_imp)
        print(f"  [{label}] Physical consistency [{'PASSED' if passed else 'FAILED'}]: "
              f"alpha_Q flood={details['aq_flood']:.4f} > non-flood={details['aq_nonflood']:.4f} | "
              f"alpha_T flood={details['at_flood']:.4f} > non-flood={details['at_nonflood']:.4f} | "
              f"r(Q,T)={details['correlation']:.4f}")
        if passed:
            return gat_model, gat_history, trial_seed, details
        if max_retries is not None and attempt >= max_retries:
            print(f"  [{label}] WARNING: physical consistency not achieved after "
                  f"{max_retries} attempts; this GAT configuration is rejected.")
            return None, None, trial_seed, details

#%% ===================== 3. Feed-forward Quantile Head =====================
HEAD_KNOWN = RAW_KNOWN + ['gat_q_enc', 'gat_t_enc']   # 9 known features
N_KNOWN = len(HEAD_KNOWN)                              # 9

class MLPQuantile(nn.Module):
    def __init__(self, in_dim, hidden, n_layers, dropout):
        super().__init__()
        layers = []; d = in_dim
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        layers += [nn.Linear(d, len(QUANTILES))]
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

def mse_quantile_loss(pred, y):
    mse = torch.mean((pred[:, 1] - y) ** 2)
    q = torch.tensor(QUANTILES, device=pred.device, dtype=pred.dtype)
    err = y.unsqueeze(1) - pred
    pinball = torch.mean(torch.max(q * err, (q - 1.0) * err))
    return mse + pinball

def make_mats(d_exp):
    hist = d_exp[HEAD_KNOWN + [TARGET]].values.astype(np.float32)
    known = d_exp[HEAD_KNOWN].values.astype(np.float32)
    tgt = d_exp[TARGET].values.astype(np.float32)
    return hist, known, tgt

def build_windows(i_start, i_end, seq_len, mats):
    hist_mat, known_mat, target_mat = mats
    n = i_end - i_start
    x_dim = seq_len * (N_KNOWN + 1) + N_KNOWN
    X = np.empty((n, x_dim), dtype=np.float32)
    y = np.empty(n, dtype=np.float32)
    for k, t in enumerate(range(i_start, i_end)):
        X[k, :seq_len * (N_KNOWN + 1)] = hist_mat[t - seq_len:t].reshape(-1)
        X[k, seq_len * (N_KNOWN + 1):] = known_mat[t]
        y[k] = target_mat[t]
    return X, y

def train_head(params, mats, verbose=False):
    set_seed(SEED)
    seq_len = int(params['seq_len']); hidden = int(params['hidden'])
    n_layers = int(params['n_layers']); dropout = float(params['head_dropout'])
    lr = float(params['learning_rate']); batch_size = int(params['batch_size'])
    max_epochs = int(params.get('max_epochs', MAX_EPOCHS))
    X_tr, y_tr = build_windows(seq_len, n_train, seq_len, mats)
    X_va, y_va = build_windows(n_train, n_train + n_val, seq_len, mats)
    train_dl = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
                          batch_size=batch_size, shuffle=True, num_workers=0)
    val_dl = DataLoader(TensorDataset(torch.tensor(X_va), torch.tensor(y_va)),
                        batch_size=512, shuffle=False, num_workers=0)
    model = MLPQuantile(X_tr.shape[1], hidden, n_layers, dropout).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=LR_SCHED_FACTOR, patience=LR_SCHED_PATIENCE)
    noise_idx = [j * (N_KNOWN + 1) + N_KNOWN for j in range(seq_len)]
    best_val = np.inf; best_state = None; wait = 0
    hist = {'epoch': [], 'train_loss': [], 'val_loss': []}
    for epoch in range(max_epochs):
        model.train()
        tr_losses = []
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            if ENCODER_NOISE_STD > 0:
                xb = xb.clone()
                xb[:, noise_idx] += (torch.randn(xb.shape[0], seq_len,
                                                 device=DEVICE) * ENCODER_NOISE_STD)
            optimizer.zero_grad()
            loss = mse_quantile_loss(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step(); tr_losses.append(loss.item())
        model.eval(); va_losses = []
        with torch.no_grad():
            for xb, yb in val_dl:
                va_losses.append(mse_quantile_loss(model(xb.to(DEVICE)),
                                                   yb.to(DEVICE)).item())
        tr_l, va_l = float(np.mean(tr_losses)), float(np.mean(va_losses))
        scheduler.step(va_l)
        hist['epoch'].append(epoch); hist['train_loss'].append(tr_l); hist['val_loss'].append(va_l)
        if verbose and epoch % 20 == 0:
            print(f"    Epoch {epoch}: train_loss={tr_l:.5f}, val_loss={va_l:.5f}")
        if va_l < best_val - ES_MIN_DELTA:
            best_val = va_l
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
    model.eval(); outs = []
    with torch.no_grad():
        for s in range(0, len(X), batch):
            outs.append(model(torch.tensor(X[s:s+batch], device=DEVICE)).cpu().numpy())
    return np.concatenate(outs, axis=0)

def evaluate_head_val(model, seq_len, mats):
    X_va, _ = build_windows(n_train, n_train + n_val, seq_len, mats)
    p = predict_quantiles(model, X_va)
    pred_med = np.round(p[:, 1] * t_std + t_mean, 1)
    obs = df.iloc[n_train:n_train + n_val][TARGET].values
    tm = calc_metrics(obs, pred_med, t_high_thresh, t_low_thresh)
    return {'val_pbias_t': tm[0], 'val_rmse_t': tm[1], 'val_ehvd_t': tm[2],
            'val_elvd_t': tm[3], 'val_nse_t': tm[4], 'val_kge_t': tm[5],
            'val_u95_t': tm[6]}

def build_experiment_frame(gat_model):
    """Compute fixed GAT features and return (df_exp, mats, attn arrays)."""
    gq, gt, aq, at = compute_gat_features(gat_model, df_scaled)
    d_exp = df_scaled.copy()
    d_exp['gat_q_enc'] = gq; d_exp['gat_t_enc'] = gt
    return d_exp, make_mats(d_exp), (aq, at)

#%% ===================== 4. Hyper-parameter Search =====================
def run_grid_search():
    # ---------- Stage 1: GAT architecture (evaluated by a default head) ----------
    s1_keys = list(STAGE1_GAT_GRID.keys())
    s1_combos = list(itertools.product(*[STAGE1_GAT_GRID[k] for k in s1_keys]))
    print("\n" + "=" * 60)
    print(f"STAGE 1: GAT Architecture Search (total {len(s1_combos)} combinations)")
    print("=" * 60)
    s1_results = []
    for ci, combo in enumerate(s1_combos, 1):
        gat_params = dict(zip(s1_keys, combo))
        gat_params['gat_heads'] = 1
        print(f"\n[{ci}/{len(s1_combos)}] GAT params: "
              f"{dict(zip(s1_keys, combo))}", flush=True)
        gat_model, _, trial_seed, details = pretrain_gat_with_check(
            gat_params, max_retries=50, label="Stage1")
        if gat_model is None:
            res = {'val_kge_t': -999.0, 'val_pbias_t': 0.0, 'val_rmse_t': 999.0,
                   'val_ehvd_t': 999.0, 'val_elvd_t': 999.0, 'val_nse_t': -999.0,
                   'val_u95_t': 999.0, 'gat_phys_consistency': 'FAILED',
                   'gat_seed': trial_seed,
                   'gat_alpha_qt_corr': round(details['correlation'], 6)}
            res.update(gat_params); s1_results.append(res)
            print("  Head evaluation: REJECTED (physical consistency not achieved)")
            continue
        d_exp, mats, _ = build_experiment_frame(gat_model)
        del gat_model; torch.cuda.empty_cache()
        default_head = {k: DEFAULT_PARAMS[k] for k in
                        ['seq_len', 'hidden', 'n_layers', 'head_dropout',
                         'learning_rate', 'batch_size', 'max_epochs']}
        head_model, _, head_epochs = train_head(default_head, mats)
        res = evaluate_head_val(head_model, default_head['seq_len'], mats)
        res.update(gat_params)
        res.update({'gat_phys_consistency': 'PASSED', 'gat_seed': trial_seed,
                    'gat_alpha_qt_corr': round(details['correlation'], 6),
                    'head_eval_epochs': head_epochs})
        s1_results.append(res)
        del head_model; torch.cuda.empty_cache()
        print(f"  KGE(T) with default head: {res['val_kge_t']:.6f}")
    s1_df = pd.DataFrame(s1_results)
    s1_df.to_excel(f"{OUTPUT_DIR}/grid_search_stage1_gat_results.xlsx", index=False)
    valid_s1 = s1_df[s1_df['val_kge_t'] > -999]
    if len(valid_s1) == 0:
        raise RuntimeError("All GAT combinations failed the physical consistency check.")
    best_s1_idx = valid_s1['val_kge_t'].idxmax()
    best_gat = {k: valid_s1.loc[best_s1_idx, k] for k in
                ['gat_hidden_dim', 'gat_heads', 'gat_dropout']}
    print("\nStage 1 Best GAT params:", best_gat)
    print(f"  KGE(water temp): {valid_s1.loc[best_s1_idx, 'val_kge_t']:.6f}")

    # ---------- Fixed GAT for all Stage-2 head experiments ----------
    print("\n" + "=" * 60)
    print("STAGE 2: Head Parameter Search (GAT fixed)")
    print("=" * 60)
    gat_model, _, s2_seed, _ = pretrain_gat_with_check(
        best_gat, max_retries=None, label="Stage2")
    _, mats_fixed, _ = build_experiment_frame(gat_model)
    del gat_model; torch.cuda.empty_cache()
    print(f"\n  GAT fixed (seed={s2_seed}); embeddings computed once for all head experiments.")

    # ----- Stage 2a: core head grid -----
    core_keys = list(HEAD_CORE_GRID.keys())
    core_combos = list(itertools.product(*[HEAD_CORE_GRID[k] for k in core_keys]))
    print(f"\nSTAGE 2a: Core Head Search ({len(core_combos)} combinations)")
    core_rows = []
    for ci, combo in enumerate(core_combos, 1):
        params = {**best_gat, **dict(zip(core_keys, combo)),
                  'n_layers': DEFAULT_PARAMS['n_layers'],
                  'head_dropout': DEFAULT_PARAMS['head_dropout'],
                  'batch_size': DEFAULT_PARAMS['batch_size'],
                  'max_epochs': MAX_EPOCHS}
        t0 = time.time()
        model, _, epochs = train_head(params, mats_fixed)
        res = evaluate_head_val(model, params['seq_len'], mats_fixed)
        row = {**{k: params[k] for k in core_keys}, **res,
               'epochs': epochs, 'seconds': round(time.time() - t0, 1)}
        core_rows.append(row)
        print(f"  [{ci}/{len(core_combos)}] seq={params['seq_len']}, "
              f"hidden={params['hidden']}, lr={params['learning_rate']:g}, "
              f"epochs={epochs}, KGE(T)={res['val_kge_t']:.6f}")
        del model; torch.cuda.empty_cache()
    core_df = pd.DataFrame(core_rows)
    core_df.to_excel(f"{OUTPUT_DIR}/grid_search_stage2a_head_core.xlsx", index=False)
    best_core_idx = core_df['val_kge_t'].idxmax()
    best_core = {k: core_df.loc[best_core_idx, k] for k in core_keys}
    print(f"  Best core: {best_core}, "
          f"KGE={core_df.loc[best_core_idx, 'val_kge_t']:.6f}")

    # ----- Stage 2b: fine head grid -----
    fine_keys = list(HEAD_FINE_GRID.keys())
    fine_combos = list(itertools.product(*[HEAD_FINE_GRID[k] for k in fine_keys]))
    print(f"\nSTAGE 2b: Fine Head Search ({len(fine_combos)} combinations)")
    fine_rows = []
    for fi, combo in enumerate(fine_combos, 1):
        params = {**best_gat, **best_core, **dict(zip(fine_keys, combo)),
                  'max_epochs': MAX_EPOCHS}
        t0 = time.time()
        model, _, epochs = train_head(params, mats_fixed)
        res = evaluate_head_val(model, int(best_core['seq_len']), mats_fixed)
        row = {**best_core, **{k: params[k] for k in fine_keys}, **res,
               'epochs': epochs, 'seconds': round(time.time() - t0, 1)}
        fine_rows.append(row)
        print(f"  [{fi}/{len(fine_combos)}] layers={params['n_layers']}, "
              f"dropout={params['head_dropout']:g}, batch={params['batch_size']}, "
              f"epochs={epochs}, KGE(T)={res['val_kge_t']:.6f}")
        del model; torch.cuda.empty_cache()
    fine_df = pd.DataFrame(fine_rows)
    fine_df.to_excel(f"{OUTPUT_DIR}/grid_search_stage2b_head_fine.xlsx", index=False)
    best_fine_idx = fine_df['val_kge_t'].idxmax()
    best_fine = {k: fine_df.loc[best_fine_idx, k] for k in fine_keys}
    print(f"  Best fine: {best_fine}, "
          f"KGE={fine_df.loc[best_fine_idx, 'val_kge_t']:.6f}")

    best_params = {**best_gat, **best_core, **best_fine,
                   'max_epochs': MAX_EPOCHS}
    pd.concat([s1_df, core_df, fine_df], ignore_index=True).to_excel(
        f"{OUTPUT_DIR}/grid_search_full_results.xlsx", index=False)
    return best_params

if DO_GRID_SEARCH:
    best_params = run_grid_search()
else:
    best_params = dict(DEFAULT_PARAMS)
    print("\nGrid search disabled; using default parameters:", best_params)

pd.DataFrame([{'Parameter': k, 'Value': v} for k, v in best_params.items()]
             ).to_excel(f"{OUTPUT_DIR}/best_parameters.xlsx", index=False)
print("\nFinal best parameters:", best_params)

#%% ===================== 5. Final Model Training =====================
print("\n" + "=" * 60)
print("Final model training")
print("=" * 60)
set_seed(SEED)
gat_model, gat_history, final_gat_seed, gat_check = pretrain_gat_with_check(
    best_params, max_retries=None, label="Final")
df_exp, final_mats, (attn_q_all, attn_t_all) = build_experiment_frame(gat_model)
gat_history.to_excel(f"{OUTPUT_DIR}/gat_pretraining_history.xlsx", index=False)

OPT_SEQ = int(best_params['seq_len'])
final_head, final_hist, final_epochs = train_head(
    best_params, final_mats, verbose=True)
print(f"Final head training completed ({final_epochs} epochs).")
pd.DataFrame(final_hist).to_excel(f"{OUTPUT_DIR}/head_training_history.xlsx", index=False)

torch.save({'gat_state_dict': gat_model.state_dict(),
            'head_state_dict': final_head.state_dict(),
            'params': {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                       for k, v in best_params.items()},
            'head_known': HEAD_KNOWN, 'quantiles': QUANTILES},
           f"{OUTPUT_DIR}/gat_only_model.pt")
pd.DataFrame([
    {'Item': 'Model', 'Value': 'GAT-only ablation (dual GAT + feed-forward head)'},
    {'Item': 'Random seed', 'Value': SEED},
    {'Item': 'Final GAT seed', 'Value': final_gat_seed},
    {'Item': 'Device', 'Value': str(DEVICE)},
    {'Item': 'Encoder noise std', 'Value': ENCODER_NOISE_STD},
    {'Item': 'Head training epochs', 'Value': final_epochs},
]).to_excel(f"{OUTPUT_DIR}/training_metadata.xlsx", index=False)

# Daily edge attention coefficients
attn_df = df[['date']].copy()
attn_df['Hydrological_connectivity_alpha_Q'] = attn_q_all
attn_df['Thermal_connectivity_alpha_T'] = attn_t_all
attn_df.to_excel(f"{OUTPUT_DIR}/daily_edge_attention_coefficients.xlsx", index=False)

#%% ===================== 6. Full-period One-step Simulation =====================
X_all, _ = build_windows(OPT_SEQ, n_total, OPT_SEQ, final_mats)
pred_all = predict_quantiles(final_head, X_all)
pred_t_original = np.round(pred_all[:, 1] * t_std + t_mean, 1)
pred_t_lower_orig = np.round(pred_all[:, 0] * t_std + t_mean, 1)
pred_t_upper_orig = np.round(pred_all[:, 2] * t_std + t_mean, 1)

result_df = df.iloc[OPT_SEQ:].reset_index(drop=True).copy()
result_df['downstream_water_temp_sim'] = pred_t_original
result_df['watertemp_lower_95'] = pred_t_lower_orig
result_df['watertemp_upper_95'] = pred_t_upper_orig
result_df['period'] = ''
result_df.loc[result_df.index < n_train - OPT_SEQ, 'period'] = 'Training'
vs = n_train - OPT_SEQ; ve = n_train + n_val - OPT_SEQ
result_df.loc[(result_df.index >= vs) & (result_df.index < ve), 'period'] = 'Validation'
result_df.loc[result_df.index >= ve, 'period'] = 'Test'

#%% ===================== 7. One-step Evaluation =====================
periods = ['Training', 'Validation', 'Test']
metrics_cols = ['PBIAS(%)', 'RMSE', 'EHVD', 'ELVD', 'NSE', 'KGE', 'U95%']
table_t = PrettyTable(); table_t.field_names = ['Water Temp Metric'] + periods
for i, col in enumerate(metrics_cols):
    row = [col]
    for p in periods:
        mask = result_df['period'] == p
        row.append(calc_metrics(result_df.loc[mask, TARGET],
                                result_df.loc[mask, 'downstream_water_temp_sim'],
                                t_high_thresh, t_low_thresh)[i])
    table_t.add_row(row)
print("\n===== One-step: Water Temperature Performance =====")
print(table_t)
metrics_df = pd.DataFrame(index=metrics_cols)
for p in periods:
    mask = result_df['period'] == p
    metrics_df[f'{p}_WaterTemp'] = calc_metrics(
        result_df.loc[mask, TARGET], result_df.loc[mask, 'downstream_water_temp_sim'],
        t_high_thresh, t_low_thresh)
for p in periods:
    mask = result_df['period'] == p
    metrics_df.loc['CI_Coverage(%)', f'{p}_WaterTemp'] = calc_ci_coverage(
        result_df.loc[mask, TARGET], result_df.loc[mask, 'watertemp_lower_95'],
        result_df.loc[mask, 'watertemp_upper_95'])

result_df[['date', 'period', 'downstream_discharge', TARGET,
           'downstream_water_temp_sim', 'watertemp_lower_95',
           'watertemp_upper_95']].to_excel(
    f"{OUTPUT_DIR}/observed_simulated_comparison.xlsx", index=False)

#%% ===================== 8. Visualization =====================
# 8.1 Scatter plots
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
colors = {'Training': '#1f77b4', 'Validation': '#ff7f0e', 'Test': '#2ca02c'}
for j, p in enumerate(periods):
    ax = axes[j]; mask = result_df['period'] == p
    yt = result_df.loc[mask, TARGET]; yp = result_df.loc[mask, 'downstream_water_temp_sim']
    ax.scatter(yt, yp, s=8, alpha=0.5, color=colors[p])
    lo = min(yt.min(), yp.min()); hi = max(yt.max(), yp.max())
    ax.plot([lo, hi], [lo, hi], 'k--', lw=1)
    tm = calc_metrics(yt, yp, t_high_thresh, t_low_thresh)
    ax.set_title(f'{p} (KGE={tm[5]:.3f}, NSE={tm[4]:.3f})', fontsize=12)
    ax.set_xlabel('Observed (degC)'); ax.set_ylabel('Simulated (degC)'); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/scatter_1to1.png", dpi=300, bbox_inches='tight')
plt.close()

# 8.2 Edge attention seasonal variation
attn_df['month'] = pd.to_datetime(attn_df['date']).dt.month
m_attn = attn_df.groupby('month')[['Hydrological_connectivity_alpha_Q',
                                   'Thermal_connectivity_alpha_T']].mean()
fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.plot(m_attn.index, m_attn['Hydrological_connectivity_alpha_Q'], 'o-',
         label='Hydrological connectivity', color='#1f77b4', lw=2)
ax1.set_ylabel('Hydrological attention', fontsize=12, color='#1f77b4')
ax1.tick_params(axis='y', labelcolor='#1f77b4')
ax2 = ax1.twinx()
ax2.plot(m_attn.index, m_attn['Thermal_connectivity_alpha_T'], 's-',
         label='Thermal connectivity', color='#ff7f0e', lw=2)
ax2.set_ylabel('Thermal attention', fontsize=12, color='#ff7f0e')
ax2.tick_params(axis='y', labelcolor='#ff7f0e')
ax1.set_xlabel('Month', fontsize=12)
ax1.set_title('Seasonal variation of edge attention coefficients', fontsize=14)
ax1.set_xticks(range(1, 13)); ax1.grid(alpha=0.3)
fig.legend(loc='upper right', bbox_to_anchor=(0.88, 0.86))
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/attention_seasonal_variation.png", dpi=300, bbox_inches='tight')
plt.close()
m_attn.to_excel(f"{OUTPUT_DIR}/attention_seasonal_mean.xlsx")

# 8.3 Edge attention: pre-impoundment vs normal operation
attn_df['year'] = attn_df['date'].dt.year
pre_m = attn_df[attn_df['year'].between(1993, 2002)].groupby('month')[
    ['Hydrological_connectivity_alpha_Q', 'Thermal_connectivity_alpha_T']].mean()
norm_m = attn_df[attn_df['year'].between(2011, 2025)].groupby('month')[
    ['Hydrological_connectivity_alpha_Q', 'Thermal_connectivity_alpha_T']].mean()
compare_df = pd.DataFrame(index=range(1, 13)); compare_df.index.name = 'Month'
compare_df['Pre-impoundment_GAT-Q'] = pre_m['Hydrological_connectivity_alpha_Q']
compare_df['Pre-impoundment_GAT-T'] = pre_m['Thermal_connectivity_alpha_T']
compare_df['Normal-operation_GAT-Q'] = norm_m['Hydrological_connectivity_alpha_Q']
compare_df['Normal-operation_GAT-T'] = norm_m['Thermal_connectivity_alpha_T']
compare_df.to_excel(f"{OUTPUT_DIR}/edge_attention_period_comparison.xlsx")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ax = axes[0]
ax.plot(compare_df.index, compare_df['Pre-impoundment_GAT-Q'], 'o-',
        color='#1f77b4', label='Pre-impoundment (1993-2002)', lw=2)
ax.plot(compare_df.index, compare_df['Normal-operation_GAT-Q'], 's-',
        color='#d62728', label='Normal operation (2011-2025)', lw=2)
ax.set_xlabel('Month'); ax.set_ylabel(r'Hydrological connectivity ($\alpha_Q$)')
ax.set_title('GAT-Q Edge Attention'); ax.set_xticks(range(1, 13)); ax.legend(); ax.grid(alpha=0.3)
ax = axes[1]
ax.plot(compare_df.index, compare_df['Pre-impoundment_GAT-T'], 'o-',
        color='#1f77b4', label='Pre-impoundment (1993-2002)', lw=2)
ax.plot(compare_df.index, compare_df['Normal-operation_GAT-T'], 's-',
        color='#d62728', label='Normal operation (2011-2025)', lw=2)
ax.set_xlabel('Month'); ax.set_ylabel(r'Thermal connectivity ($\alpha_T$)')
ax.set_title('GAT-T Edge Attention'); ax.set_xticks(range(1, 13)); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/edge_attention_period_comparison.png", dpi=300, bbox_inches='tight')
plt.close()

# 8.4 95% CI plot (test)
test_df = result_df[result_df['period'] == 'Test'].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(test_df['date'], test_df[TARGET], 'k-', label='Observed', lw=1.5)
ax.plot(test_df['date'], test_df['downstream_water_temp_sim'], 'b-', label='Median', lw=1.0)
ax.fill_between(test_df['date'], test_df['watertemp_lower_95'],
                test_df['watertemp_upper_95'], alpha=0.2, color='blue', label='95% CI')
ax.set_ylabel('Water Temperature (degC)'); ax.set_xlabel('Date')
ax.set_title('GAT-only One-step Simulation with 95% CI (Test)')
ax.legend(fontsize=11); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/confidence_interval_95.png", dpi=300, bbox_inches='tight')
plt.close()

#%% ===================== 9. Iterative Rolling Simulation =====================
def run_rolling(start_idx, n_steps):
    """Independent iterative rolling; GAT embeddings recomputed each step from
    observed forcing, and the simulated median target is fed into history."""
    hist_mat, known_mat, _ = final_mats
    win = hist_mat[start_idx - OPT_SEQ:start_idx].copy()   # [L, 10]
    x_dim = OPT_SEQ * (N_KNOWN + 1) + N_KNOWN
    t_med, t_lo, t_hi = [], [], []
    for step in range(n_steps):
        t = start_idx + step
        # Recompute GAT embedding from observed forcing (standardized space)
        r = df_scaled.iloc[t]
        gq, gt, _, _ = compute_gat_single(
            gat_model, float(r['upstream_discharge']),
            float(r['upstream_water_temp']),
            float(r['reservoir_water_level']), float(r['water_level_change']))
        cur_known = np.array([
            float(r['air_temperature']), float(r['reservoir_water_level']),
            float(r['water_level_change']), float(r['upstream_discharge']),
            float(r['upstream_water_temp']), float(r['doy_sin']),
            float(r['doy_cos']), gq, gt], dtype=np.float32)
        x = np.empty(x_dim, dtype=np.float32)
        x[:OPT_SEQ * (N_KNOWN + 1)] = win.reshape(-1)
        x[OPT_SEQ * (N_KNOWN + 1):] = cur_known
        q = predict_quantiles(final_head, x[None, :])[0]
        t_lo.append(float(q[0])); t_med.append(float(q[1])); t_hi.append(float(q[2]))
        new_row = np.concatenate([cur_known, [np.float32(q[1])]])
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
    roll_pieces.append(res); print("done.")
roll_med = np.concatenate([r['t_med'] for r in roll_pieces])
roll_lo = np.concatenate([r['t_lo'] for r in roll_pieces])
roll_hi = np.concatenate([r['t_hi'] for r in roll_pieces])

result_df['downstream_water_temp_sim_rolling'] = np.round(roll_med * t_std + t_mean, 1)
result_df['watertemp_rolling_lower95'] = np.round(roll_lo * t_std + t_mean, 1)
result_df['watertemp_rolling_upper95'] = np.round(roll_hi * t_std + t_mean, 1)

print("\n===== Rolling: Water Temperature Performance =====")
roll_table = PrettyTable(); roll_table.field_names = ['Water Temp Metric'] + periods
for i, col in enumerate(metrics_cols):
    row = [col]
    for p in periods:
        mask = result_df['period'] == p
        row.append(calc_metrics(result_df.loc[mask, TARGET],
                                result_df.loc[mask, 'downstream_water_temp_sim_rolling'],
                                t_high_thresh, t_low_thresh)[i])
    roll_table.add_row(row)
print(roll_table)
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
with pd.ExcelWriter(f"{OUTPUT_DIR}/performance_metrics.xlsx") as writer:
    metrics_df.to_excel(writer, sheet_name="One-step")
    roll_metrics_df.to_excel(writer, sheet_name="Rolling")
result_df[['date', 'period', 'downstream_discharge', TARGET,
           'downstream_water_temp_sim_rolling', 'watertemp_rolling_lower95',
           'watertemp_rolling_upper95']].to_excel(
    f"{OUTPUT_DIR}/rolling_simulation_comparison.xlsx", index=False)

test_df = result_df[result_df['period'] == 'Test'].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(test_df['date'], test_df[TARGET], 'k-', label='Observed', lw=1.5)
ax.plot(test_df['date'], test_df['downstream_water_temp_sim'], 'b-', alpha=0.7,
        label='One-step simulation', lw=1.0)
ax.plot(test_df['date'], test_df['downstream_water_temp_sim_rolling'], 'r-', alpha=0.7,
        label='Rolling simulation', lw=1.0)
ax.fill_between(test_df['date'], test_df['watertemp_rolling_lower95'],
                test_df['watertemp_rolling_upper95'], alpha=0.15, color='red',
                label='Rolling 95% CI')
ax.set_ylabel('Water Temperature (degC)'); ax.set_xlabel('Date')
ax.set_title('GAT-only: One-step vs Rolling Simulation (Test)')
ax.legend(fontsize=11); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/rolling_vs_onestep.png", dpi=300, bbox_inches='tight')
plt.close()

#%% ==================== Succeed ====================
print(f"\nAll results saved to {OUTPUT_DIR}/")
