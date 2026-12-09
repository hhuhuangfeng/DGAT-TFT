"""
DGAT-TFT: A graph-based deep learning model for simulating daily water
temperature in reservoir-regulated rivers.

The pipeline comprises:
  1. Data loading and z-score standardization (training statistics only)
  2. Supervised pre-training of dual GAT encoders (hydrological and
     thermal connectivity) with physical consistency constraints
  3. Two-stage hierarchical grid search over GAT and TFT hyperparameters
  4. Final TFT training with composite MSE + pinball loss and two
     physics-informed regularization terms
  5. One-step and iterative rolling evaluation
  6. Interpretability export (edge attention, TFT variable importance)
  7. Counterfactual scenario simulation without reservoir regulation

See README.md for input data requirements and usage.
"""

#%% Load packages
import os
os.environ["LITLOGGER_DISABLED"] = "1"
os.environ["LIGHTNING_DISABLE_HELP_CHECKS"] = "1"
import shutil
import itertools
import warnings
import logging
import copy
for name in ["lightning", "lightning.pytorch", "lightning.fabric",
             "pytorch_lightning", "pytorch_forecasting"]:
    logging.getLogger(name).setLevel(logging.ERROR)
import numpy as np
import pandas as pd
import torch
torch.set_float32_matmul_precision('high')
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils import rnn as rnn_utils
from torch_geometric.nn import GATConv
from torch_geometric.data import Data, Batch
from sklearn.preprocessing import StandardScaler
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.metrics import QuantileLoss
from pytorch_forecasting.data import TorchNormalizer
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import EarlyStopping, Callback
from lightning.pytorch.loggers import CSVLogger
import matplotlib.pyplot as plt
from prettytable import PrettyTable
warnings.filterwarnings("ignore")
plt.rcParams['font.sans-serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False

#%% ===================== Training Configuration =====================
# Maximum TFT training epochs; use a small value (e.g., 50) for a quick test run
MAX_EPOCHS = 1000
# GAT pretraining hyperparameters (fixed across grid search)
GAT_PRETRAIN_EPOCHS = 200
GAT_PRETRAIN_PATIENCE = 20
GAT_PRETRAIN_BS = 128
GAT_PRETRAIN_LR = 5e-4
# Noise std injected into encoder target history during TFT training
# (standardized space). Set 0 to disable.
ENCODER_NOISE_STD = 0.05
# Set True to run two-stage grid search;
# False to skip grid search and train directly with default_params.
DO_GRID_SEARCH = True # True or False
# Max TFT retries for attention physical consistency (final model only).
# TFT self-attention should decrease with lag (higher on recent positions),
# consistent with water temperature autocorrelation structure.
MAX_TFT_ATTENTION_RETRIES = 20
# Weight for TFT self-attention monotonicity regularization.
# Adds a hinge penalty to the training loss that encourages higher
# attention on recent encoder positions (consistent with water
# temperature autocorrelation). Set 0 to disable.
ATTN_REG_WEIGHT = 0.1
# Weight and threshold for TFT variable selection regularization.
# Penalizes the maximum variable-selection weight across ALL encoder and
# decoder variables when it exceeds VAR_MAX_WEIGHT, preventing the model
# from over-relying on any single variable (e.g., gat_t_enc or the target's
# own history) and encouraging distributed use of exogenous drivers.
# This mitigates exposure bias in rolling simulation and improves
# robustness when individual features (e.g., GAT connectivity encodings)
# are uncertain under scenario conditions.
# Set VAR_REG_WEIGHT to 0 to disable.
VAR_REG_WEIGHT = 0.1
VAR_MAX_WEIGHT = 0.2

#%% ===================== Grid Search Config =====================
# Two-stage grid search:
#   Stage 1: GAT architecture params (gat_hidden_dim, gat_dropout)
#   Stage 2: TFT params, with GAT fixed from Stage 1
#            2a: core params (seq_len, hidden_size, lr)
#            2b: fine-tune params (attention_heads, dropout, batch_size)
default_params = {
    'seq_len': 30,
    'gat_hidden_dim': 16,
    'gat_heads': 1,
    'gat_dropout': 0.1,
    'tft_hidden_size': 64,
    'tft_attention_head_size': 2,
    'tft_dropout': 0.1,
    'tft_hidden_continuous_size': 16,
    'learning_rate': 5e-4,
    'batch_size': 64,
    'max_epochs': MAX_EPOCHS,
}

stage1_gat_grid = {
    'gat_hidden_dim': [8, 16, 32],
    'gat_dropout': [0.05, 0.1, 0.2],
}

stage2_tft_core_grid = {
    'seq_len': [15, 30, 60],
    'tft_hidden_size': [32, 64, 128],
    'learning_rate': [0.0002, 0.0005, 0.001],
}

stage2_tft_fine_grid = {
    'tft_attention_head_size': [1, 2, 4],
    'tft_dropout': [0.05, 0.1, 0.2],
    'tft_hidden_continuous_size': [8, 16, 32],
    'batch_size': [32, 64, 128],
}

#%% ===================== 0. Hyperparameters & Paths =====================
SEED = 42
DATA_PATH = "Input_Data.xlsx"
OUTPUT_DIR = "Results_DGAT_TFT"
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
df['group'] = 0

# DOY cyclical encoding
df['doy'] = df['date'].dt.dayofyear
df['doy_sin'] = np.sin(2 * np.pi * df['doy'] / 365.25)
df['doy_cos'] = np.cos(2 * np.pi * df['doy'] / 365.25)

# Year-based split
n_train = len(df[df['date'].dt.year.between(1993, 2019)])
n_val = len(df[df['date'].dt.year.between(2020, 2022)])
n_test = len(df[df['date'].dt.year.between(2023, 2025)])

feature_cols = [
    'air_temperature', 'reservoir_water_level', 'water_level_change',
    'upstream_discharge', 'upstream_water_temp',
    'downstream_discharge', 'downstream_water_temp'
]

# Standardize using training set only
scaler = StandardScaler()
scaler.fit(df.loc[:n_train - 1, feature_cols])
df_scaled = df.copy()
df_scaled[feature_cols] = scaler.transform(df[feature_cols])
df_scaled['doy_sin'] = df['doy_sin'].values
df_scaled['doy_cos'] = df['doy_cos'].values
# Save scaler parameters for reproducibility
pd.DataFrame({
    'Feature': feature_cols,
    'Mean': scaler.mean_,
    'Scale': scaler.scale_,
}).to_excel(f"{OUTPUT_DIR}/scaler_parameters.xlsx", index=False)

# Denormalization parameters for water temperature (TFT target)
t_mean = scaler.mean_[feature_cols.index('downstream_water_temp')]
t_std = scaler.scale_[feature_cols.index('downstream_water_temp')]

# Extreme event thresholds for water temperature (training set only)
train_obs = df.iloc[:n_train]
t_high_thresh = np.percentile(train_obs['downstream_water_temp'], 90)
t_low_thresh = np.percentile(train_obs['downstream_water_temp'], 10)
# Scenario constant: pre-impoundment mean water level (1993-2002)
pre_imp_mask = df['date'].dt.year.between(1993, 2002)
constant_wl_orig = float(df.loc[pre_imp_mask, 'reservoir_water_level'].mean())
constant_wlc_orig = 0.0
# Number of pre-impoundment timesteps (1993-2002, natural conditions)
n_pre_imp = int(pre_imp_mask.sum())

# ===================== Performance Metrics =====================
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
    """Percentage of observations falling within the 95% CI."""
    y_true = np.asarray(y_true)
    inside = (y_true >= np.asarray(y_lower)) & (y_true <= np.asarray(y_upper))
    return round(float(np.mean(inside)) * 100, 2)

# ===================== 2. Dual GAT Encoder =====================
class DualGATEncoder(nn.Module):
    """Dual parallel GAT encoders for hydrological and thermal connectivity.
    Graph: 2 nodes (upstream=0, downstream=1), directed edge 0->1 + self-loops.
    Node features (3-dim): [target_var, water_level, water_level_change].
    For the downstream node, target_var is set to 0 because the downstream
    discharge / water temperature is unknown at simulation time; the GAT must
    aggregate upstream information through attention to predict it.
    The edge attention coefficient on edge 0->1 (alpha_12) quantifies the
    hydrological / thermal connectivity strength.
    """
    def __init__(self, in_dim=3, hid_dim=16, heads=1, dropout=0.1):
        super().__init__()
        # add_self_loops=False: we manually include self-loops in edge_index,
        # which keeps the edge order [0->0, 0->1, 1->1] so that index 1 is
        # always the upstream->downstream edge (alpha_12).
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
        # x_q, x_t: [batch_size, 2, in_dim]
        edge_index = self.edge_index.to(x_q.device)
        bs = x_q.shape[0]
        batch_q = Batch.from_data_list([Data(x=x_q[i], edge_index=edge_index) for i in range(bs)])
        batch_t = Batch.from_data_list([Data(x=x_t[i], edge_index=edge_index) for i in range(bs)])
        h_q, (_, attn_q) = self.gat_q(batch_q.x, batch_q.edge_index,
                                       return_attention_weights=True)
        h_t, (_, attn_t) = self.gat_t(batch_t.x, batch_t.edge_index,
                                       return_attention_weights=True)
        # Extract downstream node representation (node index 1)
        h_q_down = h_q.view(bs, 2, -1)[:, 1, :]   # [bs, hid_dim]
        h_t_down = h_t.view(bs, 2, -1)[:, 1, :]   # [bs, hid_dim]
        gat_q = self.proj_q(h_q_down).squeeze(-1)  # [bs]
        gat_t = self.proj_t(h_t_down).squeeze(-1)  # [bs]
        # Attention on edge 0->1 is the second edge in edge_index (index 1).
        # Average across attention heads (works for heads=1 or heads>1;
        # consistent with concat=False which averages features across heads).
        attn_12_q = attn_q.view(bs, 3, -1)[:, 1, :].mean(dim=-1)
        attn_12_t = attn_t.view(bs, 3, -1)[:, 1, :].mean(dim=-1)
        return gat_q, gat_t, attn_12_q, attn_12_t

# ===================== GAT Pretraining Dataset =====================
class GATTimeDataset(Dataset):
    """Per-timestep graph dataset for GAT pretraining.
    Each sample is a 2-node graph at one time step. The downstream target
    slot is 0 (unknown), and the GAT is trained to predict the standardized
    downstream discharge / water temperature via MSE loss.
    """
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

# ===================== Stage 1: Pretrain GAT =====================
def pretrain_gat(params, seed=SEED):
    """Pretrain dual GAT encoders to predict downstream discharge / water temp.
    The GAT learns hydrological and thermal connectivity representations
    before the TFT is trained. Early stopping is based on validation MSE.
    Note: GAT-Q is still pretrained on discharge even though the TFT only
    predicts water temperature, because gat_q_enc provides hydrological
    connectivity information that helps water temperature simulation.
    """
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
    best_val = float('inf')
    wait = 0
    best_state = None
    history = {'epoch': [], 'train_loss': [], 'train_q_loss': [], 'train_t_loss': [],
               'val_loss': [], 'val_q_loss': [], 'val_t_loss': []}
    for epoch in range(GAT_PRETRAIN_EPOCHS):
        # Training
        model.train()
        for x_q, x_t, y_q, y_t in train_dl:
            x_q, x_t = x_q.to(DEVICE), x_t.to(DEVICE)
            y_q, y_t = y_q.to(DEVICE), y_t.to(DEVICE)
            pq, pt, _, _ = model(x_q, x_t)
            loss = F.mse_loss(pq, y_q) + F.mse_loss(pt, y_t)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        # Record average training loss for this epoch
        model.eval()
        train_loss_sum = 0.0
        train_q_sum = 0.0
        train_t_sum = 0.0
        train_n = 0
        with torch.no_grad():
            for x_q, x_t, y_q, y_t in train_dl:
                x_q, x_t = x_q.to(DEVICE), x_t.to(DEVICE)
                y_q, y_t = y_q.to(DEVICE), y_t.to(DEVICE)
                pq, pt, _, _ = model(x_q, x_t)
                lq = F.mse_loss(pq, y_q).item()
                lt = F.mse_loss(pt, y_t).item()
                train_loss_sum += lq + lt
                train_q_sum += lq
                train_t_sum += lt
                train_n += 1
        train_loss_epoch = train_loss_sum / train_n
        train_q_epoch = train_q_sum / train_n
        train_t_epoch = train_t_sum / train_n
        # Validation
        model.eval()
        vl = 0.0
        vl_q = 0.0
        vl_t = 0.0
        with torch.no_grad():
            for x_q, x_t, y_q, y_t in val_dl:
                x_q, x_t = x_q.to(DEVICE), x_t.to(DEVICE)
                y_q, y_t = y_q.to(DEVICE), y_t.to(DEVICE)
                pq, pt, _, _ = model(x_q, x_t)
                lq = F.mse_loss(pq, y_q).item()
                lt = F.mse_loss(pt, y_t).item()
                vl += lq + lt
                vl_q += lq
                vl_t += lt
        vl /= len(val_dl)
        vl_q /= len(val_dl)
        vl_t /= len(val_dl)
        history['epoch'].append(epoch + 1)
        history['train_loss'].append(train_loss_epoch)
        history['train_q_loss'].append(train_q_epoch)
        history['train_t_loss'].append(train_t_epoch)
        history['val_loss'].append(vl)
        history['val_q_loss'].append(vl_q)
        history['val_t_loss'].append(vl_t)
        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"    GAT epoch {epoch+1}/{GAT_PRETRAIN_EPOCHS}, "
                  f"val MSE: {vl:.6f}, best: {min(best_val, vl):.6f}", flush=True)
        if vl < best_val - 1e-5:
            best_val = vl
            wait = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= GAT_PRETRAIN_PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"  GAT pretraining: epoch {epoch+1}/{GAT_PRETRAIN_EPOCHS}, "
          f"best val MSE: {best_val:.6f}")
    return model, pd.DataFrame(history)

# ===================== Compute GAT Features for All Timesteps =====================
def compute_gat_features(model, df_s):
    """Run the pretrained GAT over all timesteps to obtain fixed connectivity
    encodings (gat_q, gat_t) and edge attention coefficients.
    Downstream node target slot is 0, consistent with pretraining.
    """
    model.eval()
    n = len(df_s)
    up_q = df_s['upstream_discharge'].values.astype(np.float32)
    up_t = df_s['upstream_water_temp'].values.astype(np.float32)
    wl = df_s['reservoir_water_level'].values.astype(np.float32)
    wlc = df_s['water_level_change'].values.astype(np.float32)
    x_q = torch.zeros(n, 2, 3, dtype=torch.float32)
    x_t = torch.zeros(n, 2, 3, dtype=torch.float32)
    x_q[:, 0, 0] = torch.from_numpy(up_q)
    x_q[:, 0, 1] = torch.from_numpy(wl)
    x_q[:, 0, 2] = torch.from_numpy(wlc)
    x_q[:, 1, 0] = 0.0
    x_q[:, 1, 1] = torch.from_numpy(wl)
    x_q[:, 1, 2] = torch.from_numpy(wlc)
    x_t[:, 0, 0] = torch.from_numpy(up_t)
    x_t[:, 0, 1] = torch.from_numpy(wl)
    x_t[:, 0, 2] = torch.from_numpy(wlc)
    x_t[:, 1, 0] = 0.0
    x_t[:, 1, 1] = torch.from_numpy(wl)
    x_t[:, 1, 2] = torch.from_numpy(wlc)
    gat_q, gat_t, attn_q, attn_t = [], [], [], []
    with torch.no_grad():
        for i in range(0, n, 512):
            xq = x_q[i:i+512].to(DEVICE)
            xt = x_t[i:i+512].to(DEVICE)
            gq, gt, aq, at = model(xq, xt)
            gat_q.append(gq.cpu())
            gat_t.append(gt.cpu())
            attn_q.append(aq.cpu())
            attn_t.append(at.cpu())
    return (torch.cat(gat_q).numpy(), torch.cat(gat_t).numpy(),
            torch.cat(attn_q).numpy(), torch.cat(attn_t).numpy())

# ===================== Compute GAT Features for a Single Timestep =====================
def compute_gat_single(model, upstream_q, upstream_t, wl, wlc):
    """Compute GAT connectivity encoding for one timestep.
    Used in rolling simulation where GAT features must be recomputed
    dynamically, and in scenario analysis where reservoir level or
    other forcing variables are modified (e.g., simulating natural
    flow conditions without reservoir regulation).
    Args:
        model: pretrained DualGATEncoder.
        upstream_q, upstream_t: standardized upstream discharge / water temp.
        wl, wlc: standardized reservoir water level / level change.
    Returns:
        (gat_q, gat_t, alpha_q, alpha_t) scalar connectivity encodings and
        edge attention coefficients in standardized space.
    """
    x_q = torch.tensor([[
        [upstream_q, wl, wlc],
        [0.0, wl, wlc]
    ]], dtype=torch.float32).to(DEVICE)
    x_t = torch.tensor([[
        [upstream_t, wl, wlc],
        [0.0, wl, wlc]
    ]], dtype=torch.float32).to(DEVICE)
    model.eval()
    with torch.no_grad():
        gq, gt, aq, at = model(x_q, x_t)
    return gq.item(), gt.item(), aq.item(), at.item()

# ============= Physical Consistency Check for GAT Attention =============
def check_gat_physical_consistency(gat_model, df_s, pre_imp_len):
    """Check physical consistency of GAT edge attention on pre-impoundment data.

    Under natural conditions (1993-2002, before TGR impoundment), both
    hydrological and thermal connectivity should be stronger during the
    flood season (May-Oct) when natural flood pulses propagate downstream,
    and the two connectivity measures should be positively correlated.

    Args:
        gat_model: pretrained DualGATEncoder.
        df_s: standardized dataframe (must contain 'date' column).
        pre_imp_len: number of pre-impoundment timesteps (from start).
    Returns:
        (passed, details): bool and dict of diagnostic values.
    """
    _, _, aq, at = compute_gat_features(gat_model, df_s.iloc[:pre_imp_len])
    months = df_s.iloc[:pre_imp_len]['date'].dt.month.values
    flood_mask = (months >= 5) & (months <= 10)

    aq_flood = float(np.mean(aq[flood_mask]))
    aq_nonflood = float(np.mean(aq[~flood_mask]))
    at_flood = float(np.mean(at[flood_mask]))
    at_nonflood = float(np.mean(at[~flood_mask]))

    if len(aq) > 1 and np.std(aq) > 1e-12 and np.std(at) > 1e-12:
        corr = float(np.corrcoef(aq, at)[0, 1])
    else:
        corr = 0.0

    cond_q = aq_flood > aq_nonflood
    cond_t = at_flood > at_nonflood
    cond_corr = corr > 0.0
    passed = cond_q and cond_t and cond_corr

    details = {
        'aq_flood': aq_flood, 'aq_nonflood': aq_nonflood,
        'at_flood': at_flood, 'at_nonflood': at_nonflood,
        'correlation': corr,
        'cond_q_higher_in_flood': cond_q,
        'cond_t_higher_in_flood': cond_t,
        'cond_positive_corr': cond_corr,
    }
    return passed, details


def pretrain_gat_with_check(params, max_retries=50, label="GAT"):
    """Pretrain GAT with physical consistency constraint.

    Retries with incremented random seeds until the learned edge attention
    coefficients satisfy the physical consistency criteria on pre-impoundment
    data. See check_gat_physical_consistency() for the three criteria.

    Args:
        params: parameter dict.
        max_retries: maximum attempts; None for infinite retry.
        label: label for progress printing.
    Returns:
        (gat_model, gat_history, seed_used, details) on success;
        (None, None, last_seed, details) if max_retries exhausted.
    """
    attempt = 0
    while True:
        attempt += 1
        trial_seed = SEED + attempt - 1
        retry_str = f"/{max_retries}" if max_retries is not None else ""
        print(f"\n  [{label}] GAT pretraining attempt {attempt}{retry_str} "
              f"(seed={trial_seed})...", flush=True)
        gat_model, gat_history = pretrain_gat(params, seed=trial_seed)
        passed, details = check_gat_physical_consistency(
            gat_model, df_scaled, n_pre_imp)
        print(f"  [{label}] Physical consistency [{'PASSED' if passed else 'FAILED'}]: "
              f"alpha_Q flood={details['aq_flood']:.4f} > non-flood={details['aq_nonflood']:.4f} "
              f"[{'OK' if details['cond_q_higher_in_flood'] else 'X'}] | "
              f"alpha_T flood={details['at_flood']:.4f} > non-flood={details['at_nonflood']:.4f} "
              f"[{'OK' if details['cond_t_higher_in_flood'] else 'X'}] | "
              f"r(Q,T)={details['correlation']:.4f} "
              f"[{'OK' if details['cond_positive_corr'] else 'X'}]")
        if passed:
            return gat_model, gat_history, trial_seed, details
        if max_retries is not None and attempt >= max_retries:
            print(f"  [{label}] WARNING: Physical consistency not achieved after "
                  f"{max_retries} attempts. This GAT configuration is rejected.")
            return None, None, trial_seed, details

# ============= Physical Consistency Check for TFT Attention =============
def check_tft_attention_consistency(tft_model, train_ds, df_exp, params):
    """Check that TFT self-attention is higher on recent encoder positions.

    Water temperature autocorrelation decreases with lag, 
    so recent observations carry more predictive information.
    The TFT attention weights should therefore increase with recency.

    Args:
        tft_model: trained TemporalFusionTransformer.
        train_ds: TimeSeriesDataSet used for training.
        df_exp: dataframe with gat_q_enc / gat_t_enc columns.
        params: parameter dict.
    Returns:
        (passed, details): bool and dict of diagnostic values.
    """
    seq_len = int(params['seq_len'])
    check_ds = TimeSeriesDataSet.from_dataset(
        train_ds, df_exp.iloc[:n_train],
        min_prediction_idx=seq_len, stop_randomization=True)
    check_dl = check_ds.to_dataloader(
        train=False, batch_size=int(params['batch_size']), num_workers=0)
    raw = tft_model.predict(check_dl, mode="raw", trainer_kwargs=dict(
        logger=False, enable_progress_bar=False, enable_model_summary=False,
        enable_checkpointing=False, accelerator="auto"))
    interp = tft_model.interpret_output(raw, reduction="none")
    attn_w = interp['attention'].cpu().numpy()
    # Handle potential head dimension: [n_samples, (n_heads), seq_len]
    if attn_w.ndim == 3:
        attn_w = attn_w.mean(axis=1)
    attn_mean = np.nanmean(attn_w, axis=0)  # [seq_len], index 0=oldest
    # Recency index: 0 = oldest, seq_len-1 = newest
    recency = np.arange(seq_len, dtype=np.float64)
    if np.std(attn_mean) > 1e-12:
        corr = float(np.corrcoef(recency, attn_mean)[0, 1])
    else:
        corr = 0.0
    passed = corr > 0.0
    # Variable selection weights (diagnostic): report max weight in
    # encoder and decoder to verify the var_max_weight cap is effective.
    enc_imp = interp["encoder_variables"].cpu().numpy()  # [n_samples, n_enc_vars]
    dec_imp = interp["decoder_variables"].cpu().numpy()  # [n_samples, n_dec_vars]
    enc_max_weight = float(enc_imp.mean(axis=0).max())
    dec_max_weight = float(dec_imp.mean(axis=0).max())
    enc_max_name = list(tft_model.encoder_variables)[int(enc_imp.mean(axis=0).argmax())]
    dec_max_name = list(tft_model.decoder_variables)[int(dec_imp.mean(axis=0).argmax())]
    details = {
        'attention_mean': attn_mean,
        'recency_corr': corr,
        'attention_newest': float(attn_mean[-1]),
        'attention_oldest': float(attn_mean[0]),
        'enc_max_weight': enc_max_weight,
        'enc_max_var': enc_max_name,
        'dec_max_weight': dec_max_weight,
        'dec_max_var': dec_max_name,
    }
    del raw, interp, attn_w, check_ds, check_dl
    torch.cuda.empty_cache()
    return passed, details

# ============= Custom Loss: MSE + quantile_weight * Quantile Loss ============
class MSEQuantileLoss(QuantileLoss):
    def __init__(self, quantiles=(0.025, 0.5, 0.975), quantile_weight=1.0):
        super().__init__(quantiles=quantiles)
        self.quantile_weight = quantile_weight

    def loss(self, y_pred, y_true):
        # y_pred: [B, T, n_quantiles], y_true: [B, T] (single target, 2D)
        # Use y_pred[..., 1] (not [..., 1:2]) to match y_true's 2D shape;
        # [..., 1:2] would be 3D [B, T, 1] and broadcast incorrectly.
        mse = F.mse_loss(y_pred[..., 1], y_true)
        q_loss = super().loss(y_pred, y_true)
        return mse + self.quantile_weight * q_loss

# ============= Physics-informed TFT with attention regularization =============
class DGATTFT(TemporalFusionTransformer):
    """TFT with dual physics-informed regularization.

    Two hinge penalties are added to the training loss:

    1. Attention monotonicity regularization: encourages encoder
       self-attention to increase with recency (higher weight on recent
       lags), consistent with the autocorrelation structure of water
       temperature.

    2. Variable selection regularization: penalizes the maximum
       variable-selection weight across ALL encoder and decoder variables
       when it exceeds var_max_weight, preventing any single variable
       (e.g., gat_t_enc or the target's own history) from dominating
       the prediction. This encourages distributed reliance on exogenous
       drivers, mitigates exposure bias during rolling simulation, and
       improves robustness when individual features are uncertain under
       scenario conditions.

    Both penalties are active during training only (not validation or
    inference). The post-training checks serve as hard selection criteria.
    """

    def __init__(self, attn_reg_weight=0.1, var_reg_weight=0.1,
                 var_max_weight=0.20, **kwargs):
        super().__init__(**kwargs)
        self.attn_reg_weight = float(attn_reg_weight)
        self.var_reg_weight = float(var_reg_weight)
        self.var_max_weight = float(var_max_weight)

    def step(self, x, y, batch_idx, **kwargs):
        """Override base step to add attention monotonicity penalty."""
        # Pack y for variable decoder lengths (same logic as base class)
        if (x["decoder_lengths"] < x["decoder_lengths"].max()).any():
            if isinstance(y[0], (list, tuple)):
                y = (
                    [rnn_utils.pack_padded_sequence(
                        yp, lengths=x["decoder_lengths"].cpu(),
                        batch_first=True, enforce_sorted=False)
                     for yp in y[0]],
                    y[1],
                )
            else:
                y = (
                    rnn_utils.pack_padded_sequence(
                        y[0], lengths=x["decoder_lengths"].cpu(),
                        batch_first=True, enforce_sorted=False),
                    y[1],
                )

        # Forward pass
        out = self(x, **kwargs)
        prediction = out["prediction"]

        if not self.predicting:
            # Standard prediction loss (MSE + Quantile)
            loss = self.loss(prediction, y)
            # Attention monotonicity regularization (training only)
            if self.training and self.attn_reg_weight > 0:
                enc_attn = out["encoder_attention"]
                # Raw shape: [batch, decoder_len, n_heads, encoder_len]
                # With max_prediction_length=1, decoder_len=1.
                # Squeeze to [batch, n_heads, encoder_len].
                if enc_attn.dim() == 4:
                    enc_attn = enc_attn[:, 0]
                # Hinge loss: penalize an older position having higher
                # attention than the adjacent newer position.
                # Index 0 = oldest, index -1 = newest.
                penalty = F.relu(
                    enc_attn[..., :-1] - enc_attn[..., 1:]
                ).mean()
                loss = loss + self.attn_reg_weight * penalty

            # Variable selection regularization (training only):
            # penalize ANY variable (encoder or decoder) whose mean
            # selection weight exceeds var_max_weight, preventing
            # over-reliance on a single variable.
            if self.training and self.var_reg_weight > 0:
                # Encoder variable weights:
                # out["encoder_variables"] [B, enc_len, 1, n_enc_vars]
                enc_w = out["encoder_variables"]
                if enc_w.dim() == 4:
                    enc_w = enc_w.squeeze(-2)  # [B, enc_len, n_enc_vars]
                # Mean over batch & time, then max across variables
                enc_max = enc_w.mean(dim=(0, 1)).max()
                enc_penalty = F.relu(enc_max - self.var_max_weight)
                # Decoder variable weights:
                # out["decoder_variables"] [B, dec_len, 1, n_dec_vars]
                dec_w = out["decoder_variables"]
                if dec_w.dim() == 4:
                    dec_w = dec_w.squeeze(-2)  # [B, dec_len, n_dec_vars]
                dec_max = dec_w.mean(dim=(0, 1)).max()
                dec_penalty = F.relu(dec_max - self.var_max_weight)
                loss = loss + self.var_reg_weight * (enc_penalty + dec_penalty)
        else:
            loss = None

        if loss is not None and loss.device.type == "mps":
            loss.requires_grad_(True)
        self.log(
            f"{self.current_stage}_loss",
            loss.detach() if loss is not None else loss,
            on_step=self.training,
            on_epoch=True,
            prog_bar=True,
            batch_size=len(x["decoder_target"]),
        )
        log = {"loss": loss, "n_samples": x["decoder_lengths"].size(0)}
        return log, out

# ===================== Training Callback: Encoder Target Noise =====================
class EncoderTargetNoise(Callback):
    """Inject Gaussian noise into the encoder target column during training.

    Teacher forcing trains the model on exact observed target history, but
    rolling simulation feeds back its own (imperfect) predictions. This
    exposure bias causes errors to compound, especially during warming
    periods where the model under-predicts peaks because it trusts the
    lagging simulated history more than the rising air temperature.

    Adding noise to the encoder target history teaches the model to stay
    robust to imperfect history and rely more on exogenous forcing.
    Only the encoder_cont target column is noised; decoder targets (loss)
    remain clean. Active only during training, not validation or inference.
    """
    def __init__(self, col_idx, noise_std=0.1):
        super().__init__()
        self.col_idx = int(col_idx)
        self.noise_std = float(noise_std)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if self.noise_std <= 0.0:
            return
        x = batch[0]
        cont = x['encoder_cont']
        with torch.no_grad():
            noise = torch.randn(
                cont.size(0), cont.size(1), 1,
                device=cont.device, dtype=cont.dtype,
            ) * self.noise_std
            cont[:, :, self.col_idx:self.col_idx + 1] += noise

# ===================== Stage 2: Build TFT Dataset & Model =====================
def build_tft(df_exp, params):
    """Build TimeSeriesDataSet and TemporalFusionTransformer with fixed GAT features.
    Single-target: downstream water temperature only.
    GAT features (gat_q_enc, gat_t_enc) are in known_reals because they can be
    computed for future timesteps from upstream variables and reservoir level,
    which are known in advance. gat_q_enc provides hydrological connectivity
    information even though discharge is not predicted by the TFT.
    Downstream discharge is NOT used as a TFT input, keeping the model
    independent of downstream discharge for cleaner rolling simulation and
    scenario analysis.
    """
    seq_len = int(params['seq_len'])
    tft_hidden_size = int(params['tft_hidden_size'])
    tft_attention_head_size = int(params['tft_attention_head_size'])
    tft_dropout = params['tft_dropout']
    tft_hidden_cont = int(params['tft_hidden_continuous_size'])
    lr = params['learning_rate']
    batch_size = int(params['batch_size'])

    known_reals = ['air_temperature', 'reservoir_water_level', 'water_level_change',
                   'upstream_discharge', 'upstream_water_temp', 'doy_sin', 'doy_cos',
                   'gat_q_enc', 'gat_t_enc']
    unknown_reals = ['downstream_water_temp']
    target = 'downstream_water_temp'
    target_normalizer = TorchNormalizer(method='identity', center=False)

    # Training data: training period only (no validation leakage)
    train_df = df_exp.iloc[:n_train]
    train_val_df = df_exp.iloc[:n_train + n_val]
    train_dataset = TimeSeriesDataSet(
        train_df, time_idx="time_idx", target=target, group_ids=["group"],
        max_encoder_length=seq_len, max_prediction_length=1,
        time_varying_known_reals=known_reals, time_varying_unknown_reals=unknown_reals,
        target_normalizer=target_normalizer,
    )
    train_dl = train_dataset.to_dataloader(train=True, batch_size=batch_size, num_workers=0)
    val_dataset = TimeSeriesDataSet.from_dataset(
        train_dataset, train_val_df, min_prediction_idx=n_train, stop_randomization=True)
    val_dl = val_dataset.to_dataloader(train=False, batch_size=batch_size, num_workers=0)

    tft = DGATTFT.from_dataset(
        train_dataset,
        learning_rate=lr, hidden_size=tft_hidden_size,
        attention_head_size=tft_attention_head_size, dropout=tft_dropout,
        hidden_continuous_size=tft_hidden_cont,
        loss=MSEQuantileLoss(quantiles=(0.025, 0.5, 0.975), quantile_weight=1.0),
        log_interval=10, reduce_on_plateau_patience=4,
        attn_reg_weight=ATTN_REG_WEIGHT,
        var_reg_weight=VAR_REG_WEIGHT,
        var_max_weight=VAR_MAX_WEIGHT,
    )
    return tft, train_dl, val_dl, train_dataset, known_reals

# ===================== TFT Training and Evaluation =====================
def train_tft_and_evaluate(df_exp, params):
    """Train TFT with fixed GAT features and evaluate on validation set.

    Used in Stage 2 of grid search where GAT features are pre-computed
    and only TFT hyperparameters are varied.

    Args:
        df_exp: dataframe with gat_q_enc / gat_t_enc columns.
        params: parameter dict (TFT-related keys used).
    Returns:
        dict of validation metrics.
    """
    set_seed(SEED)
    max_epochs = int(params['max_epochs'])

    tft, train_dl, val_dl, train_ds, _ = build_tft(df_exp.copy(), params)
    early_stop = EarlyStopping(monitor="val_loss", min_delta=1e-5, patience=20, mode="min")
    noise_cb = EncoderTargetNoise(
        col_idx=train_ds.reals.index('downstream_water_temp'),
        noise_std=ENCODER_NOISE_STD)
    trainer = Trainer(
        max_epochs=max_epochs, accelerator="auto", gradient_clip_val=0.1,
        callbacks=[early_stop, noise_cb], logger=False, enable_checkpointing=False,
        enable_progress_bar=True, enable_model_summary=False,
    )
    trainer.fit(tft, train_dataloaders=train_dl, val_dataloaders=val_dl)
    print(f"  TFT trained {trainer.current_epoch + 1} epochs "
          f"(early stop: {early_stop.wait_count >= early_stop.patience})")

    # Validation simulation (median = point estimate)
    raw = tft.predict(val_dl, mode="raw", trainer_kwargs=dict(
        logger=False, enable_progress_bar=False, enable_model_summary=False,
        enable_checkpointing=False, accelerator="auto"))
    # Single target: raw['prediction'] is a tensor [n, 1, 3]
    pred_t = raw['prediction'].cpu().numpy()[..., 1].flatten()
    pred_t_val = np.round(pred_t * t_std + t_mean, 1)

    val_obs = df.iloc[n_train:n_train + n_val].reset_index(drop=True)
    obs_t = val_obs['downstream_water_temp'].values

    tm = calc_metrics(obs_t, pred_t_val, t_high_thresh, t_low_thresh)
    result = {
        'val_kge_t': tm[5],
        'val_pbias_t': tm[0], 'val_rmse_t': tm[1], 'val_ehvd_t': tm[2],
        'val_elvd_t': tm[3], 'val_nse_t': tm[4], 'val_u95_t': tm[6],
    }
    del tft, trainer
    torch.cuda.empty_cache()
    return result

# ===================== Grid Search =====================
if DO_GRID_SEARCH:
    # ===================== Stage 1: GAT Parameter Search =====================
    print("=" * 60)
    print("STAGE 1: GAT Parameter Search (physical consistency constrained)")
    print("=" * 60)
    s1_keys = list(stage1_gat_grid.keys())
    s1_combos = list(itertools.product(*stage1_gat_grid.values()))
    s1_total = len(s1_combos)
    print(f"Total combinations: {s1_total}")
    s1_results = []
    for s1_idx, combo in enumerate(s1_combos, 1):
        params = default_params.copy()
        for k, v in zip(s1_keys, combo):
            params[k] = v
        disp = {k: params[k] for k in s1_keys}
        print(f"\n[{s1_idx}/{s1_total}] Testing GAT params {disp} ...", flush=True)

        # Pretrain GAT with physical consistency check (max 50 retries)
        gat_model, _, trial_seed, details = pretrain_gat_with_check(
            params, max_retries=50, label="Stage1")
        if gat_model is None:
            # Rejected: physical consistency not achievable with this config
            res = {
                'val_kge_t': -999.0, 'val_pbias_t': 0.0, 'val_rmse_t': 999.0,
                'val_ehvd_t': 999.0, 'val_elvd_t': 999.0, 'val_nse_t': -999.0,
                'val_u95_t': 999.0,
                'gat_phys_consistency': 'FAILED', 'gat_seed': trial_seed,
                'gat_alpha_q_flood': round(details['aq_flood'], 6),
                'gat_alpha_q_nonflood': round(details['aq_nonflood'], 6),
                'gat_alpha_t_flood': round(details['at_flood'], 6),
                'gat_alpha_t_nonflood': round(details['at_nonflood'], 6),
                'gat_alpha_qt_corr': round(details['correlation'], 6),
            }
            res.update(params)
            s1_results.append(res)
            print(f"  KGE(T): REJECTED (physical consistency not achieved)")
            continue

        # Compute fixed GAT features for all timesteps
        gq, gt, _, _ = compute_gat_features(gat_model, df_scaled)
        df_exp = df_scaled.copy()
        df_exp['gat_q_enc'] = gq
        df_exp['gat_t_enc'] = gt
        del gat_model
        torch.cuda.empty_cache()

        # Train TFT with default TFT params to evaluate GAT quality
        res = train_tft_and_evaluate(df_exp, params)
        res.update(params)
        res['gat_phys_consistency'] = 'PASSED'
        res['gat_seed'] = trial_seed
        res['gat_alpha_q_flood'] = round(details['aq_flood'], 6)
        res['gat_alpha_q_nonflood'] = round(details['aq_nonflood'], 6)
        res['gat_alpha_t_flood'] = round(details['at_flood'], 6)
        res['gat_alpha_t_nonflood'] = round(details['at_nonflood'], 6)
        res['gat_alpha_qt_corr'] = round(details['correlation'], 6)
        s1_results.append(res)
        print(f"  KGE(T): {res['val_kge_t']:.6f}")

    s1_df = pd.DataFrame(s1_results)
    s1_df.to_excel(f"{OUTPUT_DIR}/grid_search_stage1_gat_results.xlsx", index=False)
    # Select best GAT params (exclude rejected combos)
    valid_s1 = s1_df[s1_df['val_kge_t'] > -999]
    if len(valid_s1) == 0:
        raise RuntimeError("All GAT parameter combinations failed the physical "
                           "consistency check. Adjust GAT hyperparameters.")
    best_s1_idx = valid_s1['val_kge_t'].idxmax()
    best_gat_params = {k: valid_s1.loc[best_s1_idx, k] for k in s1_keys}
    print("\nStage 1 Best GAT params:", best_gat_params)
    print(f"  KGE(water temp): {valid_s1.loc[best_s1_idx, 'val_kge_t']:.6f}")

    # ===================== Stage 2: TFT Parameter Search =====================
    print("\n" + "=" * 60)
    print("STAGE 2: TFT Parameter Search (GAT fixed from Stage 1)")
    print("=" * 60)

    # Pretrain GAT once with best GAT params (infinite retry for physical consistency)
    base_params = default_params.copy()
    base_params.update(best_gat_params)
    gat_model, _, s2_gat_seed, _ = pretrain_gat_with_check(
        base_params, max_retries=None, label="Stage2")
    gq, gt, _, _ = compute_gat_features(gat_model, df_scaled)
    df_exp_fixed = df_scaled.copy()
    df_exp_fixed['gat_q_enc'] = gq
    df_exp_fixed['gat_t_enc'] = gt
    del gat_model
    torch.cuda.empty_cache()
    print(f"\n  GAT fixed (seed={s2_gat_seed}). GAT features computed once for all "
          f"TFT experiments.")

    # ----- Stage 2a: Core TFT parameters -----
    print("\n" + "-" * 60)
    print("STAGE 2a: Core TFT Parameter Search")
    print("-" * 60)
    s2a_keys = list(stage2_tft_core_grid.keys())
    s2a_combos = list(itertools.product(*stage2_tft_core_grid.values()))
    s2a_total = len(s2a_combos)
    print(f"Total combinations: {s2a_total}")
    s2a_results = []
    for s2a_idx, combo in enumerate(s2a_combos, 1):
        params = base_params.copy()
        for k, v in zip(s2a_keys, combo):
            params[k] = v
        disp = {k: params[k] for k in s2a_keys}
        print(f"\n[{s2a_idx}/{s2a_total}] Testing TFT core params {disp} ...", flush=True)
        res = train_tft_and_evaluate(df_exp_fixed, params)
        res.update(params)
        s2a_results.append(res)
        print(f"KGE(T): {res['val_kge_t']:.6f}")

    s2a_df = pd.DataFrame(s2a_results)
    s2a_df.to_excel(f"{OUTPUT_DIR}/grid_search_stage2a_tft_core_results.xlsx", index=False)
    best_s2a_idx = s2a_df['val_kge_t'].idxmax()
    best_core_params = {k: s2a_df.loc[best_s2a_idx, k] for k in s2a_keys}
    print("\nStage 2a Best TFT core params:", best_core_params)
    print(f"  KGE(water temp): {s2a_df.loc[best_s2a_idx, 'val_kge_t']:.6f}")

    # ----- Stage 2b: Fine-tuning TFT parameters -----
    print("\n" + "-" * 60)
    print("STAGE 2b: Fine-tuning TFT Parameter Search")
    print("-" * 60)
    core_params = base_params.copy()
    core_params.update(best_core_params)
    s2b_keys = list(stage2_tft_fine_grid.keys())
    s2b_combos = list(itertools.product(*stage2_tft_fine_grid.values()))
    s2b_total = len(s2b_combos)
    print(f"Total combinations: {s2b_total}")
    s2b_results = []
    for s2b_idx, combo in enumerate(s2b_combos, 1):
        params = core_params.copy()
        for k, v in zip(s2b_keys, combo):
            params[k] = v
        disp = {k: params[k] for k in s2b_keys}
        print(f"\n[{s2b_idx}/{s2b_total}] Testing TFT fine params {disp} ...", flush=True)
        res = train_tft_and_evaluate(df_exp_fixed, params)
        res.update(params)
        s2b_results.append(res)
        print(f"KGE(T): {res['val_kge_t']:.6f}")

    s2b_df = pd.DataFrame(s2b_results)
    s2b_df.to_excel(f"{OUTPUT_DIR}/grid_search_stage2b_tft_fine_results.xlsx", index=False)
    best_s2b_idx = s2b_df['val_kge_t'].idxmax()
    best_fine_params = {k: s2b_df.loc[best_s2b_idx, k] for k in s2b_keys}
    print("\nStage 2b Best TFT fine params:", best_fine_params)
    print(f"  KGE(water temp): {s2b_df.loc[best_s2b_idx, 'val_kge_t']:.6f}")

    # Assemble global best parameters
    best_params = default_params.copy()
    best_params.update(best_gat_params)
    best_params.update(best_core_params)
    best_params.update(best_fine_params)
    print("\nGlobal Best Parameters:")
    for k, v in best_params.items():
        print(f"  {k}: {v}")
    # Save combined grid search results
    pd.concat([s1_df, s2a_df, s2b_df], ignore_index=True).to_excel(
        f"{OUTPUT_DIR}/grid_search_full_results.xlsx", index=False)
else:
    best_params = default_params.copy()
    print("\n" + "=" * 60)
    print("Grid search skipped. Using default parameters:")
    print("=" * 60)
    for k, v in best_params.items():
        print(f"  {k}: {v}")

# ===================== Final Model Training =====================
print("\n" + "=" * 60)
print("Training Final Model with Optimal Parameters")
print("=" * 60)
set_seed(SEED)
OPT_EPOCHS = int(best_params['max_epochs'])

# Final GAT pretraining with physical consistency constraint (infinite retry)
gat_model, gat_history, final_gat_seed, gat_check = pretrain_gat_with_check(
    best_params, max_retries=None, label="Final")
gq_all, gt_all, attn_q_all, attn_t_all = compute_gat_features(gat_model, df_scaled)
df_exp = df_scaled.copy()
df_exp['gat_q_enc'] = gq_all
df_exp['gat_t_enc'] = gt_all

# Final TFT training with attention physical consistency check
tft_attempt = 0
tft_check = None
while True:
    tft_attempt += 1
    tft_seed = SEED + tft_attempt - 1
    print(f"\nTFT training attempt {tft_attempt}/{MAX_TFT_ATTENTION_RETRIES} "
          f"(seed={tft_seed})...", flush=True)
    set_seed(tft_seed)
    tft, train_dl, val_dl, train_dataset, known_reals = build_tft(df_exp, best_params)
    print(f"Final TFT parameters: {tft.size()/1e3:.1f}k")
    early_stop = EarlyStopping(monitor="val_loss", min_delta=1e-5, patience=20, mode="min")
    noise_cb = EncoderTargetNoise(
        col_idx=train_dataset.reals.index('downstream_water_temp'),
        noise_std=ENCODER_NOISE_STD)
    csv_logger = CSVLogger(save_dir=OUTPUT_DIR, name="training_logs")
    trainer = Trainer(
        max_epochs=OPT_EPOCHS, accelerator="auto", gradient_clip_val=0.1,
        callbacks=[early_stop, noise_cb], logger=csv_logger, enable_checkpointing=False,
        enable_progress_bar=True, enable_model_summary=False,
    )
    trainer.fit(tft, train_dataloaders=train_dl, val_dataloaders=val_dl)

    # Check TFT attention physical consistency
    passed, tft_check = check_tft_attention_consistency(
        tft, train_dataset, df_exp, best_params)
    print(f"  TFT attention consistency [{'PASSED' if passed else 'FAILED'}]: "
          f"r(recency,attention)={tft_check['recency_corr']:.4f}, "
          f"attn(newest)={tft_check['attention_newest']:.4f}, "
          f"attn(oldest)={tft_check['attention_oldest']:.4f}")
    print(f"  Variable selection max weights: "
          f"enc={tft_check['enc_max_weight']:.4f} ({tft_check['enc_max_var']}), "
          f"dec={tft_check['dec_max_weight']:.4f} ({tft_check['dec_max_var']})")
    if passed:
        break
    if tft_attempt >= MAX_TFT_ATTENTION_RETRIES:
        print(f"  WARNING: TFT attention consistency not achieved after "
              f"{MAX_TFT_ATTENTION_RETRIES} attempts. Using last model.")
        break
    # Clean up before retry
    del tft, trainer
    torch.cuda.empty_cache()
print()
print("Final model training completed.")

# Save trained DGAT-TFT for later scenario analysis
MODEL_SAVE_PATH = f"{OUTPUT_DIR}/dgattft_model.pt"
torch.save({
    'gat_state_dict': gat_model.state_dict(),
    'tft_state_dict': tft.state_dict(),
    'scaler': scaler,
    't_mean': t_mean,
    't_std': t_std,
    't_high_thresh': t_high_thresh,
    't_low_thresh': t_low_thresh,
    'best_params': best_params,
    'opt_seq': int(best_params['seq_len']),
    'feature_cols': feature_cols,
    'known_reals': known_reals,
    'gat_config': {
        'in_dim': 3,
        'hid_dim': int(best_params['gat_hidden_dim']),
        'heads': int(best_params['gat_heads']),
        'dropout': best_params['gat_dropout'],
    },
}, MODEL_SAVE_PATH)
print(f"Trained DGAT-TFT saved to {MODEL_SAVE_PATH}")
# Save best parameters for reference
pd.DataFrame([best_params]).to_excel(f"{OUTPUT_DIR}/best_parameters.xlsx", index=False)
# Save GAT pretraining loss history
gat_history.to_excel(f"{OUTPUT_DIR}/gat_pretraining_history.xlsx", index=False)
# Save training metadata
meta_rows = [
    {'Item': 'SEED', 'Value': SEED},
    {'Item': 'ENCODER_NOISE_STD', 'Value': ENCODER_NOISE_STD},
    {'Item': 'GAT_PRETRAIN_EPOCHS (max)', 'Value': GAT_PRETRAIN_EPOCHS},
    {'Item': 'GAT_PRETRAIN_LR', 'Value': GAT_PRETRAIN_LR},
    {'Item': 'GAT_PRETRAIN_BS', 'Value': GAT_PRETRAIN_BS},
    {'Item': 'GAT seed used', 'Value': final_gat_seed},
    {'Item': 'GAT physical consistency', 'Value': 'PASSED'},
    {'Item': 'GAT alpha_Q flood mean (pre-imp)', 'Value': round(gat_check['aq_flood'], 6)},
    {'Item': 'GAT alpha_Q non-flood mean (pre-imp)', 'Value': round(gat_check['aq_nonflood'], 6)},
    {'Item': 'GAT alpha_T flood mean (pre-imp)', 'Value': round(gat_check['at_flood'], 6)},
    {'Item': 'GAT alpha_T non-flood mean (pre-imp)', 'Value': round(gat_check['at_nonflood'], 6)},
    {'Item': 'GAT alpha_Q-alpha_T corr (pre-imp)', 'Value': round(gat_check['correlation'], 6)},
    {'Item': 'GAT actual epochs', 'Value': len(gat_history)},
    {'Item': 'GAT best val MSE', 'Value': round(gat_history['val_loss'].min(), 6)},
    {'Item': 'TFT max epochs', 'Value': OPT_EPOCHS},
    {'Item': 'TFT actual epochs', 'Value': trainer.current_epoch + 1},
    {'Item': 'TFT model size (k)', 'Value': round(tft.size() / 1e3, 1)},
    {'Item': 'TFT training attempts', 'Value': tft_attempt},
    {'Item': 'TFT seed used', 'Value': SEED + tft_attempt - 1},
    {'Item': 'TFT attention consistency', 'Value': 'PASSED' if tft_check['recency_corr'] > 0 else 'FAILED'},
    {'Item': 'TFT attention recency corr', 'Value': round(tft_check['recency_corr'], 6)},
    {'Item': 'TFT attention newest (lag-1)', 'Value': round(tft_check['attention_newest'], 6)},
    {'Item': f'TFT attention oldest (lag-{int(best_params["seq_len"])})', 'Value': round(tft_check['attention_oldest'], 6)},
    {'Item': 'TFT enc max var weight', 'Value': round(tft_check['enc_max_weight'], 6)},
    {'Item': 'TFT enc max var name', 'Value': tft_check['enc_max_var']},
    {'Item': 'TFT dec max var weight', 'Value': round(tft_check['dec_max_weight'], 6)},
    {'Item': 'TFT dec max var name', 'Value': tft_check['dec_max_var']},
    {'Item': 'TFT attn_reg_weight', 'Value': ATTN_REG_WEIGHT},
    {'Item': 'TFT var_reg_weight', 'Value': VAR_REG_WEIGHT},
    {'Item': 'TFT var_max_weight', 'Value': VAR_MAX_WEIGHT},
    {'Item': 'OPT_SEQ (encoder length)', 'Value': int(best_params['seq_len'])},
    {'Item': 'n_train (days)', 'Value': n_train},
    {'Item': 'n_val (days)', 'Value': n_val},
    {'Item': 'n_test (days)', 'Value': n_test},
    {'Item': 't_mean (degC)', 'Value': round(float(t_mean), 4)},
    {'Item': 't_std (degC)', 'Value': round(float(t_std), 4)},
    {'Item': 't_high_thresh (degC, 90th)', 'Value': round(float(t_high_thresh), 4)},
    {'Item': 't_low_thresh (degC, 10th)', 'Value': round(float(t_low_thresh), 4)},
    {'Item': 'Train start', 'Value': str(df['date'].iloc[0].date())},
    {'Item': 'Train end', 'Value': str(df.iloc[n_train - 1]['date'].date())},
    {'Item': 'Validation start', 'Value': str(df.iloc[n_train]['date'].date())},
    {'Item': 'Validation end', 'Value': str(df.iloc[n_train + n_val - 1]['date'].date())},
    {'Item': 'Test start', 'Value': str(df.iloc[n_train + n_val]['date'].date())},
    {'Item': 'Test end', 'Value': str(df.iloc[-1]['date'].date())},
    {'Item': 'Scenario constant water level (m)', 'Value': round(constant_wl_orig, 4)},
    {'Item': 'Scenario constant water level change', 'Value': constant_wlc_orig},
]
pd.DataFrame(meta_rows).to_excel(f"{OUTPUT_DIR}/training_metadata.xlsx", index=False)

# ===================== 4. Full-period One-step Simulation =====================
# Simulation mode: at each time step t, the model uses observed history
# (t-seq_len ... t-1) to simulate t. No simulated values are fed back,
# so there is no error accumulation. This is distinct from multi-step
# prediction (forecasting), which is not performed in this study.
full_dataset = TimeSeriesDataSet.from_dataset(
    train_dataset, df_exp, min_prediction_idx=int(best_params['seq_len']),
    stop_randomization=True)
full_dl = full_dataset.to_dataloader(train=False, batch_size=int(best_params['batch_size']),
                                     num_workers=0)
raw_preds = tft.predict(full_dl, mode="raw", trainer_kwargs=dict(
    logger=False, enable_progress_bar=True, enable_model_summary=False,
    enable_checkpointing=False, accelerator="auto"))

# Single target: raw['prediction'] is a tensor [n, 1, 3]
# Quantiles: [0]=2.5%, [1]=50% (median), [2]=97.5%
pred_t_all = raw_preds['prediction'].cpu().numpy()
pred_t = pred_t_all[..., 1].flatten()
pred_t_lower = pred_t_all[..., 0].flatten()
pred_t_upper = pred_t_all[..., 2].flatten()

# Inverse transform
OPT_SEQ = int(best_params['seq_len'])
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

#%% ===================== 5. Performance Evaluation =====================
periods = ['Training', 'Validation', 'Test']
metrics_cols = ['PBIAS(%)', 'RMSE', 'EHVD', 'ELVD', 'NSE', 'KGE', 'U95%']

table_t = PrettyTable()
table_t.field_names = ['Water Temp Metric'] + periods
for i, col in enumerate(metrics_cols):
    row_t = [col]
    for p in periods:
        mask = result_df['period'] == p
        row_t.append(calc_metrics(result_df.loc[mask, 'downstream_water_temp'],
                                  result_df.loc[mask, 'downstream_water_temp_sim'],
                                  t_high_thresh, t_low_thresh)[i])
    table_t.add_row(row_t)

print("\n===== Water Temperature Performance =====")
print(table_t)

metrics_df = pd.DataFrame(index=metrics_cols)
for p in periods:
    mask = result_df['period'] == p
    metrics_df[f'{p}_WaterTemp'] = calc_metrics(
        result_df.loc[mask, 'downstream_water_temp'],
        result_df.loc[mask, 'downstream_water_temp_sim'],
        t_high_thresh, t_low_thresh)

for p in periods:
    mask = result_df['period'] == p
    metrics_df.loc['CI_Coverage(%)', f'{p}_WaterTemp'] = calc_ci_coverage(
        result_df.loc[mask, 'downstream_water_temp'],
        result_df.loc[mask, 'watertemp_lower_95'],
        result_df.loc[mask, 'watertemp_upper_95'])

#%% ===================== 6. Export Results =====================
# Edge attention coefficients from pretrained GAT
df['attn_alpha_q'] = attn_q_all
df['attn_alpha_t'] = attn_t_all
attn_df = df[['date', 'attn_alpha_q', 'attn_alpha_t']].rename(columns={
    'attn_alpha_q': 'Hydrological_connectivity_alpha_Q',
    'attn_alpha_t': 'Thermal_connectivity_alpha_T'})
attn_df.to_excel(f"{OUTPUT_DIR}/daily_edge_attention_coefficients.xlsx", index=False)

# Observed vs simulated water temperature (observed discharge kept for reference)
sim_df = result_df[['date', 'period',
    'downstream_discharge',
    'downstream_water_temp', 'downstream_water_temp_sim',
    'watertemp_lower_95', 'watertemp_upper_95']]
sim_df.to_excel(f"{OUTPUT_DIR}/observed_simulated_comparison.xlsx", index=False)

#%% ===================== 7. Visualization =====================
# 7.1 Scatter plots (water temperature only, 1x3)
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
colors = {'Training': '#1f77b4', 'Validation': '#ff7f0e', 'Test': '#2ca02c'}
for j, p in enumerate(periods):
    ax = axes[j]
    mask = result_df['period'] == p
    yt = result_df.loc[mask, 'downstream_water_temp']
    yp = result_df.loc[mask, 'downstream_water_temp_sim']
    ax.scatter(yt, yp, alpha=0.6, s=15, c=colors[p])
    lo = min(yt.min(), yp.min()); hi = max(yt.max(), yp.max())
    ax.plot([lo, hi], [lo, hi], 'r--', lw=1.5)
    ax.set_xlabel('Observed (degC)', fontsize=12)
    ax.set_ylabel('Simulated (degC)', fontsize=12)
    ax.set_title(f"Water Temperature - {p}", fontsize=13)
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/1to1_scatter_plots.png", dpi=300, bbox_inches='tight')
plt.close()

# 7.2 Variable importance
interp = tft.interpret_output(raw_preds, reduction="sum")
interp_figs = tft.plot_interpretation(interp)
for fig_name, fig_obj in interp_figs.items():
    fig_obj.savefig(f"{OUTPUT_DIR}/tft_{fig_name}.png", dpi=300, bbox_inches='tight')
    plt.close(fig_obj)
# Save full-period variable importance values (re-interpret with proper mean)
interp_mean = tft.interpret_output(raw_preds, reduction="none")
enc_imp = interp_mean["encoder_variables"].mean(dim=0).cpu().numpy()
dec_imp = interp_mean["decoder_variables"].mean(dim=0).cpu().numpy()
vi_full_df = pd.DataFrame({
    'Encoder_variable': list(tft.encoder_variables),
    'Importance': enc_imp})
vi_dec_df = pd.DataFrame({
    'Decoder_variable': list(tft.decoder_variables),
    'Importance': dec_imp})
with pd.ExcelWriter(f"{OUTPUT_DIR}/tft_variable_importance_full.xlsx") as writer:
    vi_full_df.to_excel(writer, sheet_name="Encoder", index=False)
    vi_dec_df.to_excel(writer, sheet_name="Decoder", index=False)
# Save full-period mean attention weights over encoder positions
attn_w = interp_mean['attention'].cpu().numpy()  # [n_samples, max_encoder_length]
attn_mean = np.nanmean(attn_w, axis=0)
attn_std = np.nanstd(attn_w, axis=0)
lag_labels = [f'lag_{i+1}' for i in range(attn_w.shape[1])]
attn_w_df = pd.DataFrame({
    'Position': lag_labels,
    'Attention_mean': attn_mean,
    'Attention_std': attn_std})
attn_w_df.to_excel(f"{OUTPUT_DIR}/tft_attention_weights.xlsx", index=False)

# 7.2.1 TFT variable importance: pre-impoundment (1993-2002) vs normal operation (2011-2025)
pre_start = int(df[df['date'].dt.year == 1993].index[0])
pre_end = int(df[df['date'].dt.year == 2002].index[-1])
norm_start = int(df[df['date'].dt.year == 2011].index[0])
norm_end = int(df[df['date'].dt.year == 2025].index[-1])
pre_ds = TimeSeriesDataSet.from_dataset(
    train_dataset, df_exp.iloc[pre_start:pre_end + 1],
    min_prediction_idx=pre_start + OPT_SEQ,
    stop_randomization=True)
pre_dl = pre_ds.to_dataloader(train=False, batch_size=int(best_params['batch_size']), num_workers=0)
norm_ds = TimeSeriesDataSet.from_dataset(
    train_dataset, df_exp.iloc[norm_start - OPT_SEQ:norm_end + 1],
    min_prediction_idx=norm_start,
    stop_randomization=True)
norm_dl = norm_ds.to_dataloader(train=False, batch_size=int(best_params['batch_size']), num_workers=0)
pre_raw = tft.predict(pre_dl, mode="raw", trainer_kwargs=dict(
    logger=False, enable_progress_bar=False, enable_model_summary=False,
    enable_checkpointing=False, accelerator="auto"))
norm_raw = tft.predict(norm_dl, mode="raw", trainer_kwargs=dict(
    logger=False, enable_progress_bar=False, enable_model_summary=False,
    enable_checkpointing=False, accelerator="auto"))
pre_interp = tft.interpret_output(pre_raw, reduction="none")
norm_interp = tft.interpret_output(norm_raw, reduction="none")
# Encoder and Decoder variable names and importance.
# interpret_output already averages over the time dimension (masked
# mean over encoder/decoder length); reduction="none" keeps the batch
# dim so we can average across samples for a fair period comparison.
enc_var_names = list(tft.encoder_variables)
pre_enc_imp = pre_interp["encoder_variables"].mean(dim=0).cpu().numpy()
norm_enc_imp = norm_interp["encoder_variables"].mean(dim=0).cpu().numpy()
dec_var_names = list(tft.decoder_variables)
pre_dec_imp = pre_interp["decoder_variables"].mean(dim=0).cpu().numpy()
norm_dec_imp = norm_interp["decoder_variables"].mean(dim=0).cpu().numpy()
# Save to Excel (Encoder and Decoder sheets)
vi_enc_df = pd.DataFrame({
    'Variable': enc_var_names,
    'Pre-impoundment (1993-2002)': pre_enc_imp,
    'Normal operation (2011-2025)': norm_enc_imp})
vi_dec_df = pd.DataFrame({
    'Variable': dec_var_names,
    'Pre-impoundment (1993-2002)': pre_dec_imp,
    'Normal operation (2011-2025)': norm_dec_imp})
with pd.ExcelWriter(f"{OUTPUT_DIR}/tft_variable_importance_period_comparison.xlsx") as writer:
    vi_enc_df.to_excel(writer, sheet_name='Encoder', index=False)
    vi_dec_df.to_excel(writer, sheet_name='Decoder', index=False)
# Console tables
print("\n===== TFT Encoder Variable Importance: Pre-impoundment vs Normal Operation =====")
vi_tbl = PrettyTable()
vi_tbl.field_names = ['Variable', 'Pre-impoundment', 'Normal operation']
for i, v in enumerate(enc_var_names):
    vi_tbl.add_row([v, f"{pre_enc_imp[i]:.4f}", f"{norm_enc_imp[i]:.4f}"])
print(vi_tbl)
print("\n===== TFT Decoder Variable Importance: Pre-impoundment vs Normal Operation =====")
vi_tbl2 = PrettyTable()
vi_tbl2.field_names = ['Variable', 'Pre-impoundment', 'Normal operation']
for i, v in enumerate(dec_var_names):
    vi_tbl2.add_row([v, f"{pre_dec_imp[i]:.4f}", f"{norm_dec_imp[i]:.4f}"])
print(vi_tbl2)
# Grouped horizontal bar charts (1x2: Encoder + Decoder)
fig, axes = plt.subplots(1, 2, figsize=(18, 6))
bh = 0.35
# Encoder subplot
ax = axes[0]
y_pos_enc = np.arange(len(enc_var_names))
ax.barh(y_pos_enc - bh/2, pre_enc_imp, bh, label='Pre-impoundment (1993-2002)', color='#1f77b4')
ax.barh(y_pos_enc + bh/2, norm_enc_imp, bh, label='Normal operation (2011-2025)', color='#d62728')
ax.set_yticks(y_pos_enc)
ax.set_yticklabels(enc_var_names, fontsize=9)
ax.invert_yaxis()
ax.set_xlabel('Variable importance', fontsize=12)
ax.set_title('Encoder Variables', fontsize=13)
ax.legend(fontsize=10); ax.grid(alpha=0.3, axis='x')
# Decoder subplot
ax = axes[1]
y_pos_dec = np.arange(len(dec_var_names))
ax.barh(y_pos_dec - bh/2, pre_dec_imp, bh, label='Pre-impoundment (1993-2002)', color='#1f77b4')
ax.barh(y_pos_dec + bh/2, norm_dec_imp, bh, label='Normal operation (2011-2025)', color='#d62728')
ax.set_yticks(y_pos_dec)
ax.set_yticklabels(dec_var_names, fontsize=9)
ax.invert_yaxis()
ax.set_xlabel('Variable importance', fontsize=12)
ax.set_title('Decoder Variables', fontsize=13)
ax.legend(fontsize=10); ax.grid(alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/tft_variable_importance_period_comparison.png",
            dpi=300, bbox_inches='tight')
plt.close()

# 7.3 Attention seasonal variation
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

# 7.3.1 Edge attention: pre-impoundment (1993-2002) vs normal operation (2011-2025)
attn_df['year'] = attn_df['date'].dt.year
pre_mask = attn_df['year'].between(1993, 2002)
norm_mask = attn_df['year'].between(2011, 2025)
pre_monthly = attn_df[pre_mask].groupby('month')[
    ['Hydrological_connectivity_alpha_Q', 'Thermal_connectivity_alpha_T']].mean()
norm_monthly = attn_df[norm_mask].groupby('month')[
    ['Hydrological_connectivity_alpha_Q', 'Thermal_connectivity_alpha_T']].mean()
compare_df = pd.DataFrame(index=range(1, 13))
compare_df.index.name = 'Month'
compare_df['Pre-impoundment_GAT-Q'] = pre_monthly['Hydrological_connectivity_alpha_Q']
compare_df['Pre-impoundment_GAT-T'] = pre_monthly['Thermal_connectivity_alpha_T']
compare_df['Normal-operation_GAT-Q'] = norm_monthly['Hydrological_connectivity_alpha_Q']
compare_df['Normal-operation_GAT-T'] = norm_monthly['Thermal_connectivity_alpha_T']
compare_df.to_excel(f"{OUTPUT_DIR}/edge_attention_period_comparison.xlsx")
print("\n===== Monthly Edge Attention: Pre-impoundment vs Normal Operation =====")
tbl = PrettyTable()
tbl.field_names = ['Month', 'Pre_Q', 'Pre_T', 'Norm_Q', 'Norm_T']
for m in range(1, 13):
    tbl.add_row([m,
        f"{compare_df.loc[m, 'Pre-impoundment_GAT-Q']:.4f}",
        f"{compare_df.loc[m, 'Pre-impoundment_GAT-T']:.4f}",
        f"{compare_df.loc[m, 'Normal-operation_GAT-Q']:.4f}",
        f"{compare_df.loc[m, 'Normal-operation_GAT-T']:.4f}"])
print(tbl)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ax = axes[0]
ax.plot(compare_df.index, compare_df['Pre-impoundment_GAT-Q'], 'o-',
        color='#1f77b4', label='Pre-impoundment (1993-2002)', lw=2)
ax.plot(compare_df.index, compare_df['Normal-operation_GAT-Q'], 's-',
        color='#d62728', label='Normal operation (2011-2025)', lw=2)
ax.set_xlabel('Month', fontsize=12)
ax.set_ylabel('Hydrological connectivity (' + r'$\alpha_Q$' + ')', fontsize=12)
ax.set_title('GAT-Q Edge Attention', fontsize=13)
ax.set_xticks(range(1, 13)); ax.legend(fontsize=10); ax.grid(alpha=0.3)
ax = axes[1]
ax.plot(compare_df.index, compare_df['Pre-impoundment_GAT-T'], 'o-',
        color='#1f77b4', label='Pre-impoundment (1993-2002)', lw=2)
ax.plot(compare_df.index, compare_df['Normal-operation_GAT-T'], 's-',
        color='#d62728', label='Normal operation (2011-2025)', lw=2)
ax.set_xlabel('Month', fontsize=12)
ax.set_ylabel('Thermal connectivity (' + r'$\alpha_T$' + ')', fontsize=12)
ax.set_title('GAT-T Edge Attention', fontsize=13)
ax.set_xticks(range(1, 13)); ax.legend(fontsize=10); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/edge_attention_period_comparison.png",
            dpi=300, bbox_inches='tight')
plt.close()

# 7.4 95% confidence interval plot (test period, water temp only)
test_mask = result_df['period'] == 'Test'
test_df = result_df[test_mask].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(test_df['date'], test_df['downstream_water_temp'], 'k-', label='Observed', lw=1.5)
ax.plot(test_df['date'], test_df['downstream_water_temp_sim'], 'r-', label='Simulated (median)', lw=1.2)
ax.fill_between(test_df['date'], test_df['watertemp_lower_95'], test_df['watertemp_upper_95'],
                alpha=0.2, color='red', label='95% CI')
ax.set_ylabel('Water Temperature (degC)', fontsize=12)
ax.set_xlabel('Date', fontsize=12)
ax.set_title('Water Temperature Simulation with 95% Confidence Interval (Test)', fontsize=14)
ax.legend(fontsize=11); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/confidence_interval_95.png", dpi=300, bbox_inches='tight')
plt.close()

#%% ===================== 8. Iterative Rolling Simulation =====================
# In rolling simulation, the simulated median water temperature is fed back
# into the encoder window to propagate the simulation forward step by step.
# Only water temperature is fed back; downstream discharge is not used by
# the TFT at all, so no discharge feedback is needed.
# GAT connectivity features are dynamically computed at each step from
# observed upstream variables and reservoir level, which supports scenario
# analysis (e.g., modifying reservoir level to simulate natural flow
# conditions). Each period (training / validation / test) is rolled
# independently, starting from an observed encoder window of length OPT_SEQ.
def run_rolling_simulation(start_idx, n_steps):
    """Run iterative rolling simulation for a contiguous period.
    Args:
        start_idx: first time_idx to simulate.
        n_steps: number of timesteps to simulate.
    Returns:
        dict of numpy arrays in standardized space: t_med, t_lo, t_hi.
    """
    # Initial encoder window: observed data before start_idx
    cur_window = df_exp.loc[start_idx - OPT_SEQ:start_idx - 1].copy().reset_index(drop=True)
    t_med, t_lo, t_hi = [], [], []
    for step in range(n_steps):
        next_idx = start_idx + step
        obs_row = df_exp.loc[next_idx]
        # Start from observed row (preserves correct dtypes for date, doy,
        # time_idx, etc.); GAT features are then overwritten with values
        # dynamically computed from observed forcing.
        next_row = obs_row.to_dict()
        # Dynamically compute GAT features from observed upstream variables
        # and reservoir level. For scenario analysis, replace wl / wlc with
        # scenario values here.
        gq_val, gt_val, _, _ = compute_gat_single(
            gat_model,
            upstream_q=float(obs_row['upstream_discharge']),
            upstream_t=float(obs_row['upstream_water_temp']),
            wl=float(obs_row['reservoir_water_level']),
            wlc=float(obs_row['water_level_change']))
        next_row['gat_q_enc'] = gq_val
        next_row['gat_t_enc'] = gt_val
        # TFT one-step simulation at time next_idx
        pred_df = pd.concat([cur_window, pd.DataFrame([next_row])], ignore_index=True)
        step_ds = TimeSeriesDataSet.from_dataset(
            train_dataset, pred_df,
            min_prediction_idx=int(next_idx),
            stop_randomization=True, predict=True)
        step_dl = step_ds.to_dataloader(train=False, batch_size=1, num_workers=0)
        step_raw = tft.predict(step_dl, mode="raw", trainer_kwargs=dict(
            logger=False, enable_progress_bar=False, enable_model_summary=False,
            enable_checkpointing=False, accelerator="auto"))
        # Single target: tensor [1, 1, 3]
        tt = step_raw['prediction'].cpu().numpy()[0, 0, :]  # [3] quantiles
        t_med.append(float(tt[1])); t_lo.append(float(tt[0])); t_hi.append(float(tt[2]))
        # Feed simulated median back as water temperature history and slide
        # window. Downstream discharge is not a TFT input, so it is left as
        # observed (the TFT ignores it).
        new_row = next_row.copy()
        new_row['downstream_water_temp'] = float(tt[1])
        cur_window = pd.concat([cur_window.iloc[1:], pd.DataFrame([new_row])],
                               ignore_index=True)
    return {
        't_med': np.array(t_med), 't_lo': np.array(t_lo), 't_hi': np.array(t_hi),
    }

# Run rolling simulation for all three periods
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
    res = run_rolling_simulation(start, steps)
    roll_pieces.append((pname, start, steps, res))
    print("done.")

# Assemble rolling results aligned with result_df
roll_t_med = np.concatenate([r[3]['t_med'] for r in roll_pieces])
roll_t_lo  = np.concatenate([r[3]['t_lo']  for r in roll_pieces])
roll_t_hi  = np.concatenate([r[3]['t_hi']  for r in roll_pieces])

result_df['downstream_water_temp_sim_rolling'] = np.round(roll_t_med * t_std + t_mean, 1)
result_df['watertemp_rolling_lower95'] = np.round(roll_t_lo * t_std + t_mean, 1)
result_df['watertemp_rolling_upper95'] = np.round(roll_t_hi * t_std + t_mean, 1)

# Rolling simulation performance table (three periods)
print("\n===== Rolling Simulation: Water Temperature Performance =====")
roll_table_t = PrettyTable()
roll_table_t.field_names = ['Water Temp Metric'] + periods
for i, col in enumerate(metrics_cols):
    row_t = [col]
    for p in periods:
        mask = result_df['period'] == p
        row_t.append(calc_metrics(result_df.loc[mask, 'downstream_water_temp'],
                                  result_df.loc[mask, 'downstream_water_temp_sim_rolling'],
                                  t_high_thresh, t_low_thresh)[i])
    roll_table_t.add_row(row_t)
print(roll_table_t)
# Compute rolling metrics and save both one-step and rolling to one Excel
roll_metrics_df = pd.DataFrame(index=metrics_cols)
for p in periods:
    mask = result_df['period'] == p
    roll_metrics_df[f'{p}_WaterTemp'] = calc_metrics(
        result_df.loc[mask, 'downstream_water_temp'],
        result_df.loc[mask, 'downstream_water_temp_sim_rolling'],
        t_high_thresh, t_low_thresh)
# Add CI coverage rows to rolling metrics
for p in periods:
    mask = result_df['period'] == p
    roll_metrics_df.loc['CI_Coverage(%)', f'{p}_WaterTemp'] = calc_ci_coverage(
        result_df.loc[mask, 'downstream_water_temp'],
        result_df.loc[mask, 'watertemp_rolling_lower95'],
        result_df.loc[mask, 'watertemp_rolling_upper95'])
with pd.ExcelWriter(f"{OUTPUT_DIR}/performance_metrics.xlsx") as writer:
    metrics_df.to_excel(writer, sheet_name="One-step")
    roll_metrics_df.to_excel(writer, sheet_name="Rolling")

# Export rolling results (observed discharge kept for reference)
roll_export = result_df[['date', 'period',
    'downstream_discharge',
    'downstream_water_temp', 'downstream_water_temp_sim_rolling',
    'watertemp_rolling_lower95', 'watertemp_rolling_upper95']].copy()
roll_export.to_excel(f"{OUTPUT_DIR}/rolling_simulation_comparison.xlsx", index=False)

# One-step vs rolling comparison plot (test period, water temp only)
test_mask = result_df['period'] == 'Test'
test_df = result_df[test_mask].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(test_df['date'], test_df['downstream_water_temp'], 'k-', label='Observed', lw=1.5)
ax.plot(test_df['date'], test_df['downstream_water_temp_sim'], 'b-', alpha=0.7,
        label='One-step simulation', lw=1.0)
ax.plot(test_df['date'], test_df['downstream_water_temp_sim_rolling'], 'r-', alpha=0.7,
        label='Rolling simulation', lw=1.0)
ax.fill_between(test_df['date'], test_df['watertemp_rolling_lower95'],
                test_df['watertemp_rolling_upper95'],
                alpha=0.15, color='red', label='Rolling 95% CI')
ax.set_ylabel('Water Temperature (degC)', fontsize=12)
ax.set_xlabel('Date', fontsize=12)
ax.set_title('Water Temperature: One-step vs Rolling Simulation (Test)', fontsize=14)
ax.legend(fontsize=11); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/rolling_vs_onestep.png", dpi=300, bbox_inches='tight')
plt.close()

#%% ============= 9. Scenario Simulation: Without Reservoir =============
# Constant pre-impoundment mean water level (1993-2002), zero level change.
# Other forcing (air temp, upstream discharge, upstream water temp) remains
# observed. Continuous rolling from 1993 to 2025 without period reset.
# constant_wl_orig / constant_wlc_orig computed in data preprocessing section.
print(f"\nScenario constant water level: {constant_wl_orig:.2f} m, "
      f"level change: {constant_wlc_orig:.2f}")

# Standardize scenario constants with training-set scaler
wl_idx = feature_cols.index('reservoir_water_level')
wlc_idx = feature_cols.index('water_level_change')
constant_wl_s = (constant_wl_orig - scaler.mean_[wl_idx]) / scaler.scale_[wl_idx]
constant_wlc_s = (constant_wlc_orig - scaler.mean_[wlc_idx]) / scaler.scale_[wlc_idx]

def run_scenario_rolling(start_idx, n_steps, wl_s, wlc_s):
    """Rolling simulation with constant reservoir level scenario.
    All inputs are in standardized space.
    """
    cur_window = df_exp.loc[start_idx - OPT_SEQ:start_idx - 1].copy().reset_index(drop=True)
    t_med, t_lo, t_hi = [], [], []
    a_q, a_t = [], []
    for step in range(n_steps):
        next_idx = start_idx + step
        obs_row = df_exp.loc[next_idx]
        next_row = obs_row.to_dict()
        # Replace reservoir level and level change with scenario constants
        next_row['reservoir_water_level'] = wl_s
        next_row['water_level_change'] = wlc_s
        # GAT features from observed upstream vars + scenario level
        gq_val, gt_val, aq_val, at_val = compute_gat_single(
            gat_model,
            upstream_q=float(obs_row['upstream_discharge']),
            upstream_t=float(obs_row['upstream_water_temp']),
            wl=wl_s, wlc=wlc_s)
        a_q.append(aq_val)
        a_t.append(at_val)
        next_row['gat_q_enc'] = gq_val
        next_row['gat_t_enc'] = gt_val
        # TFT one-step prediction
        pred_df = pd.concat([cur_window, pd.DataFrame([next_row])], ignore_index=True)
        step_ds = TimeSeriesDataSet.from_dataset(
            train_dataset, pred_df,
            min_prediction_idx=int(next_idx),
            stop_randomization=True, predict=True)
        step_dl = step_ds.to_dataloader(train=False, batch_size=1, num_workers=0)
        step_raw = tft.predict(step_dl, mode="raw", trainer_kwargs=dict(
            logger=False, enable_progress_bar=False, enable_model_summary=False,
            enable_checkpointing=False, accelerator="auto"))
        tt = step_raw['prediction'].cpu().numpy()[0, 0, :]
        t_med.append(float(tt[1])); t_lo.append(float(tt[0])); t_hi.append(float(tt[2]))
        # Feedback: simulated median + scenario level into encoder window
        new_row = next_row.copy()
        new_row['downstream_water_temp'] = float(tt[1])
        cur_window = pd.concat([cur_window.iloc[1:], pd.DataFrame([new_row])],
                               ignore_index=True)
    return {'t_med': np.array(t_med), 't_lo': np.array(t_lo), 't_hi': np.array(t_hi),
            'alpha_q': np.array(a_q), 'alpha_t': np.array(a_t)}

n_total = len(df) - OPT_SEQ
print(f"Running scenario rolling simulation: {n_total} steps ...", end=" ", flush=True)
scen_res = run_scenario_rolling(OPT_SEQ, n_total, constant_wl_s, constant_wlc_s)
print("done.")

scen_med = np.round(scen_res['t_med'] * t_std + t_mean, 1)
scen_lo  = np.round(scen_res['t_lo']  * t_std + t_mean, 1)
scen_hi  = np.round(scen_res['t_hi']  * t_std + t_mean, 1)

# Assemble comparison table aligned with result_df
scenario_df = result_df[['date', 'period', 'downstream_water_temp',
                         'downstream_water_temp_sim_rolling']].copy()
scenario_df.columns = ['date', 'period', 'observed_water_temp',
                       'rolling_with_reservoir']
scenario_df['rolling_without_reservoir'] = scen_med
scenario_df['without_reservoir_lower95'] = scen_lo
scenario_df['without_reservoir_upper95'] = scen_hi
# Edge attention coefficients for both scenarios
scenario_df['alpha_Q_with_reservoir'] = np.round(attn_q_all[OPT_SEQ:], 6)
scenario_df['alpha_T_with_reservoir'] = np.round(attn_t_all[OPT_SEQ:], 6)
scenario_df['alpha_Q_without_reservoir'] = np.round(scen_res['alpha_q'], 6)
scenario_df['alpha_T_without_reservoir'] = np.round(scen_res['alpha_t'], 6)
scenario_df.to_excel(f"{OUTPUT_DIR}/scenario_simulation_comparison.xlsx", index=False)
# Scenario effect statistics: monthly/annual mean temp and reservoir effect
scen_stat = scenario_df.copy()
scen_stat['month'] = pd.to_datetime(scen_stat['date']).dt.month
scen_stat['year'] = pd.to_datetime(scen_stat['date']).dt.year
scen_stat['reservoir_effect'] = scen_stat['rolling_with_reservoir'] - scen_stat['rolling_without_reservoir']
monthly_effect = scen_stat.groupby('month').agg(
    obs_mean=('observed_water_temp', 'mean'),
    with_reservoir_mean=('rolling_with_reservoir', 'mean'),
    without_reservoir_mean=('rolling_without_reservoir', 'mean'),
    reservoir_effect_mean=('reservoir_effect', 'mean'),
    reservoir_effect_std=('reservoir_effect', 'std')).round(3)
monthly_effect.index.name = 'Month'
monthly_effect.to_excel(f"{OUTPUT_DIR}/scenario_monthly_effect.xlsx")
annual_effect = scen_stat.groupby('year').agg(
    obs_mean=('observed_water_temp', 'mean'),
    with_reservoir_mean=('rolling_with_reservoir', 'mean'),
    without_reservoir_mean=('rolling_without_reservoir', 'mean'),
    reservoir_effect_mean=('reservoir_effect', 'mean')).round(3)
annual_effect.index.name = 'Year'
annual_effect.to_excel(f"{OUTPUT_DIR}/scenario_annual_effect.xlsx")
summary_rows = []
for p in periods:
    pmask = scen_stat['period'] == p
    if pmask.sum() > 0:
        summary_rows.append({
            'Period': p,
            'Obs_mean': round(scen_stat.loc[pmask, 'observed_water_temp'].mean(), 3),
            'With_reservoir_mean': round(scen_stat.loc[pmask, 'rolling_with_reservoir'].mean(), 3),
            'Without_reservoir_mean': round(scen_stat.loc[pmask, 'rolling_without_reservoir'].mean(), 3),
            'Reservoir_effect_mean': round(scen_stat.loc[pmask, 'reservoir_effect'].mean(), 3),
            'Reservoir_effect_std': round(scen_stat.loc[pmask, 'reservoir_effect'].std(), 3),
        })
pd.DataFrame(summary_rows).to_excel(f"{OUTPUT_DIR}/scenario_effect_summary.xlsx", index=False)
print(f"  Scenario mean reservoir effect: {scen_stat['reservoir_effect'].mean():.3f} degC")

# Full-period comparison plot (1993-2025)
fig, ax = plt.subplots(figsize=(18, 6))
ax.plot(scenario_df['date'], scenario_df['observed_water_temp'], 'k-',
        label='Observed', lw=1.0)
ax.plot(scenario_df['date'], scenario_df['rolling_with_reservoir'], 'b-',
        alpha=0.7, label='Rolling (with reservoir)', lw=1.0)
ax.plot(scenario_df['date'], scenario_df['rolling_without_reservoir'], 'r-',
        alpha=0.7, label='Rolling (without reservoir)', lw=1.0)
ax.set_ylabel('Water Temperature (degC)', fontsize=12)
ax.set_xlabel('Date', fontsize=12)
ax.set_title('Downstream Water Temperature: Observed vs With/Without Reservoir '
             '(Rolling Simulation, 1993-2025)', fontsize=14)
ax.legend(fontsize=11); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/scenario_comparison_full.png",
            dpi=300, bbox_inches='tight')
plt.close()

#%% ==================== Succeed ====================
print(f"\nAll results saved to {OUTPUT_DIR}.")
