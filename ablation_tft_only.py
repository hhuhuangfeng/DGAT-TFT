# -*- coding: utf-8 -*-
"""
================================================================================
Ablation Study: TFT-only model (NO dual GAT spatial encoder)
================================================================================
This ablation removes the dual GAT encoder. The seven raw forcing variables are
fed directly to the Temporal Fusion Transformer (no gat_q_enc / gat_t_enc), while
every TFT mechanism and the entire training protocol stay identical to the full
DGAT-TFT: MSE + pinball quantile loss, encoder-target Gaussian noise,
attention monotonicity regularization, variable-selection regularization, the
post-training attention consistency check (with seed retries), and the same
hyper-parameter search space on the shared dimensions.

Search design (Stage 1 GAT grid does not exist for this model):
  * Stage 2a core: seq_len x hidden_size x learning rate = 3*3*3 = 27;
  * Stage 2b fine: attention_head_size x dropout x hidden_continuous_size x
    batch_size = 3*3*3*3 = 81; total 108 combinations, selected by maximum
    validation KGE (6 decimals).
  * one-step and independent iterative rolling simulations; no scenario run.
================================================================================
"""

#%% ===================== Load packages =====================
import os
os.environ["LITLOGGER_DISABLED"] = "1"
os.environ["LIGHTNING_DISABLE_HELP_CHECKS"] = "1"
import shutil
import itertools
import warnings
import logging
for name in ["lightning", "lightning.pytorch", "lightning.fabric",
             "pytorch_lightning", "pytorch_forecasting"]:
    logging.getLogger(name).setLevel(logging.ERROR)
import numpy as np
import pandas as pd
import torch
torch.set_float32_matmul_precision('high')
import torch.nn.functional as F
from torch.nn.utils import rnn as rnn_utils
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

#%% ================== Training Configuration ==================
MAX_EPOCHS = 1000
ENCODER_NOISE_STD = 0.05
DO_GRID_SEARCH = True
MAX_TFT_ATTENTION_RETRIES = 20
ATTN_REG_WEIGHT = 0.1
VAR_REG_WEIGHT = 0.1
VAR_MAX_WEIGHT = 0.20   # kept identical to the full DGAT-TFT for a fair comparison

#%% ===================== Grid Search Config =====================
default_params = {
    'seq_len': 30,
    'tft_hidden_size': 64,
    'tft_attention_head_size': 2,
    'tft_dropout': 0.1,
    'tft_hidden_continuous_size': 16,
    'learning_rate': 5e-4,
    'batch_size': 64,
    'max_epochs': MAX_EPOCHS,
}
stage2a_core_grid = {
    'seq_len': [15, 30, 60],
    'tft_hidden_size': [32, 64, 128],
    'learning_rate': [0.0002, 0.0005, 0.001],
}
stage2b_fine_grid = {
    'tft_attention_head_size': [1, 2, 4],
    'tft_dropout': [0.05, 0.1, 0.2],
    'tft_hidden_continuous_size': [8, 16, 32],
    'batch_size': [32, 64, 128],
}

#%% ===================== 0. Hyperparameters & Paths =====================
SEED = 42
DATA_PATH = "Input_Data.xlsx"
OUTPUT_DIR = "Results_TFT_Only_Ablation"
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
df['group'] = 0
df['doy'] = df['date'].dt.dayofyear
df['doy_sin'] = np.sin(2 * np.pi * df['doy'] / 365.25)
df['doy_cos'] = np.cos(2 * np.pi * df['doy'] / 365.25)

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

t_mean = scaler.mean_[feature_cols.index('downstream_water_temp')]
t_std = scaler.scale_[feature_cols.index('downstream_water_temp')]
train_obs = df.iloc[:n_train]
t_high_thresh = np.percentile(train_obs['downstream_water_temp'], 90)
t_low_thresh = np.percentile(train_obs['downstream_water_temp'], 10)

# No GAT in this ablation: the experiment frame is the scaled frame itself.
df_exp = df_scaled.copy()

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

#%% ===================== 2. Custom Loss & Regularized TFT =====================
class MSEQuantileLoss(QuantileLoss):
    def __init__(self, quantiles=(0.025, 0.5, 0.975), quantile_weight=1.0):
        super().__init__(quantiles=quantiles)
        self.quantile_weight = quantile_weight
    def loss(self, y_pred, y_true):
        mse = F.mse_loss(y_pred[..., 1], y_true)
        q_loss = super().loss(y_pred, y_true)
        return mse + self.quantile_weight * q_loss

class RegularizedTFT(TemporalFusionTransformer):
    """TFT with the same two physics-informed regularizers as DGAT-TFT:
    (1) attention monotonicity (recent lags receive higher attention);
    (2) variable-selection cap preventing any single variable dominating."""
    def __init__(self, attn_reg_weight=0.1, var_reg_weight=0.1,
                 var_max_weight=0.20, **kwargs):
        super().__init__(**kwargs)
        self.attn_reg_weight = float(attn_reg_weight)
        self.var_reg_weight = float(var_reg_weight)
        self.var_max_weight = float(var_max_weight)

    def step(self, x, y, batch_idx, **kwargs):
        if (x["decoder_lengths"] < x["decoder_lengths"].max()).any():
            if isinstance(y[0], (list, tuple)):
                y = ([rnn_utils.pack_padded_sequence(
                        yp, lengths=x["decoder_lengths"].cpu(),
                        batch_first=True, enforce_sorted=False) for yp in y[0]], y[1])
            else:
                y = (rnn_utils.pack_padded_sequence(
                        y[0], lengths=x["decoder_lengths"].cpu(),
                        batch_first=True, enforce_sorted=False), y[1])
        out = self(x, **kwargs)
        prediction = out["prediction"]
        if not self.predicting:
            loss = self.loss(prediction, y)
            if self.training and self.attn_reg_weight > 0:
                enc_attn = out["encoder_attention"]
                if enc_attn.dim() == 4:
                    enc_attn = enc_attn[:, 0]
                penalty = F.relu(enc_attn[..., :-1] - enc_attn[..., 1:]).mean()
                loss = loss + self.attn_reg_weight * penalty
            if self.training and self.var_reg_weight > 0:
                enc_w = out["encoder_variables"]
                if enc_w.dim() == 4:
                    enc_w = enc_w.squeeze(-2)
                enc_penalty = F.relu(enc_w.mean(dim=(0, 1)).max() - self.var_max_weight)
                dec_w = out["decoder_variables"]
                if dec_w.dim() == 4:
                    dec_w = dec_w.squeeze(-2)
                dec_penalty = F.relu(dec_w.mean(dim=(0, 1)).max() - self.var_max_weight)
                loss = loss + self.var_reg_weight * (enc_penalty + dec_penalty)
        else:
            loss = None
        if loss is not None and loss.device.type == "mps":
            loss.requires_grad_(True)
        self.log(f"{self.current_stage}_loss",
                 loss.detach() if loss is not None else loss,
                 on_step=self.training, on_epoch=True, prog_bar=True,
                 batch_size=len(x["decoder_target"]))
        return {"loss": loss, "n_samples": x["decoder_lengths"].size(0)}, out

class EncoderTargetNoise(Callback):
    """Inject Gaussian noise into the encoder target history during training."""
    def __init__(self, col_idx, noise_std=0.05):
        super().__init__()
        self.col_idx = int(col_idx)
        self.noise_std = float(noise_std)
    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if self.noise_std <= 0.0:
            return
        x = batch[0]
        cont = x['encoder_cont']
        with torch.no_grad():
            noise = torch.randn(cont.size(0), cont.size(1), 1,
                               device=cont.device, dtype=cont.dtype) * self.noise_std
            cont[:, :, self.col_idx:self.col_idx + 1] += noise

#%% ===================== 3. Build TFT Dataset & Model =====================
def build_tft(d_frame, params):
    """No GAT features: the seven raw known forcings enter the TFT directly."""
    seq_len = int(params['seq_len'])
    known_reals = ['air_temperature', 'reservoir_water_level', 'water_level_change',
                   'upstream_discharge', 'upstream_water_temp', 'doy_sin', 'doy_cos']
    unknown_reals = ['downstream_water_temp']
    target = 'downstream_water_temp'
    train_df = d_frame.iloc[:n_train]
    train_val_df = d_frame.iloc[:n_train + n_val]
    train_dataset = TimeSeriesDataSet(
        train_df, time_idx="time_idx", target=target, group_ids=["group"],
        max_encoder_length=seq_len, max_prediction_length=1,
        time_varying_known_reals=known_reals, time_varying_unknown_reals=unknown_reals,
        target_normalizer=TorchNormalizer(method='identity', center=False))
    train_dl = train_dataset.to_dataloader(train=True,
                                           batch_size=int(params['batch_size']),
                                           num_workers=0)
    val_dataset = TimeSeriesDataSet.from_dataset(
        train_dataset, train_val_df, min_prediction_idx=n_train, stop_randomization=True)
    val_dl = val_dataset.to_dataloader(train=False,
                                       batch_size=int(params['batch_size']),
                                       num_workers=0)
    tft = RegularizedTFT.from_dataset(
        train_dataset,
        learning_rate=params['learning_rate'],
        hidden_size=int(params['tft_hidden_size']),
        attention_head_size=int(params['tft_attention_head_size']),
        dropout=params['tft_dropout'],
        hidden_continuous_size=int(params['tft_hidden_continuous_size']),
        loss=MSEQuantileLoss(quantiles=(0.025, 0.5, 0.975), quantile_weight=1.0),
        log_interval=10, reduce_on_plateau_patience=4,
        attn_reg_weight=ATTN_REG_WEIGHT,
        var_reg_weight=VAR_REG_WEIGHT,
        var_max_weight=VAR_MAX_WEIGHT)
    return tft, train_dl, val_dl, train_dataset, known_reals

def train_tft_and_evaluate(d_frame, params, logger=False):
    set_seed(SEED)
    tft, train_dl, val_dl, train_ds, _ = build_tft(d_frame.copy(), params)
    early_stop = EarlyStopping(monitor="val_loss", min_delta=1e-5, patience=20, mode="min")
    noise_cb = EncoderTargetNoise(
        col_idx=train_ds.reals.index('downstream_water_temp'),
        noise_std=ENCODER_NOISE_STD)
    trainer = Trainer(
        max_epochs=int(params['max_epochs']), accelerator="auto", gradient_clip_val=0.1,
        callbacks=[early_stop, noise_cb], logger=logger, enable_checkpointing=False,
        enable_progress_bar=True, enable_model_summary=False)
    trainer.fit(tft, train_dataloaders=train_dl, val_dataloaders=val_dl)
    raw = tft.predict(val_dl, mode="raw", trainer_kwargs=dict(
        logger=False, enable_progress_bar=False, enable_model_summary=False,
        enable_checkpointing=False, accelerator="auto"))
    pred_t = raw['prediction'].cpu().numpy()[..., 1].flatten()
    pred_t_val = np.round(pred_t * t_std + t_mean, 1)
    obs_t = df.iloc[n_train:n_train + n_val]['downstream_water_temp'].values
    tm = calc_metrics(obs_t, pred_t_val, t_high_thresh, t_low_thresh)
    result = {'val_kge_t': tm[5], 'val_pbias_t': tm[0], 'val_rmse_t': tm[1],
              'val_ehvd_t': tm[2], 'val_elvd_t': tm[3], 'val_nse_t': tm[4],
              'val_u95_t': tm[6], 'epochs': trainer.current_epoch + 1}
    del tft, trainer
    torch.cuda.empty_cache()
    return result

def check_tft_attention_consistency(tft_model, train_ds, d_frame, params):
    seq_len = int(params['seq_len'])
    check_ds = TimeSeriesDataSet.from_dataset(
        train_ds, d_frame.iloc[:n_train],
        min_prediction_idx=seq_len, stop_randomization=True)
    check_dl = check_ds.to_dataloader(train=False,
                                      batch_size=int(params['batch_size']), num_workers=0)
    raw = tft_model.predict(check_dl, mode="raw", trainer_kwargs=dict(
        logger=False, enable_progress_bar=False, enable_model_summary=False,
        enable_checkpointing=False, accelerator="auto"))
    interp = tft_model.interpret_output(raw, reduction="none")
    attn_w = interp['attention'].cpu().numpy()
    if attn_w.ndim == 3:
        attn_w = attn_w.mean(axis=1)
    attn_mean = np.nanmean(attn_w, axis=0)
    recency = np.arange(seq_len, dtype=np.float64)
    corr = float(np.corrcoef(recency, attn_mean)[0, 1]) if np.std(attn_mean) > 1e-12 else 0.0
    passed = corr > 0.0
    enc_imp = interp["encoder_variables"].cpu().numpy()
    dec_imp = interp["decoder_variables"].cpu().numpy()
    details = {
        'recency_corr': corr,
        'attention_newest': float(attn_mean[-1]),
        'attention_oldest': float(attn_mean[0]),
        'attention_mean': attn_mean,
        'enc_max_weight': float(enc_imp.mean(axis=0).max()),
        'enc_max_var': list(tft_model.encoder_variables)[int(enc_imp.mean(axis=0).argmax())],
        'dec_max_weight': float(dec_imp.mean(axis=0).max()),
        'dec_max_var': list(tft_model.decoder_variables)[int(dec_imp.mean(axis=0).argmax())]}
    del raw, interp, check_ds, check_dl
    torch.cuda.empty_cache()
    return passed, details

#%% ===================== 4. Hyper-parameter Search =====================
if DO_GRID_SEARCH:
    # ----- Stage 2a: core TFT parameters -----
    print("=" * 60)
    print("STAGE 2a: Core TFT Parameter Search")
    print("=" * 60)
    s2a_keys = list(stage2a_core_grid.keys())
    s2a_combos = list(itertools.product(*stage2a_core_grid.values()))
    s2a_total = len(s2a_combos)
    print(f"Total combinations: {s2a_total}")
    s2a_results = []
    for s2a_idx, combo in enumerate(s2a_combos, 1):
        params = default_params.copy()
        for k, v in zip(s2a_keys, combo):
            params[k] = v
        print(f"\n[{s2a_idx}/{s2a_total}] Core params: "
              f"{ {k: params[k] for k in s2a_keys} }", flush=True)
        res = train_tft_and_evaluate(df_exp, params)
        res.update(params)
        s2a_results.append(res)
        print(f"KGE(T): {res['val_kge_t']:.6f}")
    s2a_df = pd.DataFrame(s2a_results)
    s2a_df.to_excel(f"{OUTPUT_DIR}/grid_search_stage2a_core_results.xlsx", index=False)
    best_s2a_idx = s2a_df['val_kge_t'].idxmax()
    best_core = {k: s2a_df.loc[best_s2a_idx, k] for k in s2a_keys}
    print("\nBest core params:", best_core)
    print(f"  KGE(water temp): {s2a_df.loc[best_s2a_idx, 'val_kge_t']:.6f}")

    # ----- Stage 2b: fine TFT parameters -----
    print("\n" + "=" * 60)
    print("STAGE 2b: Fine TFT Parameter Search")
    print("=" * 60)
    core_params = default_params.copy()
    core_params.update(best_core)
    s2b_keys = list(stage2b_fine_grid.keys())
    s2b_combos = list(itertools.product(*stage2b_fine_grid.values()))
    s2b_total = len(s2b_combos)
    print(f"Total combinations: {s2b_total}")
    s2b_results = []
    for s2b_idx, combo in enumerate(s2b_combos, 1):
        params = core_params.copy()
        for k, v in zip(s2b_keys, combo):
            params[k] = v
        print(f"\n[{s2b_idx}/{s2b_total}] Fine params: "
              f"{ {k: params[k] for k in s2b_keys} }", flush=True)
        res = train_tft_and_evaluate(df_exp, params)
        res.update(params)
        s2b_results.append(res)
        print(f"KGE(T): {res['val_kge_t']:.6f}")
    s2b_df = pd.DataFrame(s2b_results)
    s2b_df.to_excel(f"{OUTPUT_DIR}/grid_search_stage2b_fine_results.xlsx", index=False)
    best_s2b_idx = s2b_df['val_kge_t'].idxmax()
    best_fine = {k: s2b_df.loc[best_s2b_idx, k] for k in s2b_keys}
    print("\nBest fine params:", best_fine)
    print(f"  KGE(water temp): {s2b_df.loc[best_s2b_idx, 'val_kge_t']:.6f}")

    best_params = default_params.copy()
    best_params.update(best_core)
    best_params.update(best_fine)
    pd.concat([s2a_df, s2b_df], ignore_index=True).to_excel(
        f"{OUTPUT_DIR}/grid_search_full_results.xlsx", index=False)
else:
    best_params = default_params.copy()
    print("\nGrid search skipped. Using default parameters:")
    for k, v in best_params.items():
        print(f"  {k}: {v}")

pd.DataFrame([best_params]).to_excel(f"{OUTPUT_DIR}/best_parameters.xlsx", index=False)
print("\nFinal best parameters:", best_params)

#%% ===================== 5. Final Model Training =====================
print("\n" + "=" * 60)
print("Training Final TFT with Optimal Parameters")
print("=" * 60)
set_seed(SEED)
OPT_EPOCHS = int(best_params['max_epochs'])
OPT_SEQ = int(best_params['seq_len'])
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
        enable_progress_bar=True, enable_model_summary=False)
    trainer.fit(tft, train_dataloaders=train_dl, val_dataloaders=val_dl)
    passed, tft_check = check_tft_attention_consistency(
        tft, train_dataset, df_exp, best_params)
    print(f"  TFT attention consistency [{'PASSED' if passed else 'FAILED'}]: "
          f"r(recency,attention)={tft_check['recency_corr']:.4f}, "
          f"attn(newest)={tft_check['attention_newest']:.4f}, "
          f"attn(oldest)={tft_check['attention_oldest']:.4f}")
    print(f"  Variable selection max weights: enc={tft_check['enc_max_weight']:.4f} "
          f"({tft_check['enc_max_var']}), dec={tft_check['dec_max_weight']:.4f} "
          f"({tft_check['dec_max_var']})")
    if passed:
        break
    if tft_attempt >= MAX_TFT_ATTENTION_RETRIES:
        print(f"  WARNING: attention consistency not achieved after "
              f"{MAX_TFT_ATTENTION_RETRIES} attempts. Using last model.")
        break
    del tft, trainer
    torch.cuda.empty_cache()
print("\nFinal model training completed.")

torch.save({'tft_state_dict': tft.state_dict(), 'scaler': scaler,
            't_mean': t_mean, 't_std': t_std,
            't_high_thresh': t_high_thresh, 't_low_thresh': t_low_thresh,
            'best_params': best_params, 'opt_seq': OPT_SEQ,
            'feature_cols': feature_cols, 'known_reals': known_reals},
           f"{OUTPUT_DIR}/tft_only_model.pt")

pd.DataFrame([
    {'Item': 'Model', 'Value': 'TFT-only ablation (no GAT)'},
    {'Item': 'SEED', 'Value': SEED},
    {'Item': 'ENCODER_NOISE_STD', 'Value': ENCODER_NOISE_STD},
    {'Item': 'TFT max epochs', 'Value': OPT_EPOCHS},
    {'Item': 'TFT actual epochs', 'Value': trainer.current_epoch + 1},
    {'Item': 'TFT model size (k)', 'Value': round(tft.size() / 1e3, 1)},
    {'Item': 'TFT training attempts', 'Value': tft_attempt},
    {'Item': 'TFT seed used', 'Value': SEED + tft_attempt - 1},
    {'Item': 'TFT attention consistency',
     'Value': 'PASSED' if tft_check['recency_corr'] > 0 else 'FAILED'},
    {'Item': 'TFT attention recency corr', 'Value': round(tft_check['recency_corr'], 6)},
    {'Item': 'TFT enc max var weight', 'Value': round(tft_check['enc_max_weight'], 6)},
    {'Item': 'TFT enc max var name', 'Value': tft_check['enc_max_var']},
    {'Item': 'TFT dec max var weight', 'Value': round(tft_check['dec_max_weight'], 6)},
    {'Item': 'TFT dec max var name', 'Value': tft_check['dec_max_var']},
    {'Item': 'ATTN_REG_WEIGHT', 'Value': ATTN_REG_WEIGHT},
    {'Item': 'VAR_REG_WEIGHT', 'Value': VAR_REG_WEIGHT},
    {'Item': 'VAR_MAX_WEIGHT', 'Value': VAR_MAX_WEIGHT},
    {'Item': 'OPT_SEQ (encoder length)', 'Value': OPT_SEQ},
    {'Item': 'n_train / n_val / n_test',
     'Value': f'{n_train} / {n_val} / {n_test}'},
]).to_excel(f"{OUTPUT_DIR}/training_metadata.xlsx", index=False)

#%% ===================== 6. Full-period One-step Simulation =====================
full_dataset = TimeSeriesDataSet.from_dataset(
    train_dataset, df_exp, min_prediction_idx=OPT_SEQ, stop_randomization=True)
full_dl = full_dataset.to_dataloader(train=False,
                                     batch_size=int(best_params['batch_size']),
                                     num_workers=0)
raw_preds = tft.predict(full_dl, mode="raw", trainer_kwargs=dict(
    logger=False, enable_progress_bar=True, enable_model_summary=False,
    enable_checkpointing=False, accelerator="auto"))
pred_t_all = raw_preds['prediction'].cpu().numpy()
pred_t = pred_t_all[..., 1].flatten()
pred_t_lower = pred_t_all[..., 0].flatten()
pred_t_upper = pred_t_all[..., 2].flatten()
pred_t_original = np.round(pred_t * t_std + t_mean, 1)
pred_t_lower_orig = np.round(pred_t_lower * t_std + t_mean, 1)
pred_t_upper_orig = np.round(pred_t_upper * t_std + t_mean, 1)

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
        row.append(calc_metrics(result_df.loc[mask, 'downstream_water_temp'],
                                result_df.loc[mask, 'downstream_water_temp_sim'],
                                t_high_thresh, t_low_thresh)[i])
    table_t.add_row(row)
print("\n===== One-step: Water Temperature Performance =====")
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

result_df[['date', 'period', 'downstream_discharge', 'downstream_water_temp',
           'downstream_water_temp_sim', 'watertemp_lower_95',
           'watertemp_upper_95']].to_excel(
    f"{OUTPUT_DIR}/observed_simulated_comparison.xlsx", index=False)

#%% ===================== 8. TFT Interpretation =====================
# 8.1 Full-period variable importance and attention weights
interp = tft.interpret_output(raw_preds, reduction="sum")
interp_figs = tft.plot_interpretation(interp)
for fig_name, fig_obj in interp_figs.items():
    fig_obj.savefig(f"{OUTPUT_DIR}/tft_{fig_name}.png", dpi=300, bbox_inches='tight')
    plt.close(fig_obj)
interp_mean = tft.interpret_output(raw_preds, reduction="none")
enc_imp = interp_mean["encoder_variables"].mean(dim=0).cpu().numpy()
dec_imp = interp_mean["decoder_variables"].mean(dim=0).cpu().numpy()
with pd.ExcelWriter(f"{OUTPUT_DIR}/tft_variable_importance_full.xlsx") as writer:
    pd.DataFrame({'Encoder_variable': list(tft.encoder_variables),
                  'Importance': enc_imp}).to_excel(writer, sheet_name="Encoder", index=False)
    pd.DataFrame({'Decoder_variable': list(tft.decoder_variables),
                  'Importance': dec_imp}).to_excel(writer, sheet_name="Decoder", index=False)
attn_w = interp_mean['attention'].cpu().numpy()
if attn_w.ndim == 3:
    attn_w = attn_w.mean(axis=1)
attn_mean = np.nanmean(attn_w, axis=0); attn_std = np.nanstd(attn_w, axis=0)
pd.DataFrame({'Position': [f'lag_{i+1}' for i in range(attn_w.shape[1])],
              'Attention_mean': attn_mean,
              'Attention_std': attn_std}).to_excel(
    f"{OUTPUT_DIR}/tft_attention_weights.xlsx", index=False)

# 8.2 Variable importance: pre-impoundment vs normal operation
pre_start = int(df[df['date'].dt.year == 1993].index[0])
pre_end = int(df[df['date'].dt.year == 2002].index[-1])
norm_start = int(df[df['date'].dt.year == 2011].index[0])
norm_end = int(df[df['date'].dt.year == 2025].index[-1])
pre_ds = TimeSeriesDataSet.from_dataset(
    train_dataset, df_exp.iloc[pre_start:pre_end + 1],
    min_prediction_idx=pre_start + OPT_SEQ, stop_randomization=True)
norm_ds = TimeSeriesDataSet.from_dataset(
    train_dataset, df_exp.iloc[norm_start - OPT_SEQ:norm_end + 1],
    min_prediction_idx=norm_start, stop_randomization=True)
pre_raw = tft.predict(pre_ds.to_dataloader(train=False,
                    batch_size=int(best_params['batch_size']), num_workers=0),
                    mode="raw", trainer_kwargs=dict(
                    logger=False, enable_progress_bar=False, enable_model_summary=False,
                    enable_checkpointing=False, accelerator="auto"))
norm_raw = tft.predict(norm_ds.to_dataloader(train=False,
                     batch_size=int(best_params['batch_size']), num_workers=0),
                     mode="raw", trainer_kwargs=dict(
                     logger=False, enable_progress_bar=False, enable_model_summary=False,
                     enable_checkpointing=False, accelerator="auto"))
pre_interp = tft.interpret_output(pre_raw, reduction="none")
norm_interp = tft.interpret_output(norm_raw, reduction="none")
enc_names = list(tft.encoder_variables)
pre_enc = pre_interp["encoder_variables"].mean(dim=0).cpu().numpy()
norm_enc = norm_interp["encoder_variables"].mean(dim=0).cpu().numpy()
dec_names = list(tft.decoder_variables)
pre_dec = pre_interp["decoder_variables"].mean(dim=0).cpu().numpy()
norm_dec = norm_interp["decoder_variables"].mean(dim=0).cpu().numpy()
with pd.ExcelWriter(f"{OUTPUT_DIR}/tft_variable_importance_period_comparison.xlsx") as writer:
    pd.DataFrame({'Variable': enc_names, 'Pre-impoundment (1993-2002)': pre_enc,
                  'Normal operation (2011-2025)': norm_enc}).to_excel(
        writer, sheet_name='Encoder', index=False)
    pd.DataFrame({'Variable': dec_names, 'Pre-impoundment (1993-2002)': pre_dec,
                  'Normal operation (2011-2025)': norm_dec}).to_excel(
        writer, sheet_name='Decoder', index=False)
print("\n===== Encoder Variable Importance: Pre-impoundment vs Normal Operation =====")
vi_tbl = PrettyTable(); vi_tbl.field_names = ['Variable', 'Pre-impoundment', 'Normal operation']
for i, v in enumerate(enc_names):
    vi_tbl.add_row([v, f"{pre_enc[i]:.4f}", f"{norm_enc[i]:.4f}"])
print(vi_tbl)
fig, axes = plt.subplots(1, 2, figsize=(18, 6)); bh = 0.35
ax = axes[0]; yp = np.arange(len(enc_names))
ax.barh(yp - bh/2, pre_enc, bh, label='Pre-impoundment (1993-2002)', color='#1f77b4')
ax.barh(yp + bh/2, norm_enc, bh, label='Normal operation (2011-2025)', color='#d62728')
ax.set_yticks(yp); ax.set_yticklabels(enc_names, fontsize=9); ax.invert_yaxis()
ax.set_xlabel('Variable importance'); ax.set_title('Encoder Variables')
ax.legend(fontsize=10); ax.grid(alpha=0.3, axis='x')
ax = axes[1]; yp = np.arange(len(dec_names))
ax.barh(yp - bh/2, pre_dec, bh, label='Pre-impoundment (1993-2002)', color='#1f77b4')
ax.barh(yp + bh/2, norm_dec, bh, label='Normal operation (2011-2025)', color='#d62728')
ax.set_yticks(yp); ax.set_yticklabels(dec_names, fontsize=9); ax.invert_yaxis()
ax.set_xlabel('Variable importance'); ax.set_title('Decoder Variables')
ax.legend(fontsize=10); ax.grid(alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/tft_variable_importance_period_comparison.png",
            dpi=300, bbox_inches='tight')
plt.close()

#%% ===================== 9. Visualization =====================
# 9.1 Scatter plots
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
colors = {'Training': '#1f77b4', 'Validation': '#ff7f0e', 'Test': '#2ca02c'}
for j, p in enumerate(periods):
    ax = axes[j]; mask = result_df['period'] == p
    yt = result_df.loc[mask, 'downstream_water_temp']
    yp = result_df.loc[mask, 'downstream_water_temp_sim']
    ax.scatter(yt, yp, alpha=0.6, s=15, c=colors[p])
    lo = min(yt.min(), yp.min()); hi = max(yt.max(), yp.max())
    ax.plot([lo, hi], [lo, hi], 'r--', lw=1.5)
    ax.set_xlabel('Observed (degC)'); ax.set_ylabel('Simulated (degC)')
    ax.set_title(f"Water Temperature - {p}"); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/1to1_scatter_plots.png", dpi=300, bbox_inches='tight')
plt.close()

# 9.2 Mean attention over lag positions
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(np.arange(1, len(attn_mean) + 1), attn_mean, 'o-', color='#1f77b4', lw=2)
ax.fill_between(np.arange(1, len(attn_mean) + 1), attn_mean - attn_std,
                attn_mean + attn_std, alpha=0.2, color='#1f77b4')
ax.set_xlabel('Lag position (1 = oldest)'); ax.set_ylabel('Mean attention weight')
ax.set_title('TFT Encoder Self-attention over Lag Positions'); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/tft_attention_weights.png", dpi=300, bbox_inches='tight')
plt.close()

# 9.3 95% CI plot (test)
test_df = result_df[result_df['period'] == 'Test'].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(test_df['date'], test_df['downstream_water_temp'], 'k-', label='Observed', lw=1.5)
ax.plot(test_df['date'], test_df['downstream_water_temp_sim'], 'r-', label='Simulated (median)', lw=1.2)
ax.fill_between(test_df['date'], test_df['watertemp_lower_95'],
                test_df['watertemp_upper_95'], alpha=0.2, color='red', label='95% CI')
ax.set_ylabel('Water Temperature (degC)'); ax.set_xlabel('Date')
ax.set_title('TFT-only Simulation with 95% Confidence Interval (Test)')
ax.legend(fontsize=11); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/confidence_interval_95.png", dpi=300, bbox_inches='tight')
plt.close()

#%% ===================== 10. Iterative Rolling Simulation =====================
# Each period is rolled independently, starting from an observed encoder window.
# There is no GAT in this ablation: window rows come directly from df_exp, and
# only the simulated median target is fed back.
def run_rolling_simulation(start_idx, n_steps):
    cur_window = df_exp.loc[start_idx - OPT_SEQ:start_idx - 1].copy().reset_index(drop=True)
    t_med, t_lo, t_hi = [], [], []
    for step in range(n_steps):
        next_idx = start_idx + step
        next_row = df_exp.loc[next_idx].to_dict()
        pred_df = pd.concat([cur_window, pd.DataFrame([next_row])], ignore_index=True)
        step_ds = TimeSeriesDataSet.from_dataset(
            train_dataset, pred_df, min_prediction_idx=int(next_idx),
            stop_randomization=True, predict=True)
        step_dl = step_ds.to_dataloader(train=False, batch_size=1, num_workers=0)
        step_raw = tft.predict(step_dl, mode="raw", trainer_kwargs=dict(
            logger=False, enable_progress_bar=False, enable_model_summary=False,
            enable_checkpointing=False, accelerator="auto"))
        tt = step_raw['prediction'].cpu().numpy()[0, 0, :]
        t_med.append(float(tt[1])); t_lo.append(float(tt[0])); t_hi.append(float(tt[2]))
        new_row = next_row.copy()
        new_row['downstream_water_temp'] = float(tt[1])
        cur_window = pd.concat([cur_window.iloc[1:], pd.DataFrame([new_row])],
                               ignore_index=True)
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
    res = run_rolling_simulation(start, steps)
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
        row.append(calc_metrics(result_df.loc[mask, 'downstream_water_temp'],
                                result_df.loc[mask, 'downstream_water_temp_sim_rolling'],
                                t_high_thresh, t_low_thresh)[i])
    roll_table.add_row(row)
print(roll_table)
roll_metrics_df = pd.DataFrame(index=metrics_cols)
for p in periods:
    mask = result_df['period'] == p
    roll_metrics_df[f'{p}_WaterTemp'] = calc_metrics(
        result_df.loc[mask, 'downstream_water_temp'],
        result_df.loc[mask, 'downstream_water_temp_sim_rolling'],
        t_high_thresh, t_low_thresh)
for p in periods:
    mask = result_df['period'] == p
    roll_metrics_df.loc['CI_Coverage(%)', f'{p}_WaterTemp'] = calc_ci_coverage(
        result_df.loc[mask, 'downstream_water_temp'],
        result_df.loc[mask, 'watertemp_rolling_lower95'],
        result_df.loc[mask, 'watertemp_rolling_upper95'])
with pd.ExcelWriter(f"{OUTPUT_DIR}/performance_metrics.xlsx") as writer:
    metrics_df.to_excel(writer, sheet_name="One-step")
    roll_metrics_df.to_excel(writer, sheet_name="Rolling")
result_df[['date', 'period', 'downstream_discharge', 'downstream_water_temp',
           'downstream_water_temp_sim_rolling', 'watertemp_rolling_lower95',
           'watertemp_rolling_upper95']].to_excel(
    f"{OUTPUT_DIR}/rolling_simulation_comparison.xlsx", index=False)

test_df = result_df[result_df['period'] == 'Test'].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(test_df['date'], test_df['downstream_water_temp'], 'k-', label='Observed', lw=1.5)
ax.plot(test_df['date'], test_df['downstream_water_temp_sim'], 'b-', alpha=0.7,
        label='One-step simulation', lw=1.0)
ax.plot(test_df['date'], test_df['downstream_water_temp_sim_rolling'], 'r-', alpha=0.7,
        label='Rolling simulation', lw=1.0)
ax.fill_between(test_df['date'], test_df['watertemp_rolling_lower95'],
                test_df['watertemp_rolling_upper95'], alpha=0.15, color='red',
                label='Rolling 95% CI')
ax.set_ylabel('Water Temperature (degC)'); ax.set_xlabel('Date')
ax.set_title('TFT-only: One-step vs Rolling Simulation (Test)')
ax.legend(fontsize=11); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/rolling_vs_onestep.png", dpi=300, bbox_inches='tight')
plt.close()

#%% ==================== Succeed ====================
print(f"\nAll results saved to {OUTPUT_DIR}/")
