"""Your submission entry point — The Optimized AI Builder Submission.
Features: 2-layer Bidirectional GRU, Ego-motion compensation, Residual prediction.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from pathlib import Path
import numpy as np
import joblib

MODEL_PATH = Path(__file__).parent / "model.pkl"
HORIZON_KEYS = ["bbox_500ms", "bbox_1000ms", "bbox_1500ms", "bbox_2000ms"]
HORIZONS_FRAMES = [8, 15, 23, 30]

class CrossingModel(nn.Module):
    def __init__(self, input_dim=10, hidden_dim=256):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True, num_layers=2, bidirectional=True, dropout=0.3)
        combined_dim = 2 * hidden_dim
        self.intent_head = nn.Sequential(
            nn.Linear(combined_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )
        self.traj_head = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 16)
        )
        
    def forward(self, x):
        out, _ = self.gru(x)
        h = out[:, -1, :] 
        logits_intent = self.intent_head(h).squeeze(-1)
        traj_res = self.traj_head(h)
        return logits_intent, traj_res

_cached_data = None
_cached_model = None
_cached_hgb = None

def _load_models():
    global _cached_model, _cached_hgb, _cached_data
    if _cached_data is None:
        _cached_data = joblib.load(MODEL_PATH)
        
    if _cached_model is None:
        model = CrossingModel()
        model.load_state_dict(_cached_data['nn_state_dict'])
        model.eval()
        _cached_model = model
        
    if _cached_hgb is None:
        _cached_hgb = _cached_data['hgb_model']
        
    return _cached_model, _cached_hgb

def predict(request: dict) -> dict:
    model, hgb = _load_models()
    
    hist = np.stack(request["bbox_history"]) # (16, 4)
    fw, fh = request["frame_w"], request["frame_h"]
    ego_s = np.array(request["ego_speed_history"], dtype=np.float32)
    ego_y = np.array(request["ego_yaw_history"], dtype=np.float32)
    
    # 1. HGB Intent Features
    last_box_norm = hist[-1] / [fw, fh, fw, fh]
    v_short = (hist[-1] - hist[-5]) / (4 * fw)
    v_long = (hist[-1] - hist[-16]) / (15 * fw)
    area_end = (hist[-1, 2] - hist[-1, 0]) * (hist[-1, 3] - hist[-1, 1])
    area_start = (hist[0, 2] - hist[0, 0]) * (hist[0, 3] - hist[0, 1])
    area_delta = (area_end - area_start) / (fw * fh)
    
    hgb_feats = np.array([[*last_box_norm, *v_short, *v_long, ego_s[-1], ego_y[-1], area_delta]])
    hgb_prob = hgb.predict_proba(hgb_feats)[0, 1]

    # 2. Ego-motion Compensation (Geometric)
    dt = 1/15.0
    f_approx = 1500.0 
    cum_yaw = np.cumsum(ego_y) * dt
    yaw_offsets = cum_yaw * f_approx
    
    hist_comp = hist.copy().astype(np.float32)
    hist_comp[:, [0, 2]] += yaw_offsets[:, None]
    
    # 3. NN Preprocess features
    cx = (hist_comp[:, 0] + hist_comp[:, 2]) * 0.5 / fw
    cy = (hist_comp[:, 1] + hist_comp[:, 3]) * 0.5 / fh
    w = (hist_comp[:, 2] - hist_comp[:, 0]) / fw
    h = (hist_comp[:, 3] - hist_comp[:, 1]) / fh
    
    # Safety checks
    cx = np.nan_to_num(cx, nan=0.5)
    cy = np.nan_to_num(cy, nan=0.5)
    w = np.nan_to_num(w, nan=0.05)
    h = np.nan_to_num(h, nan=0.1)

    vx = np.diff(cx, prepend=cx[0])
    vy = np.diff(cy, prepend=cy[0])
    area = w * h
    aspect = h / (w + 1e-6)
    
    x = np.stack([cx, cy, w, h, vx, vy, area, aspect, ego_s/20.0, ego_y], axis=1).astype(np.float32)
    if not np.isfinite(x).all():
        x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
    
    x_tensor = torch.tensor(x).unsqueeze(0)
    
    with torch.no_grad():
        logits_intent, traj_res = model(x_tensor)
        nn_intent_prob = torch.sigmoid(logits_intent[0] - 1.20).item()
        
    # Hybrid Intent: Weighted blend (leaning on HGB for intent)
    final_intent = 0.7 * hgb_prob + 0.3 * nn_intent_prob
    
    # Phase 4: Reconstruct from Residuals
    res = traj_res[0].numpy() # (16,)
    if not np.isfinite(res).all():
        res = np.nan_to_num(res, nan=0.0)
    
    # Raw constant velocity baseline
    raw_hist = hist
    raw_cx = (raw_hist[-1, 0] + raw_hist[-1, 2]) * 0.5 / fw
    raw_cy = (raw_hist[-1, 1] + raw_hist[-1, 3]) * 0.5 / fh
    raw_vx = np.mean(np.diff((raw_hist[-5:, 0] + raw_hist[-5:, 2]) * 0.5)) / fw
    raw_vy = np.mean(np.diff((raw_hist[-5:, 1] + raw_hist[-5:, 3]) * 0.5)) / fh
    
    cur_w, cur_h = (raw_hist[-1, 2] - raw_hist[-1, 0]) / fw, (raw_hist[-1, 3] - raw_hist[-1, 1]) / fh
    
    out = {"intent": float(np.clip(final_intent, 0.0, 1.0))}
    for i, key in enumerate(HORIZON_KEYS):
        h_step = HORIZONS_FRAMES[i]
        cv_cx = raw_cx + raw_vx * h_step
        cv_cy = raw_cy + raw_vy * h_step
        
        # Add residuals
        pred_cx = (cv_cx + res[i*4 + 0]) * fw
        pred_cy = (cv_cy + res[i*4 + 1]) * fh
        pred_w = (cur_w + res[i*4 + 2]) * fw
        pred_h = (cur_h + res[i*4 + 3]) * fh
        
        # Clamp to frame boundaries for stability
        pred_cx = np.clip(pred_cx, -fw, 2*fw)
        pred_cy = np.clip(pred_cy, -fh, 2*fh)
        pred_w = np.clip(pred_w, 2.0, fw)
        pred_h = np.clip(pred_h, 2.0, fh)

        out[key] = [
            float(pred_cx - pred_w/2), 
            float(pred_cy - pred_h/2), 
            float(pred_cx + pred_w/2), 
            float(pred_cy + pred_h/2)
        ]
        
    return out
