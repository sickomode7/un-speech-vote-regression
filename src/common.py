from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "panel.csv"
def split(session):
    if session <= 60: return "train"
    if session <= 68: return "validation"
    if session <= 77: return "test"
    return "unused"
def load_panel():
    d = pd.read_csv(PANEL).dropna(subset=["text", "alignment"]).copy()
    d["split"] = d.session.map(split)
    return d[d.split != "unused"].reset_index(drop=True)
def metrics(y, pred):
    rho = spearmanr(y, pred).statistic if len(np.unique(pred)) > 1 and len(np.unique(y)) > 1 else float("nan")
    return {"spearman_rho": float(rho), "mae": float(np.mean(np.abs(np.asarray(y)-np.asarray(pred))))}
def country_mean(train, data):
    means = train.groupby("country").alignment.mean()
    return data.country.map(means).fillna(train.alignment.mean()).to_numpy()
def evaluate(model, frame, label):
    pred = model.predict(frame.text.tolist())
    return metrics(frame.alignment.to_numpy(), pred), pred
