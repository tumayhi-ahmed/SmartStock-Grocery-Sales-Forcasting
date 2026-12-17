"""Daily store-sales forecasts for any future dates with the LSTM of Objective 1 (Experiment E3).

The network is the same as in scripts/obj1_seasons.py (28 past days of log sales + the calendar of the next
28 days -> the next 28 days; 32 hidden units, Adam 0.005, 300 epochs, seed 42), but trained once on ALL the
days of a run. Dates further than 28 days ahead are forecast block by block, feeding each block's forecast
back in as history. The trained network is saved next to the run's results, so it is trained only once per
data version.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed" / "ayman"
CAL = ROOT / "data" / "calendars" / "ayman_calendar.csv"
O1 = ROOT / "outputs" / "ayman" / "obj1"
L, H, SEED, EPOCHS = 28, 28, 42, 300
FLAGS = ["holiday", "pre_festival", "festival_period", "payday_window", "school_holiday", "ramadan"]


def calendar() -> pd.DataFrame:
    """One row per day with the model's calendar flags (same definitions as obj1_seasons.load)."""
    cal = pd.read_csv(CAL, parse_dates=["date"]).fillna({"public_holiday": "", "festival": ""})
    cal["holiday"] = (cal.public_holiday != "").astype(int)
    cal["pre_festival"] = 0
    cal["festival_period"] = 0
    for f in cal.loc[cal.festival_day == 1, "date"]:
        cal.loc[(cal.date >= f - pd.Timedelta(days=7)) & (cal.date < f), "pre_festival"] = 1
        cal.loc[(cal.date >= f) & (cal.date <= f + pd.Timedelta(days=2)), "festival_period"] = 1
    # name of the nearest festival, for display
    cal["note"] = cal.public_holiday
    return cal


def history(run: str) -> pd.DataFrame:
    d = pd.read_csv(PROC / f"daily_store_{run}.csv", parse_dates=["date"])
    d = d.merge(calendar(), on="date", how="left")
    d["y_raw"] = d.sales_rm.where(d.open == 1)
    d["y"] = d.y_raw.interpolate(limit_direction="both")
    return d


def cols(run: str) -> list[str]:
    return FLAGS + (["after_expansion"] if run.startswith("A") else [])


def cal_matrix(df: pd.DataFrame, run: str) -> np.ndarray:
    x = df.copy()
    if "after_expansion" not in x or x["after_expansion"].isna().any():
        x["after_expansion"] = 1  # every future day is after the expansion
    dow = np.eye(7)[x.date.dt.dayofweek.values]
    return np.hstack([x[cols(run)].values.astype(float), dow])


def _net(n_cal: int):
    import torch

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = torch.nn.LSTM(1, 32, batch_first=True)
            self.head = torch.nn.Sequential(torch.nn.Linear(32 + n_cal, 64), torch.nn.ReLU(), torch.nn.Linear(64, H))

        def forward(self, x, c):
            _, (h, _) = self.lstm(x)
            return self.head(torch.cat([h[-1], c], dim=1))

    return Net()


def data_hash(run: str) -> str:
    """Fingerprint of the daily sales file, so the saved network is reused only for the same data
    (file contents, not modification time, so it also works after copying or cloning the folder)."""
    return hashlib.md5((PROC / f"daily_store_{run}.csv").read_bytes()).hexdigest()


def model_path(run: str) -> Path:
    return O1 / run / "lstm_final.pt"


def train(run: str) -> dict:
    """Train on every day of the run and save. Returns the bundle used by forecast()."""
    import torch
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    d = history(run)
    cal = cal_matrix(d, run)
    ly = np.log(d.y.values)
    mu, sd = float(ly.mean()), float(ly.std() + 1e-9)
    z = (ly - mu) / sd
    X, C, Y = [], [], []
    for t in range(L, len(z) - H + 1):
        X.append(z[t - L:t]); C.append(cal[t:t + H].ravel()); Y.append(z[t:t + H])
    X = torch.tensor(np.array(X), dtype=torch.float32).unsqueeze(-1)
    C = torch.tensor(np.array(C), dtype=torch.float32)
    Y = torch.tensor(np.array(Y), dtype=torch.float32)
    net = _net(C.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    for _ in range(EPOCHS):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(net(X, C), Y)
        loss.backward()
        opt.step()
    bundle = dict(state=net.state_dict(), mu=mu, sd=sd, n_cal=int(C.shape[1]), run=run,
                  last_date=str(d.date.max().date()), data_hash=data_hash(run), loss=float(loss.item()))
    try:
        torch.save(bundle, model_path(run))
    except OSError:  # read-only folder (e.g. some hosting services): keep it in memory only
        pass
    return bundle


def load_or_train(run: str) -> dict:
    import torch
    p = model_path(run)
    if p.exists():
        b = torch.load(p, weights_only=False, map_location="cpu")
        if b.get("data_hash") == data_hash(run):
            return b
    return train(run)


def band(run: str) -> tuple[float, float]:
    """10th and 90th percentiles of log(actual / forecast) for the LSTM in the back-test (all horizons)."""
    p = O1 / run / "forecasts_backtest.csv"
    if not p.exists():
        return -0.15, 0.15
    P = pd.read_csv(p)
    P = P[(P.model == "LSTM") & P.actual.notna() & (P.actual > 0) & (P.forecast > 0)]
    r = np.log(P.actual / P.forecast)
    return float(r.quantile(0.10)), float(r.quantile(0.90))


def forecast(run: str, bundle: dict, end: pd.Timestamp, flags: pd.DataFrame | None = None) -> pd.DataFrame:
    """Forecast every day from the day after the data ends to `end`.

    flags: optional table with column date and any of FLAGS, to override the calendar (what-if)."""
    import torch
    d = history(run)
    start = d.date.max() + pd.Timedelta(days=1)
    n_blocks = int(np.ceil(((end - start).days + 1) / H))
    fut = pd.DataFrame({"date": pd.date_range(start, periods=n_blocks * H, freq="D")})
    cal = calendar()
    fut = fut.merge(cal, on="date", how="left")
    day = fut.date.dt.day
    fut["payday_window"] = fut.payday_window.fillna(((day >= 25) | (day <= 5)).astype(int))
    fut[FLAGS] = fut[FLAGS].fillna(0)
    fut["note"] = fut.note.fillna("")
    if flags is not None and len(flags):
        f = flags.set_index("date")
        for c in FLAGS:
            if c in f:
                m = fut.date.isin(f.index)
                fut.loc[m, c] = fut.loc[m, "date"].map(f[c]).astype(int).values
    fut["after_expansion"] = 1
    C = cal_matrix(fut, run)
    net = _net(bundle["n_cal"])
    net.load_state_dict(bundle["state"])
    net.eval()
    mu, sd = bundle["mu"], bundle["sd"]
    z = list((np.log(d.y.values) - mu) / sd)
    out = []
    with torch.no_grad():
        for k in range(n_blocks):
            x = torch.tensor(z[-L:], dtype=torch.float32).view(1, L, 1)
            c = torch.tensor(C[k * H:(k + 1) * H].ravel(), dtype=torch.float32).view(1, -1)
            pz = net(x, c).numpy().ravel()
            z.extend(pz.tolist())
            out.extend(pz.tolist())
    lo, hi = band(run)
    fut["block"] = np.arange(len(fut)) // H + 1
    widen = np.sqrt(fut.block.values)  # wider ranges for blocks fed by earlier forecasts
    fut["forecast"] = np.exp(np.array(out) * sd + mu)
    fut["low80"] = fut.forecast * np.exp(lo * widen)
    fut["high80"] = fut.forecast * np.exp(hi * widen)
    return fut[fut.date <= end].reset_index(drop=True)
