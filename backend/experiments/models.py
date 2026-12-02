"""Ba mô hình được so sánh: Random Forest, XGBoost, Autoencoder và các kỹ thuật xử lý mất cân bằng.

Nguyên tắc chống rò rỉ dữ liệu:
- Mọi phép biến đổi (log, cắt ngưỡng, StandardScaler) chỉ fit trên tập huấn luyện.
- SMOTE chỉ áp dụng lên tập huấn luyện; tập xác thực/kiểm thử giữ nguyên phân bố thật.
- Autoencoder chỉ học trên giao dịch hợp lệ của tập huấn luyện; early stopping dùng giao dịch hợp lệ của tập xác thực.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ffd import config as C
from ffd.features import NUMERIC_FEATURES
from ffd.models import AnomalyPreprocessor, train_xgboost

from .common import SMOKE, log

# ----------------------------------------------------------------- cấu hình
RF_PARAMS = {"n_estimators": 200, "max_features": "sqrt", "min_samples_leaf": 2, "max_samples": 0.25,
             "n_jobs": -1, "random_state": C.SEED}
SMOTE_RATIO = 0.10           # sau SMOTE: số gian lận = 10% số hợp lệ
SMOTE_K = 5
AE_HIDDEN = (64, 32)
AE_BOTTLENECK = 8
AE_PARAMS = {"lr": 1e-3, "weight_decay": 1e-5, "batch_size": 2048, "max_epochs": 40, "patience": 5}
XGB_SMOKE = {}
if SMOKE:  # chạy thử nhanh
    RF_PARAMS["n_estimators"] = 10
    AE_PARAMS["max_epochs"] = 2
    XGB_SMOKE = {"n_estimators": 30}
    SMOTE_RATIO = 0.5

# Đặc trưng rời rạc khi nội suy SMOTE-NC: loại dịch vụ, giờ, thứ, ban đêm
SMOTE_CATEGORICAL = ["category_code", "hour", "day_of_week", "is_night"]
SKEWED = ["amt", "log_amt", "amt_ratio_card_mean", "n_tx_1h", "n_tx_24h", "n_tx_7d", "amt_sum_24h", "hours_since_prev",
          "dist_home_merch_km", "dist_prev_merch_km", "speed_kmh"]


# ----------------------------------------------------------------- tiền xử lý cho SMOTE
class SmoteSpace:
    """Không gian để SMOTE đo khoảng cách: log1p các cột lệch phải + StandardScaler (fit trên train).

    Biến đổi đơn điệu theo từng cột nên không ảnh hưởng tới mô hình cây, nhưng giúp k-NN của SMOTE không bị
    các cột có thang đo lớn (amt, speed_kmh...) lấn át.
    """

    def __init__(self, categories: list[str]):
        self.categories = categories
        # log_amt trùng thông tin với amt (sau log1p) nên không đưa vào khoảng cách, tính lại sau khi nội suy
        self.cont = [c for c in NUMERIC_FEATURES if c not in SMOTE_CATEGORICAL and c != "log_amt"]
        self.skewed = [c for c in SKEWED if c in self.cont]

    def _cont(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.cont].astype("float64").copy()
        x[self.skewed] = np.log1p(x[self.skewed].clip(lower=0))
        return x.to_numpy()

    def fit(self, df: pd.DataFrame) -> "SmoteSpace":
        self.scaler_ = StandardScaler().fit(self._cont(df))
        return self

    def to_smote(self, df: pd.DataFrame) -> np.ndarray:
        cat_code = df["category"].map({c: i for i, c in enumerate(self.categories)}).to_numpy()
        disc = np.column_stack([cat_code, df["hour"], df["day_of_week"], df["is_night"]])
        return np.column_stack([self.scaler_.transform(self._cont(df)), disc])

    def from_smote(self, z: np.ndarray, feature_cols: list[str]) -> pd.DataFrame:
        """Đưa mẫu (kể cả mẫu tổng hợp) về đúng không gian đặc trưng gốc để huấn luyện mô hình."""
        n_cont = len(self.cont)
        cont = pd.DataFrame(self.scaler_.inverse_transform(z[:, :n_cont]), columns=self.cont)
        cont[self.skewed] = np.expm1(cont[self.skewed])
        disc = z[:, n_cont:].round().astype(int)
        out = cont
        out["hour"], out["day_of_week"], out["is_night"] = disc[:, 1], disc[:, 2], disc[:, 3]
        out["log_amt"] = np.log1p(out["amt"].clip(lower=0))
        for i, c in enumerate(self.categories):
            out[f"cat_{c}"] = (disc[:, 0] == i).astype("int8")
        return out[feature_cols]


def apply_smote(train_df: pd.DataFrame, feature_cols: list[str], categories: list[str]):
    """SMOTE-NC chỉ trên tập huấn luyện. Trả về (X_res, y_res, thông tin, mẫu PCA để vẽ hình)."""
    t0 = time.time()
    space = SmoteSpace(categories).fit(train_df)
    z = space.to_smote(train_df)
    y = train_df[C.TARGET].to_numpy()
    n_cont = len(space.cont)
    sm = SMOTENC(categorical_features=list(range(n_cont, z.shape[1])), sampling_strategy=SMOTE_RATIO,
                 k_neighbors=SMOTE_K, random_state=C.SEED)
    z_res, y_res = sm.fit_resample(z, y)
    # imblearn giữ nguyên các mẫu gốc ở đầu và nối mẫu tổng hợp vào cuối: giữ mẫu gốc đúng giá trị ban đầu
    synth = space.from_smote(z_res[len(y):], feature_cols)
    X_res = pd.concat([train_df[feature_cols].reset_index(drop=True), synth], ignore_index=True)
    info = {"before": {"legit": int((y == 0).sum()), "fraud": int((y == 1).sum())},
            "after": {"legit": int((y_res == 0).sum()), "fraud": int((y_res == 1).sum())},
            "synthetic": int(len(y_res) - len(y)), "ratio": SMOTE_RATIO, "k_neighbors": SMOTE_K,
            "seconds": time.time() - t0}
    log(f"  SMOTE-NC: gian lận {info['before']['fraud']:,} -> {info['after']['fraud']:,} "
        f"(+{info['synthetic']:,} mẫu tổng hợp, {info['seconds']:.0f}s)")
    # imblearn đặt mẫu tổng hợp ở cuối mảng
    viz = {"z_orig": z[: len(y)][:, :n_cont], "y_orig": y, "z_synth": z_res[len(y):][:, :n_cont]}
    return X_res, y_res, info, viz


# ----------------------------------------------------------------- Random Forest
def train_rf(X, y, class_weight=None) -> RandomForestClassifier:
    model = RandomForestClassifier(class_weight=class_weight, **RF_PARAMS)
    return model.fit(X, y)


# ----------------------------------------------------------------- XGBoost
def train_xgb_custom(X_train, y_train, X_val, y_val, scale_pos_weight: float) -> XGBClassifier:
    model = XGBClassifier(scale_pos_weight=scale_pos_weight, random_state=C.SEED, **{**C.XGB_PARAMS, **XGB_SMOKE})
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model


def train_xgb_class_weights(X_train, y_train, X_val, y_val) -> XGBClassifier:
    """Đúng hàm huấn luyện mà hệ thống triển khai sử dụng (ffd.models.train_xgboost)."""
    return train_xgboost(X_train, y_train, X_val, y_val)


# ----------------------------------------------------------------- Autoencoder
def build_autoencoder(n_in: int, hidden=AE_HIDDEN, bottleneck=AE_BOTTLENECK):
    import torch.nn as nn

    h1, h2 = hidden

    class AE(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(nn.Linear(n_in, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(),
                                         nn.Linear(h2, bottleneck))
            self.decoder = nn.Sequential(nn.ReLU(), nn.Linear(bottleneck, h2), nn.ReLU(), nn.Linear(h2, h1), nn.ReLU(),
                                         nn.Linear(h1, n_in))

        def forward(self, x):
            return self.decoder(self.encoder(x))

    return AE()


class AutoencoderDetector:
    """Autoencoder học tái tạo giao dịch hợp lệ; điểm bất thường = sai số tái tạo MSE."""

    def __init__(self, cols: list[str], hidden=AE_HIDDEN, bottleneck=AE_BOTTLENECK):
        self.cols = cols
        self.hidden, self.bottleneck = tuple(hidden), int(bottleneck)

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame) -> "AutoencoderDetector":
        import torch

        torch.manual_seed(C.SEED)
        np.random.seed(C.SEED)
        torch.set_num_threads(max(1, torch.get_num_threads()))
        legit_tr = train_df[train_df[C.TARGET] == 0]
        self.prep = AnomalyPreprocessor(self.cols).fit(legit_tr)
        Xtr = torch.from_numpy(self.prep.transform(legit_tr))
        Xval_legit = torch.from_numpy(self.prep.transform(val_df[val_df[C.TARGET] == 0]))
        Xval_all = torch.from_numpy(self.prep.transform(val_df))
        y_val = val_df[C.TARGET].to_numpy()

        self.model = build_autoencoder(Xtr.shape[1], self.hidden, self.bottleneck)
        opt = torch.optim.Adam(self.model.parameters(), lr=AE_PARAMS["lr"], weight_decay=AE_PARAMS["weight_decay"])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
        loss_fn = torch.nn.MSELoss()
        bs = AE_PARAMS["batch_size"]
        best, best_state, wait = np.inf, None, 0
        self.history = []
        n_params = sum(p.numel() for p in self.model.parameters())
        h1, h2 = self.hidden
        log(f"  Autoencoder {Xtr.shape[1]}-{h1}-{h2}-{self.bottleneck}-{h2}-{h1}-"
            f"{Xtr.shape[1]} ({n_params:,} tham số), huấn luyện trên {len(Xtr):,} giao dịch hợp lệ")
        for epoch in range(1, AE_PARAMS["max_epochs"] + 1):
            t0 = time.time()
            self.model.train()
            perm = torch.randperm(len(Xtr))
            total = 0.0
            for i in range(0, len(Xtr), bs):
                xb = Xtr[perm[i:i + bs]]
                opt.zero_grad()
                loss = loss_fn(self.model(xb), xb)
                loss.backward()
                opt.step()
                total += loss.item() * len(xb)
            train_loss = total / len(Xtr)
            val_loss = float(self._errors(Xval_legit).mean())
            val_pr_auc = float(average_precision_score(y_val, self._errors(Xval_all)))
            sched.step(val_loss)
            lr = opt.param_groups[0]["lr"]
            self.history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                                 "val_pr_auc": val_pr_auc, "lr": lr, "seconds": time.time() - t0})
            log(f"    epoch {epoch:2d}  train_loss {train_loss:.5f}  val_loss {val_loss:.5f}  "
                f"val_PR-AUC {val_pr_auc:.4f}  lr {lr:.1e}  ({time.time() - t0:.1f}s)")
            if val_loss < best - 1e-5:
                best, wait = val_loss, 0
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                wait += 1
                if wait >= AE_PARAMS["patience"]:
                    log(f"    Early stopping tại epoch {epoch} (tốt nhất: epoch {epoch - wait})")
                    break
        self.model.load_state_dict(best_state)
        self.best_epoch = int(np.argmin([h["val_loss"] for h in self.history]) + 1)
        self.n_params = n_params
        return self

    def _errors(self, X) -> np.ndarray:
        import torch

        self.model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 65536):
                xb = X[i:i + 65536]
                out.append(((self.model(xb) - xb) ** 2).mean(dim=1).numpy())
        return np.concatenate(out)

    def score(self, df: pd.DataFrame) -> np.ndarray:
        import torch

        return self._errors(torch.from_numpy(self.prep.transform(df)))
