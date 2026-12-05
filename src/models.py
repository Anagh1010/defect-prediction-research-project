"""
Unified model wrappers for the 3 locked-in architectures:
  1. XGBoost (Tree ensemble)
  2. LightGBM (Tree ensemble)
  3. FT-Transformer via official rtdl_revisiting_models (Deep tabular; exact pos_weight,
     clean X_val early stopping, MPS/CUDA/CPU auto-device, and native Captum support)
"""
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    matthews_corrcoef,
    average_precision_score,
    roc_auc_score,
    f1_score,
)


def get_best_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class _FTContWrapper(nn.Module):
    """Single-tensor forward wrapper around rtdl_revisiting_models.FTTransformer for Captum."""

    def __init__(self, ft_module: nn.Module):
        super().__init__()
        self.ft = ft_module

    def forward(self, x_cont: torch.Tensor) -> torch.Tensor:
        return self.ft(x_cont, None)


class FTTransformerClassifier:
    def __init__(
        self,
        n_features: int,
        scale_pos_weight: float = 1.0,
        seed: int = 42,
        n_blocks: int = 3,
        d_block: int = 32,
        attention_n_heads: int = 4,
        attention_dropout: float = 0.2,
        ffn_d_hidden_multiplier: float = 4.0 / 3.0,
        ffn_dropout: float = 0.1,
        residual_dropout: float = 0.0,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        max_epochs: int = 25,
        patience: int = 5,
    ):
        self.n_features = n_features
        self.scale_pos_weight = float(scale_pos_weight)
        self.seed = seed
        self.n_blocks = n_blocks
        self.d_block = d_block
        self.attention_n_heads = attention_n_heads
        self.attention_dropout = attention_dropout
        self.ffn_d_hidden_multiplier = ffn_d_hidden_multiplier
        self.ffn_dropout = ffn_dropout
        self.residual_dropout = residual_dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.device = get_best_device()
        self.torch_module: Optional[_FTContWrapper] = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "FTTransformerClassifier":
        from rtdl_revisiting_models import FTTransformer

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        ft = FTTransformer(
            n_cont_features=self.n_features,
            cat_cardinalities=[],
            d_out=1,
            n_blocks=self.n_blocks,
            d_block=self.d_block,
            attention_n_heads=self.attention_n_heads,
            attention_dropout=self.attention_dropout,
            ffn_d_hidden_multiplier=self.ffn_d_hidden_multiplier,
            ffn_dropout=self.ffn_dropout,
            residual_dropout=self.residual_dropout,
        )
        self.torch_module = _FTContWrapper(ft).to(self.device)

        pos_w = torch.tensor([self.scale_pos_weight], dtype=torch.float32, device=self.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        optimizer = torch.optim.AdamW(
            self.torch_module.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        X_tr_t = torch.tensor(X_train, dtype=torch.float32)
        y_tr_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
        tr_loader = DataLoader(
            TensorDataset(X_tr_t, y_tr_t), batch_size=self.batch_size, shuffle=True
        )

        has_val = X_val is not None and y_val is not None and len(X_val) > 0
        if has_val:
            X_v_t = torch.tensor(X_val, dtype=torch.float32, device=self.device)
            y_v_t = torch.tensor(y_val, dtype=torch.float32, device=self.device).unsqueeze(1)
            val_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)

        best_val_loss = float("inf")
        best_state = None
        wait = 0

        for _epoch in range(self.max_epochs):
            self.torch_module.train()
            for xb, yb in tr_loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                optimizer.zero_grad()
                logits = self.torch_module(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

            if has_val:
                self.torch_module.eval()
                with torch.no_grad():
                    val_logits = self.torch_module(X_v_t)
                    val_loss = float(val_criterion(val_logits, y_v_t).item())
                if val_loss < best_val_loss - 1e-5:
                    best_val_loss = val_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in self.torch_module.state_dict().items()}
                    wait = 0
                else:
                    wait += 1
                    if wait >= self.patience:
                        break

        if has_val and best_state is not None:
            self.torch_module.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        self.torch_module.eval()
        return self

    def predict_pos_proba(self, X: np.ndarray) -> np.ndarray:
        if self.torch_module is None:
            raise RuntimeError("Model must be fitted before calling predict_pos_proba.")
        self.torch_module.eval()
        X_t = torch.tensor(X, dtype=torch.float32)
        probs = []
        with torch.no_grad():
            for start in range(0, len(X_t), 512):
                xb = X_t[start : start + 512].to(self.device)
                p = torch.sigmoid(self.torch_module(xb)).squeeze(-1).cpu().numpy()
                probs.append(p)
        return np.concatenate(probs, axis=0)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p1 = self.predict_pos_proba(X)
        return np.column_stack([1.0 - p1, p1])


class UnifiedClassifier:
    def __init__(
        self,
        model_name: str,
        feature_names: List[str],
        scale_pos_weight: float = 1.0,
        seed: int = 42,
        ft_params: Optional[Dict] = None,
    ):
        self.model_name = model_name
        self.feature_names = feature_names
        self.scale_pos_weight = float(scale_pos_weight)
        self.seed = seed
        self.ft_params = ft_params or {}
        self.model = None
        self.is_tree = model_name in ("xgboost", "lightgbm")

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "UnifiedClassifier":
        has_val = X_val is not None and y_val is not None and len(X_val) > 0 and len(np.unique(y_val)) > 1

        if self.model_name == "xgboost":
            from xgboost import XGBClassifier

            kwargs = dict(
                n_estimators=400,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=self.scale_pos_weight,
                eval_metric="aucpr",
                random_state=self.seed,
                n_jobs=4,
            )
            if has_val:
                kwargs["early_stopping_rounds"] = 20
            self.model = XGBClassifier(**kwargs)
            if has_val:
                self.model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            else:
                self.model.fit(X_train, y_train)

        elif self.model_name == "lightgbm":
            import lightgbm as lgb
            from lightgbm import LGBMClassifier

            self.model = LGBMClassifier(
                n_estimators=400,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=self.scale_pos_weight,
                metric="average_precision",
                random_state=self.seed,
                n_jobs=1,
                verbose=-1,
            )
            if has_val:
                self.model.fit(
                    X_train,
                    y_train,
                    eval_X=X_val,
                    eval_y=y_val,
                    callbacks=[lgb.early_stopping(stopping_rounds=20, first_metric_only=True, verbose=False)],
                )
            else:
                self.model.fit(X_train, y_train)

        elif self.model_name == "ft_transformer":
            self.model = FTTransformerClassifier(
                n_features=len(self.feature_names),
                scale_pos_weight=self.scale_pos_weight,
                seed=self.seed,
                **self.ft_params,
            ).fit(X_train, y_train, X_val=X_val, y_val=y_val)
        else:
            raise ValueError(f"Unsupported model: {self.model_name}")
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def predict_pos_proba(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X)[:, 1]


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    roc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    pr = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    return {
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "pr_auc": pr,
        "roc_auc": roc,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
