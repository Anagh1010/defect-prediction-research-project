"""
Unified model wrappers for the 3 locked-in architectures:
  1. XGBoost (Tree ensemble)
  2. LightGBM (Tree ensemble)
  3. FT-Transformer via official rtdl_revisiting_models (Deep tabular; exact pos_weight,
     clean X_val early stopping, MPS/CUDA/CPU auto-device, and native Captum support)
"""
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    matthews_corrcoef,
    average_precision_score,
    roc_auc_score,
    f1_score,
)


DEFAULT_TREE_PARAMS: Dict = {
    "n_estimators": 1000,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    # Old value (20) on tiny validation sets stopped at 5-50 trees -> badly under-trained models
    # whose probability level depended on where AP happened to plateau.
    "early_stopping_rounds": 50,
    "n_jobs": 4,
}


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
        predict_batch_size: int = 4096,
    ):
        self.predict_batch_size = int(predict_batch_size)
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

    def _build_module(self) -> _FTContWrapper:
        from rtdl_revisiting_models import FTTransformer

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
        return _FTContWrapper(ft).to(self.device)

    def init_untrained(self, seed: int) -> "FTTransformerClassifier":
        """Freshly (randomly) initialised, untrained network: Adebayo-style model-parameter randomization."""
        torch.manual_seed(seed)
        self.torch_module = self._build_module()
        self.torch_module.eval()
        return self

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "FTTransformerClassifier":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.torch_module = self._build_module()

        pos_w = torch.tensor([self.scale_pos_weight], dtype=torch.float32, device=self.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        optimizer = torch.optim.AdamW(
            self.torch_module.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        # Keep the whole (small, tabular) training set on-device and slice shuffled index batches.
        # Avoids per-batch DataLoader collation + host->device copies (large win on MPS/CUDA).
        X_tr_t = torch.as_tensor(np.asarray(X_train), dtype=torch.float32, device=self.device)
        y_tr_t = torch.as_tensor(np.asarray(y_train), dtype=torch.float32, device=self.device).unsqueeze(1)
        n_train = len(X_tr_t)
        shuffle_gen = torch.Generator().manual_seed(self.seed)

        has_val = X_val is not None and y_val is not None and len(X_val) > 0
        if has_val:
            X_v_t = torch.tensor(X_val, dtype=torch.float32, device=self.device)
            y_v_t = torch.tensor(y_val, dtype=torch.float32, device=self.device).unsqueeze(1)
            val_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)

        best_val_loss = float("inf")
        best_state = None
        wait = 0

        self.epochs_trained = 0
        for _epoch in range(self.max_epochs):
            self.torch_module.train()
            self.epochs_trained += 1
            perm = torch.randperm(n_train, generator=shuffle_gen).to(self.device)
            for start in range(0, n_train, self.batch_size):
                bidx = perm[start : start + self.batch_size]
                xb = X_tr_t[bidx]
                yb = y_tr_t[bidx]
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
        X_t = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        probs = []
        with torch.inference_mode():
            for start in range(0, len(X_t), self.predict_batch_size):
                xb = X_t[start : start + self.predict_batch_size].to(self.device)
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
        tree_params: Optional[Dict] = None,
    ):
        self.model_name = model_name
        self.tree_params = {**DEFAULT_TREE_PARAMS, **(tree_params or {})}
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
        tp = self.tree_params
        es_rounds = int(tp.get("early_stopping_rounds") or 0)
        has_val = (
            es_rounds > 0
            and X_val is not None and y_val is not None and len(X_val) > 0 and len(np.unique(y_val)) > 1
        )

        if self.model_name == "xgboost":
            from xgboost import XGBClassifier

            kwargs = dict(
                n_estimators=int(tp["n_estimators"]),
                max_depth=int(tp["max_depth"]),
                learning_rate=float(tp["learning_rate"]),
                subsample=float(tp["subsample"]),
                colsample_bytree=float(tp["colsample_bytree"]),
                scale_pos_weight=self.scale_pos_weight,
                # PR-AUC is a ranking metric, so it is invariant to the probability-scale shift that
                # class weighting / SMOTE introduce (val logloss would unfairly penalise those regimes).
                eval_metric="aucpr",
                random_state=self.seed,
                n_jobs=int(tp["n_jobs"]),
            )
            if has_val:
                kwargs["early_stopping_rounds"] = es_rounds
            self.model = XGBClassifier(**kwargs)
            if has_val:
                self.model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            else:
                self.model.fit(X_train, y_train)

        elif self.model_name == "lightgbm":
            import lightgbm as lgb
            from lightgbm import LGBMClassifier

            self.model = LGBMClassifier(
                n_estimators=int(tp["n_estimators"]),
                max_depth=int(tp["max_depth"]),
                learning_rate=float(tp["learning_rate"]),
                subsample=float(tp["subsample"]),
                subsample_freq=1,  # bagging is a no-op in LightGBM unless subsample_freq > 0
                colsample_bytree=float(tp["colsample_bytree"]),
                scale_pos_weight=self.scale_pos_weight,
                metric="average_precision",
                random_state=self.seed,
                # Keep LightGBM single-threaded to avoid macOS libomp/OpenMP crashes alongside PyTorch/XGBoost
                n_jobs=1,
                verbose=-1,
            )
            if has_val:
                self.model.fit(
                    X_train,
                    y_train,
                    eval_X=X_val,
                    eval_y=y_val,
                    callbacks=[lgb.early_stopping(stopping_rounds=es_rounds, first_metric_only=True, verbose=False)],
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

    @property
    def n_trees_used(self) -> Optional[int]:
        """Number of boosting rounds actually kept (after early stopping); None for FT-Transformer."""
        if self.model_name == "xgboost":
            bi = getattr(self.model, "best_iteration", None)
            return int(bi) + 1 if bi is not None else int(self.model.n_estimators)
        if self.model_name == "lightgbm":
            bi = getattr(self.model, "best_iteration_", None)
            return int(bi) if bi else int(self.model.n_estimators)
        return None

    def make_sanity_model(self, X_train: np.ndarray, y_train: np.ndarray, seed: int) -> Tuple["UnifiedClassifier", str]:
        """
        Build the randomized reference model for the Adebayo et al. (2018) sanity check.
          - GBDTs: label randomization (fit on permuted labels, no early stopping so the model can
            memorise noise; cheap for trees).
          - FT-Transformer: model-parameter randomization (freshly initialised, untrained network).
            No training needed, which removes ~11% of FT-Transformer wall time.
        """
        if self.is_tree:
            y_shuffled = np.random.default_rng(seed).permutation(y_train)
            rand_clf = UnifiedClassifier(
                self.model_name, self.feature_names, self.scale_pos_weight, seed,
                tree_params={**self.tree_params, "early_stopping_rounds": 0},
            ).fit(X_train, y_shuffled)
            return rand_clf, "label_randomization"

        rand_clf = UnifiedClassifier(
            self.model_name, self.feature_names, self.scale_pos_weight, seed, ft_params=self.ft_params
        )
        rand_clf.model = FTTransformerClassifier(
            n_features=len(self.feature_names),
            scale_pos_weight=self.scale_pos_weight,
            seed=seed,
            **self.ft_params,
        ).init_untrained(seed + 10_007)
        return rand_clf, "parameter_randomization"


def find_best_threshold(y_val: np.ndarray, y_val_prob: np.ndarray) -> float:
    """Pick the decision threshold on validation data maximizing MCC (falls back to 0.5)."""
    if y_val is None or len(y_val) == 0 or len(np.unique(y_val)) < 2:
        return 0.5
    grid = np.unique(np.concatenate([np.linspace(0.05, 0.95, 37), np.quantile(y_val_prob, np.linspace(0.05, 0.95, 19))]))
    best_t, best_mcc = 0.5, -2.0
    for t in grid:
        score = float(matthews_corrcoef(y_val, (y_val_prob >= t).astype(int)))
        if score > best_mcc:
            best_mcc = score
            best_t = float(t)
    return best_t


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    y_val: Optional[np.ndarray] = None,
    y_val_prob: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    roc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    pr = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    out = {
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "pr_auc": pr,
        "roc_auc": roc,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_val is not None and y_val_prob is not None:
        t_opt = find_best_threshold(y_val, y_val_prob)
        y_pred_opt = (y_prob >= t_opt).astype(int)
        out["val_threshold"] = t_opt
        out["mcc_tuned"] = float(matthews_corrcoef(y_true, y_pred_opt))
        out["f1_tuned"] = float(f1_score(y_true, y_pred_opt, zero_division=0))
    return out
