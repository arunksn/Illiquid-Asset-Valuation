"""Asymmetric quantile residual models and conformalized intervals."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from src.features.build import build_features
from src.models.hybrid import HybridValuationModel

class QuantileResidualModel:
    """Fit lower/upper conditional residual quantiles on training data only."""
    def __init__(self, random_state=42, lower_quantile=.05, upper_quantile=.95):
        if not 0 < lower_quantile < upper_quantile < 1:
            raise ValueError("Require 0 < lower_quantile < upper_quantile < 1")
        self.random_state = random_state
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.lower_model = HistGradientBoostingRegressor(
            loss="quantile", quantile=lower_quantile, max_iter=120,
            learning_rate=.06, max_leaf_nodes=12, l2_regularization=2.0,
            random_state=random_state
        )
        self.upper_model = HistGradientBoostingRegressor(
            loss="quantile", quantile=upper_quantile, max_iter=120,
            learning_rate=.06, max_leaf_nodes=12, l2_regularization=2.0,
            random_state=random_state+1
        )
        self.is_fitted = False

    def fit(self, frame, y_true, baseline):
        x = build_features(frame, include_risk=True)
        residual = np.asarray(y_true, dtype=float) - np.asarray(baseline, dtype=float)
        if len(x) != len(residual) or len(residual) < 20:
            raise ValueError("Quantile training requires at least 20 aligned observations")
        if not np.isfinite(residual).all():
            raise ValueError("Quantile residual targets must be finite")
        self.lower_model.fit(x, residual)
        self.upper_model.fit(x, residual)
        self.is_fitted = True
        return self

    def predict(self, frame, baseline):
        if not self.is_fitted:
            raise RuntimeError("Quantile model must be fitted first")
        x = build_features(frame, include_risk=True)
        base = np.asarray(baseline, dtype=float)
        lo = base + self.lower_model.predict(x)
        hi = base + self.upper_model.predict(x)
        # Quantile crossing can occur in finite samples; order the endpoints.
        return np.minimum(lo, hi), np.maximum(lo, hi)

class AsymmetricSplitConformal:
    """Finite-sample conformal correction for potentially asymmetric intervals."""
    def __init__(self, alpha=.10):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        self.alpha = alpha
        self.correction_ = None
        self.n_calibration_ = 0

    def fit(self, y_true, lower, upper):
        y = np.asarray(y_true, dtype=float)
        lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        if not (len(y) == len(lo) == len(hi)) or len(y) == 0:
            raise ValueError("Calibration arrays must have equal non-zero length")
        if not (np.isfinite(y).all() and np.isfinite(lo).all() and np.isfinite(hi).all()):
            raise ValueError("Calibration values must be finite")
        if np.any(lo > hi):
            raise ValueError("Lower quantile must not exceed upper quantile")
        scores = np.maximum.reduce([lo-y, y-hi, np.zeros_like(y)])
        n = len(scores)
        rank = min(n, int(np.ceil((n+1)*(1-self.alpha))))
        self.correction_ = float(np.partition(scores, rank-1)[rank-1])
        self.n_calibration_ = n
        return self

    def predict_interval(self, lower, upper):
        if self.correction_ is None:
            raise RuntimeError("Calibrator must be fitted first")
        lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        return np.maximum(.01, lo-self.correction_), hi+self.correction_
