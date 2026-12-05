import math
import numpy as np

class NormalizedSplitConformal:
    """Split conformal intervals using a learned positive local error scale."""
    def __init__(self, alpha: float = 0.10):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        self.alpha = alpha
        self.quantile_ = None
        self.n_calibration_ = 0

    def fit(self, y_true, y_pred, scale):
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        scale = np.maximum(np.asarray(scale, dtype=float), 1e-8)
        if not (len(y_true) == len(y_pred) == len(scale)) or len(y_true) == 0:
            raise ValueError("Calibration arrays must have equal non-zero length")
        scores = np.abs(y_true - y_pred) / scale
        n = len(scores)
        rank = min(n, math.ceil((n + 1) * (1 - self.alpha)))
        self.quantile_ = float(np.partition(scores, rank - 1)[rank - 1])
        self.n_calibration_ = n
        return self

    def predict_interval(self, y_pred, scale):
        if self.quantile_ is None:
            raise RuntimeError("Calibrator must be fitted first")
        pred = np.asarray(y_pred, dtype=float)
        width = self.quantile_ * np.maximum(np.asarray(scale, dtype=float), 1e-8)
        return np.maximum(0.01, pred - width), pred + width
