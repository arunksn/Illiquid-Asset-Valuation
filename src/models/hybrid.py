import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
from src.features.build import build_features
from src.pricing.dcf import dcf_price
from src.pricing.bond import BondTerms, price_bond

class HybridValuationModel:
    def __init__(self, random_state: int = 42, include_risk_features: bool = True):
        self.random_state = random_state
        self.include_risk_features = include_risk_features
        self.point_model = self._new_point_model()
        self.scale_model = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=110, learning_rate=0.06,
            max_leaf_nodes=12, l2_regularization=2.0, random_state=random_state+1
        )
        self.is_fitted = False

    def _new_point_model(self):
        return HistGradientBoostingRegressor(
            max_iter=140, learning_rate=0.07, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=self.random_state
        )

    @staticmethod
    def baseline(frame: pd.DataFrame) -> np.ndarray:
        """Use convention-aware bond pricing when complete dated terms are supplied.

        Legacy/demo rows without dated terms retain the explicitly simplified DCF
        baseline. Partial dated-term records fail closed rather than silently guessing.
        """
        dated_fields = {"issue_date", "maturity_date", "settlement_date"}
        present = dated_fields.intersection(frame.columns)
        if present and present != dated_fields:
            raise ValueError(f"Bond pricing requires all dated fields: {sorted(dated_fields)}")
        if present == dated_fields:
            optional_defaults = {
                "coupon_frequency": 2,
                "day_count": "ACT/365F",
                "business_day_convention": "UNADJUSTED"
            }
            missing_optional = set(optional_defaults) - set(frame.columns)
            vals = []
            for row in frame.to_dict(orient="records"):
                for key in missing_optional:
                    row[key] = optional_defaults[key]
                terms = BondTerms.from_values(
                    row["issue_date"], row["maturity_date"], row["settlement_date"],
                    row["coupon_rate"], row["face_value"], row["coupon_frequency"],
                    row["day_count"], row["business_day_convention"]
                )
                y = float(row["benchmark_yield"]) + float(row["credit_spread"])
                vals.append(price_bond(terms, y)["clean_price_per_100"])
            return np.asarray(vals, dtype=float)

        vals = []
        for r in frame.itertuples(index=False):
            vals.append(dcf_price(r.coupon_rate, r.years_to_maturity, r.face_value,
                                  r.benchmark_yield, r.credit_spread, 0.0))
        return np.asarray(vals, dtype=float)

    def fit(self, frame: pd.DataFrame, y: np.ndarray):
        """
        Fit point model on all training rows.
        Fit conditional error scale on chronological out-of-fold residuals,
        avoiding the optimistic in-sample residuals that understate uncertainty.
        """
        y = np.asarray(y, dtype=float)
        x = build_features(frame, include_risk=self.include_risk_features).reset_index(drop=True)
        base = self.baseline(frame)
        residual = y - base

        splitter = TimeSeriesSplit(n_splits=4)
        oof_x, oof_abs_error = [], []
        for train_idx, valid_idx in splitter.split(x):
            fold_model = self._new_point_model()
            fold_model.fit(x.iloc[train_idx], residual[train_idx])
            fold_prediction = fold_model.predict(x.iloc[valid_idx])
            oof_x.append(x.iloc[valid_idx])
            oof_abs_error.append(np.abs(residual[valid_idx] - fold_prediction))

        scale_x = pd.concat(oof_x, axis=0)
        scale_y = np.maximum(np.concatenate(oof_abs_error), 0.05)
        self.scale_model.fit(scale_x, scale_y)

        self.point_model.fit(x, residual)
        self.is_fitted = True
        return self

    def predict(self, frame: pd.DataFrame):
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction")
        x = build_features(frame, include_risk=self.include_risk_features)
        point = self.baseline(frame) + self.point_model.predict(x)
        scale = np.maximum(self.scale_model.predict(x), 0.05)
        return point.astype(float), scale.astype(float)
