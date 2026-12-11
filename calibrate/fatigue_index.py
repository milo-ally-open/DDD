import numpy as np

from .geometry import EPSILON, FEATURE_ORDER


def fit_nonnegative_linear(features, targets):
    """Least-squares fit with an intercept and non-negative feature weights.

    The three-dimensional constrained problem is solved by checking all active
    feature subsets, matching the construction used by the annotation pipeline.
    """
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64).reshape(-1)
    if x.ndim != 2 or x.shape[1] != len(FEATURE_ORDER) or len(x) != len(y):
        raise ValueError("Expected an [N, 3] feature matrix and N target values.")
    if len(y) == 0 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Calibration data must be non-empty and finite.")

    x_mean = x.mean(axis=0)
    y_mean = y.mean()
    centered_x = x - x_mean
    centered_y = y - y_mean
    best = None
    for mask in range(1 << len(FEATURE_ORDER)):
        active = [index for index in range(len(FEATURE_ORDER)) if mask & (1 << index)]
        weights = np.zeros(len(FEATURE_ORDER), dtype=np.float64)
        if active:
            solution = np.linalg.lstsq(centered_x[:, active], centered_y, rcond=None)[0]
            if (solution < 0).any():
                continue
            weights[active] = solution
        intercept = y_mean - x_mean @ weights
        residual = y - (intercept + x @ weights)
        squared_error = float(residual @ residual)
        if best is None or squared_error < best[0]:
            best = squared_error, intercept, weights
    return float(best[1]), best[2]


class FatigueIndexCalibrator:
    """Fit and apply the train-split-only continuous facial fatigue index."""

    def __init__(self, epsilon=EPSILON, emphasis=(1.0, 2.0, 0.5), delta_b=0.0):
        self.epsilon = float(epsilon)
        self.emphasis = np.asarray(emphasis, dtype=np.float64)
        self.delta_b = float(delta_b)
        self.fitted = False

    @staticmethod
    def _matrix(geometries):
        if len(geometries) and isinstance(geometries[0], dict):
            return np.asarray(
                [[item[name] for name in FEATURE_ORDER] for item in geometries],
                dtype=np.float64,
            )
        return np.asarray(geometries, dtype=np.float64)

    def _standardize(self, features):
        x = self._matrix(features)
        single = x.ndim == 1
        if single:
            x = x[None, :]
        if x.ndim != 2 or x.shape[1] != len(FEATURE_ORDER):
            raise ValueError("Expected geometry features in eye, mouth, asymmetry order.")
        directed = x.copy()
        directed[:, 0] *= -1.0
        center = self.train_median.copy()
        center[0] *= -1.0
        z = (directed - center) / (self.train_iqr + self.epsilon)
        return z[0] if single else z

    def fit(self, training_geometries, coarse_targets):
        """Estimate robust statistics, monotone fusion weights, and train quantiles.

        Pass only valid annotations from the training split. Validation and test
        samples must never be included in this fit operation.
        """
        x = self._matrix(training_geometries)
        y = np.asarray(coarse_targets, dtype=np.float64).reshape(-1)
        if x.ndim != 2 or x.shape[1] != len(FEATURE_ORDER) or len(x) != len(y):
            raise ValueError("Expected an [N, 3] training feature matrix and N targets.")
        if len(y) < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("At least two finite training annotations are required.")
        if self.emphasis.shape != (len(FEATURE_ORDER),):
            raise ValueError("Feature emphasis must contain eye, mouth, and asymmetry values.")

        self.train_median = np.median(x, axis=0)
        self.train_iqr = np.percentile(x, 75, axis=0) - np.percentile(x, 25, axis=0)
        z = self._standardize(x)
        self.intercept, self.weights = fit_nonnegative_linear(z, y)
        self.weighted_weights = self.weights * self.emphasis
        raw_train = self.intercept + self.delta_b + z @ self.weighted_weights
        clipped_train = np.clip(raw_train, 0.0, 1.0)
        self.fi_q01, self.fi_q99 = np.percentile(clipped_train, [1, 99]).tolist()
        self.fitted = True
        return self

    def transform_many(self, geometries):
        if not self.fitted:
            raise RuntimeError("Fit the calibrator on training data before transforming samples.")
        z = self._standardize(geometries)
        if z.ndim == 1:
            z = z[None, :]
        fi_raw = self.intercept + self.delta_b + z @ self.weighted_weights
        clipped = np.clip(fi_raw, 0.0, 1.0)
        fi = np.clip(
            (clipped - self.fi_q01) / (self.fi_q99 - self.fi_q01 + self.epsilon),
            0.0,
            1.0,
        )
        return {"standardized_geometry": z, "fi_raw": fi_raw, "fi_value": fi}

    def transform_one(self, geometry):
        result = self.transform_many([geometry])
        return {name: value[0] for name, value in result.items()}

    def to_dict(self):
        if not self.fitted:
            raise RuntimeError("The calibrator has not been fitted.")
        return {
            "feature_order": list(FEATURE_ORDER),
            "train_median": self.train_median.tolist(),
            "train_iqr": self.train_iqr.tolist(),
            "epsilon": self.epsilon,
            "intercept": self.intercept,
            "weights": self.weights.tolist(),
            "weighted_weights": self.weighted_weights.tolist(),
            "feature_emphasis": self.emphasis.tolist(),
            "delta_b": self.delta_b,
            "fi_q01": float(self.fi_q01),
            "fi_q99": float(self.fi_q99),
        }

    @classmethod
    def from_dict(cls, config):
        calibrator = cls(
            epsilon=config["epsilon"],
            emphasis=config["feature_emphasis"],
            delta_b=config["delta_b"],
        )
        calibrator.train_median = np.asarray(config["train_median"], dtype=np.float64)
        calibrator.train_iqr = np.asarray(config["train_iqr"], dtype=np.float64)
        calibrator.intercept = float(config["intercept"])
        calibrator.weights = np.asarray(config["weights"], dtype=np.float64)
        calibrator.weighted_weights = np.asarray(
            config.get("weighted_weights", calibrator.weights * calibrator.emphasis),
            dtype=np.float64,
        )
        calibrator.fi_q01 = float(config["fi_q01"])
        calibrator.fi_q99 = float(config["fi_q99"])
        calibrator.fitted = True
        return calibrator
