"""T-Learner implementation for uplift modeling."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier


class TLearner:
    """Estimate individual treatment effects using two outcome models."""

    def __init__(self, base_model=None):
        if base_model is None:
            base_model = RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=20,
                random_state=42,
                n_jobs=-1,
            )

        self.base_model = base_model
        self.control_model = None
        self.treated_model = None
        self.feature_names = None

    def fit(self, X, treatment, y):
        """Train separate models for control and treatment groups."""

        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")

        if X.empty:
            raise ValueError("X cannot be empty.")

        if X.isnull().any().any():
            raise ValueError("X cannot contain missing values.")

        treatment = np.asarray(treatment)
        y = np.asarray(y)

        if len(X) != len(treatment) or len(X) != len(y):
            raise ValueError("X, treatment, and y must have equal lengths.")

        if not np.isin(treatment, [0, 1]).all():
            raise ValueError("Treatment must contain only 0 and 1.")

        if not np.isin(y, [0, 1]).all():
            raise ValueError("Outcome must contain only 0 and 1.")

        control_mask = treatment == 0
        treated_mask = treatment == 1

        if not control_mask.any() or not treated_mask.any():
            raise ValueError(
                "Both treatment and control groups must contain observations."
            )

        if len(np.unique(y[control_mask])) < 2:
            raise ValueError("Control group must contain both outcome classes.")

        if len(np.unique(y[treated_mask])) < 2:
            raise ValueError("Treatment group must contain both outcome classes.")

        self.control_model = clone(self.base_model)
        self.treated_model = clone(self.base_model)

        self.control_model.fit(X.loc[control_mask], y[control_mask])
        self.treated_model.fit(X.loc[treated_mask], y[treated_mask])

        self.feature_names = list(X.columns)

        return self

    def predict_potential_outcomes(self, X):
        """Predict outcomes under control and treatment."""

        if self.control_model is None or self.treated_model is None:
            raise RuntimeError("The model must be fitted before prediction.")

        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")

        if list(X.columns) != self.feature_names:
            raise ValueError("Prediction features must match training features.")

        if X.isnull().any().any():
            raise ValueError("X cannot contain missing values.")

        mu_0 = self.control_model.predict_proba(X)[:, 1]
        mu_1 = self.treated_model.predict_proba(X)[:, 1]

        return pd.DataFrame(
            {
                "mu_0": mu_0,
                "mu_1": mu_1,
            },
            index=X.index,
        )

    def predict_uplift(self, X):
        """Estimate individual treatment effects."""

        predictions = self.predict_potential_outcomes(X)

        return predictions["mu_1"] - predictions["mu_0"]
