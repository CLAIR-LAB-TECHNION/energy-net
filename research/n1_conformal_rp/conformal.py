"""
Conformal revealed-preference sets (THEORY.md, N1.1) and baselines.

The Afriat machinery (slack LP, identified set, interval ranges by SOCP) is reused
from ``e3_rp_certificate.identified_set``: an IdentifiedSet with uniform row slack r
is exactly {b : s(D1 + (b, pi'(b))) <= r}.
"""

from dataclasses import dataclass

import numpy as np

from ..e3_rp_certificate.identified_set import IdentifiedSet, afriat_slack

TOL = 1e-6


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    scores = np.sort(np.asarray(scores, float))
    k = int(np.ceil((1.0 - alpha) * (scores.size + 1)))
    return float("inf") if k > scores.size else float(scores[k - 1])


def calibration_scores(b1, pi1, b2, pi2) -> np.ndarray:
    """R_j = s(D1 + {j}) for each calibration day j."""
    return np.array([afriat_slack(np.vstack([b1, b2[j]]), np.vstack([pi1, pi2[j]]))
                     for j in range(b2.shape[0])])


def score_new(b1, pi1, b_new, a, c) -> float:
    """s(D1 + {(b_new, a + c b_new)})."""
    return afriat_slack(np.vstack([b1, b_new]), np.vstack([pi1, a + c * b_new]))


@dataclass
class RPSet:
    b1: np.ndarray
    pi1: np.ndarray
    threshold: float

    def contains(self, b_new, a, c) -> bool:
        if not np.isfinite(self.threshold):
            return True
        return score_new(self.b1, self.pi1, b_new, a, c) <= self.threshold + TOL

    def ranges(self, a, c, intervals):
        """(lo, hi) of b_t over the set on ``intervals`` (SOCPs); the ball box elsewhere."""
        s = IdentifiedSet(self.b1, self.pi1, slack=max(self.threshold, 1e-7))
        lo, hi = s.bounds(np.asarray(a, float), float(c), intervals=intervals)
        return lo, hi


class RidgeBox:
    """Black-box baseline: ridge regression of b on (lambda, c), split-conformal sup-norm box."""

    def __init__(self, ridge: float = 1e-2):
        self.ridge = ridge

    @staticmethod
    def _features(lam, c):
        lam = np.atleast_2d(lam)
        c = np.atleast_1d(c)
        return np.hstack([lam, c[:, None], np.ones((lam.shape[0], 1))])

    def fit(self, lam, c, b):
        x = self._features(lam, c)
        self.w = np.linalg.solve(x.T @ x + self.ridge * np.eye(x.shape[1]), x.T @ b)
        return self

    def predict(self, lam, c):
        return self._features(lam, c) @ self.w

    def calibrate(self, lam, c, b, alpha):
        res = np.abs(b - self.predict(lam, c)).max(axis=1)
        self.threshold = conformal_quantile(res, alpha)
        return self

    def contains(self, lam, c, b_new) -> bool:
        return float(np.abs(b_new - self.predict(lam, c)[0]).max()) <= self.threshold + TOL
