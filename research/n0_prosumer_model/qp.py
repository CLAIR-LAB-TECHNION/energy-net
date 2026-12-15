"""
A small sparse QP builder on top of Clarabel (no cvxpy in this environment).

    min  1/2 x' P x + q' x     s.t.  equality rows,  <= rows,  lb <= x <= ub,

with P diagonal (every quadratic in the research models is a square of one
variable: proximal terms, discomfort, generator fuel). Rows are added in
vectorized blocks: ``terms`` is a list of (index array, coefficient array or
scalar), all index arrays of the same length m, giving m rows
sum_j coef_j * x[idx_j] (= or <=) rhs.

Duals. Clarabel's KKT reads P x + q + A' z = 0 for rows A x + s = b. For an
equality row a'x = b the derivative of the optimal value with respect to b is
-z; ``solve`` returns it as ``Solution.sensitivity`` for every equality block.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse


@dataclass
class Solution:
    x: np.ndarray
    objective: float
    sensitivity: dict = field(default_factory=dict)   # block name -> d(opt)/d(rhs)

    def __getitem__(self, idx):
        return self.x[idx]


class QP:
    def __init__(self):
        self.n = 0
        self._lb, self._ub, self._q, self._p = [], [], [], []
        self._eq, self._le = [], []           # (rows, cols, vals, rhs, name)
        self.constant = 0.0

    # ----------------------------------------------------------------- variables
    def var(self, size: int, lb=-np.inf, ub=np.inf) -> np.ndarray:
        idx = np.arange(self.n, self.n + size)
        self._lb.append(np.broadcast_to(np.asarray(lb, float), (size,)).copy())
        self._ub.append(np.broadcast_to(np.asarray(ub, float), (size,)).copy())
        self._q.append(np.zeros(size))
        self._p.append(np.zeros(size))
        self.n += size
        return idx

    def _vec(self, attr: str) -> np.ndarray:
        return np.concatenate(getattr(self, attr)) if getattr(self, attr) else np.zeros(0)

    # ----------------------------------------------------------------- objective
    def linear(self, idx, coef) -> None:
        idx = np.asarray(idx)
        q = self._vec("_q")
        np.add.at(q, idx, np.broadcast_to(np.asarray(coef, float), idx.shape))
        self._q = [q]

    def square(self, idx, coef, center=0.0) -> None:
        """Add coef/2 * (x[idx] - center)^2 (coef >= 0), elementwise."""
        idx = np.asarray(idx)
        coef = np.broadcast_to(np.asarray(coef, float), idx.shape)
        center = np.broadcast_to(np.asarray(center, float), idx.shape)
        if np.any(coef < 0):
            raise ValueError("square terms need a nonnegative coefficient")
        p = self._vec("_p")
        np.add.at(p, idx, coef)
        self._p = [p]
        self.linear(idx, -coef * center)
        self.constant += float(0.5 * (coef * center ** 2).sum())

    # ----------------------------------------------------------------- rows
    def _rows(self, terms, rhs):
        terms = [(np.asarray(i), c) for i, c in terms]
        m = terms[0][0].size
        rows, cols, vals = [], [], []
        for idx, coef in terms:
            if idx.size != m:
                raise ValueError("all terms of a row block need the same length")
            rows.append(np.arange(m))
            cols.append(idx.ravel())
            vals.append(np.broadcast_to(np.asarray(coef, float), (m,)).ravel())
        return (np.concatenate(rows), np.concatenate(cols), np.concatenate(vals),
                np.broadcast_to(np.asarray(rhs, float), (m,)).copy())

    def eq(self, terms, rhs, name=None) -> None:
        self._eq.append((*self._rows(terms, rhs), name))

    def le(self, terms, rhs) -> None:
        self._le.append((*self._rows(terms, rhs), None))

    # ----------------------------------------------------------------- solve
    @staticmethod
    def _stack(blocks, n):
        rows, cols, vals, rhs, offsets = [], [], [], [], []
        r0 = 0
        for r, c, v, b, name in blocks:
            rows.append(r + r0); cols.append(c); vals.append(v); rhs.append(b)
            offsets.append((name, r0, b.size))
            r0 += b.size
        if not blocks:
            return sparse.csc_matrix((0, n)), np.zeros(0), offsets
        mat = sparse.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                shape=(r0, n))
        return mat, np.concatenate(rhs), offsets

    def solve(self, tol: float = 1e-9) -> Solution:
        import clarabel

        n = self.n
        lb, ub, q, p = (self._vec(a) for a in ("_lb", "_ub", "_q", "_p"))
        a_eq, b_eq, eq_offsets = self._stack(self._eq, n)
        a_le, b_le, _ = self._stack(self._le, n)
        eye = sparse.identity(n, format="csc")
        hi = np.flatnonzero(np.isfinite(ub))
        lo = np.flatnonzero(np.isfinite(lb))
        a_mat = sparse.vstack([a_eq, a_le, eye[hi], -eye[lo]], format="csc")
        b_vec = np.concatenate([b_eq, b_le, ub[hi], -lb[lo]])
        p_mat = sparse.diags(p, format="csc")
        cones = [clarabel.ZeroConeT(b_eq.size), clarabel.NonnegativeConeT(b_vec.size - b_eq.size)]
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = tol
        sol = clarabel.DefaultSolver(p_mat, q, a_mat, b_vec, cones, settings).solve()
        if str(sol.status) not in ("Solved", "AlmostSolved"):
            raise RuntimeError(f"QP failed: {sol.status}")
        x = np.asarray(sol.x)
        z = np.asarray(sol.z)
        sens = {}
        for name, r0, m in eq_offsets:
            if name is not None:
                sens.setdefault(name, []).append(-z[r0:r0 + m])
        sens = {k: (v[0] if len(v) == 1 else np.stack(v)) for k, v in sens.items()}
        objective = float(0.5 * x @ (p * x) + q @ x + self.constant)
        return Solution(x=x, objective=objective, sensitivity=sens)
