"""
Batteries that keep their energy from hour to hour, as rows of a QP.

Shared by the checks that follow a prosumer over many days (h1_sliding_window, h5_strategic).
"""

from dataclasses import dataclass

import numpy as np


def hourly(a):
    """Half-hour energies [..., 2H] -> hourly energies [..., H]."""
    return a.reshape(*a.shape[:-1], -1, 2).sum(-1)


@dataclass
class Batteries:
    cap: np.ndarray         # [N] kWh
    rate_c: np.ndarray      # [N] kWh per hour
    rate_d: np.ndarray
    eta_c: np.ndarray
    eta_d: np.ndarray
    wear: np.ndarray        # [N] cu per kWh charged or discharged

    def pooled(self):
        """One battery with the fleet's total size (the ISO's rough model)."""
        one = lambda v: np.array([v])
        return Batteries(one(self.cap.sum()), one(self.rate_c.sum()), one(self.rate_d.sum()),
                         one(self.eta_c.mean()), one(self.eta_d.mean()), one(self.wear.mean()))


def add_batteries(qp, bat, s0, steps, stored_value, keep_level=False):
    """Battery rows. Returns ([N, steps] x, charge, discharge, level). Stored energy left at
    the end earns ``stored_value`` (cu/kWh), or must equal the start level."""
    n = bat.cap.size
    per = lambda v: np.repeat(v, steps)
    ch, dis = qp.var(n * steps, 0, per(bat.rate_c)), qp.var(n * steps, 0, per(bat.rate_d))
    s, x = qp.var(n * steps, 0, per(bat.cap)), qp.var(n * steps)
    qp.eq([(x, 1.0), (ch, -1.0), (dis, 1.0)], 0.0)
    ch, dis, s, x = (v.reshape(n, steps) for v in (ch, dis, s, x))
    qp.eq([(s[:, 0], 1.0), (ch[:, 0], -bat.eta_c), (dis[:, 0], 1 / bat.eta_d)], s0)
    if steps > 1:
        k = steps - 1
        qp.eq([(s[:, 1:].ravel(), 1.0), (s[:, :-1].ravel(), -1.0),
               (ch[:, 1:].ravel(), -np.repeat(bat.eta_c, k)),
               (dis[:, 1:].ravel(), np.repeat(1 / bat.eta_d, k))], 0.0)
    qp.linear(np.concatenate([ch.ravel(), dis.ravel()]), np.tile(per(bat.wear), 2))
    if keep_level:
        qp.eq([(s[:, -1], 1.0)], s0)
    else:
        qp.linear(s[:, -1], -stored_value)
    return x, ch, dis, s
