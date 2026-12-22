"""Load the recorded legacy trajectories (see record_legacy_pcs.py)."""

import gzip
import json
from functools import lru_cache

import numpy as np

from energy_net.simulation.calendar import SLOTS_PER_DAY
from tests.golden.scenarios import FIXTURE_JSON, FIXTURE_NPZ

# Allowed error in the calendar features: 4 machine epsilons (about 8.9e-16),
# i.e. a few ulp for these values in [-1, 1].
CALENDAR_ATOL = 4 * np.finfo(np.float64).eps


@lru_cache(maxsize=1)
def load_fixture():
    with gzip.open(FIXTURE_JSON, "rb") as handle:
        metadata = json.loads(handle.read().decode("utf-8"))
    with np.load(FIXTURE_NPZ) as data:
        arrays = {key: data[key] for key in data.files}
    return metadata, arrays


def assert_strategy_inputs_match(received, recorded):
    """
    Compare the daily observations a data-driven strategy received with the
    recorded ones. Each row is the day's ``SLOTS_PER_DAY`` scaled demand
    forecasts followed by the flattened calendar features.

    The demand block is CSV values divided by a constant, which IEEE 754
    makes identical on every platform, so it must match bit for bit. The
    calendar block is float64 sin/cos, which numpy does not round correctly:
    the last bit depends on the CPU and OS (Linux wheels use AVX-512 SVML
    kernels, Windows uses the C library). Values recorded on one machine
    reproduce elsewhere only to within ``CALENDAR_ATOL``.
    """
    received = np.stack(received)
    assert received.shape == recorded.shape
    np.testing.assert_array_equal(
        received[:, :SLOTS_PER_DAY], recorded[:, :SLOTS_PER_DAY],
        err_msg="scaled demand forecasts",
    )
    np.testing.assert_allclose(
        received[:, SLOTS_PER_DAY:], recorded[:, SLOTS_PER_DAY:],
        rtol=0, atol=CALENDAR_ATOL, err_msg="calendar features",
    )
