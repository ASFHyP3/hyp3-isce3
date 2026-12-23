from typing import ClassVar

import numpy as np
import pytest


class QuadPolRaw:
    """Stand-in for an L0B reader with both transmit polarizations."""

    frequencies: ClassVar[list[str]] = ['A']
    polarizations: ClassVar[dict[str, list[str]]] = {'A': ['HH', 'HV', 'VH', 'VV']}

    def getRadarGrid(self, frequency, tx, epoch):
        return np.arange(5000) / 1000.0, None


@pytest.fixture
def quad_pol_raw():
    """The QuadPolRaw class, for tests to instantiate or subclass."""
    return QuadPolRaw
