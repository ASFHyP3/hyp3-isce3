"""Tests that the installed packages still fit together."""

import numpy as np


def test_numpy_has_trapz():
    # RAiDER 0.5.3, which isce3's troposphere step runs, calls np.trapz. numpy 2.4 removed it, so a newer
    # numpy only fails at the end of a GUNW run. pyproject.toml pins numpy below 2.4, but a pip install
    # inside the environment has replaced it before; `pixi reinstall numpy` restores the pinned version.
    assert hasattr(np, 'trapz'), f'numpy {np.__version__} has no trapz; RAiDER needs numpy < 2.4'
