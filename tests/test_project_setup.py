import sys

import dowhy
import econml
import numpy as np
import pandas as pd


def test_python_version():
    assert sys.version_info >= (3, 13)


def test_core_libraries_import():
    assert dowhy is not None
    assert econml is not None
    assert np is not None
    assert pd is not None


def test_synthetic_data_creation():
    data = pd.DataFrame(
        {
            "customer_id": [1, 2, 3],
            "treatment": [0, 1, 0],
            "outcome": [0, 1, 0],
        }
    )

    assert len(data) == 3
    assert "treatment" in data.columns
    assert "outcome" in data.columns


def test_numpy_calculation():
    values = np.array([10, 20, 30])

    assert np.mean(values) == 20
