import pytest

from guardian_drive.config import Config


@pytest.fixture
def cfg(tmp_path):
    c = Config()
    c.system.hardware = "sim"
    c.system.data_dir = str(tmp_path / "data")
    c.camera.backend = "synthetic"
    c.detector.backend = "simulated"
    c.base_dir = tmp_path
    c.anomaly.min_training_samples = 20
    return c
