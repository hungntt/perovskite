import warnings

import pytest

warnings.filterwarnings("ignore")


@pytest.fixture(scope="session")
def dataset():
    """The frozen dataset, verified against MANIFEST.json; built on first use if absent."""
    from perovx.config import data_config
    from perovx.data.build import build, load_dataset

    cfg = data_config()
    if not (cfg.path("parquet").exists() and cfg.path("manifest").exists()):
        build(quiet=True)
    return load_dataset()


@pytest.fixture(scope="session")
def feature_sets(dataset):
    from perovx.data.features import load_feature_sets

    return load_feature_sets()
