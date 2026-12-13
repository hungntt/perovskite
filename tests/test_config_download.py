import json

from perovx.config import data_config, features_config, models_config
from perovx.data.download import download, file_hashes, hashes_ok


def test_configs_load_and_validate():
    assert data_config().n_folds == 5
    assert models_config().xgboost["tree_method"] == "hist"  # CPU hist, never cuda (133 s per fit)
    assert "device" not in models_config().xgboost
    assert len(features_config().magpie_properties) == 22


def test_download_is_idempotent_and_verifies():
    raw = download(quiet=True)
    before = file_hashes(raw)
    source_md = data_config().path("source_md").read_text(encoding="utf-8")
    raw2 = download(quiet=True)
    assert raw2 == raw and file_hashes(raw2) == before
    assert hashes_ok(raw)
    assert data_config().path("source_md").read_text(encoding="utf-8") == source_md  # access date kept
    assert data_config().source.sha256 in source_md and data_config().source.md5 in source_md
    assert "CC BY 4.0" in source_md and "Emery" in source_md
