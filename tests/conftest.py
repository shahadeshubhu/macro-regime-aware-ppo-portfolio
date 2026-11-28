import pytest

from regime_ppo.config import load_config
from regime_ppo.data import build_dataset


@pytest.fixture(scope="session")
def cfg():
    """Small synthetic configuration: 4 assets, offline data."""
    return load_config(
        data={
            "tickers": ["AAA", "BBB", "CCC", "DDD"],
            "benchmark": "MKT",
            "source": "synthetic",
            "start": "2015-04-01",
            "end": "2025-04-01",
        },
        training={"total_timesteps": 256, "seeds": [0]},
        output_dir="unused",
    )


@pytest.fixture(scope="session")
def dataset(cfg):
    return build_dataset(cfg)
