from pathlib import Path

from voice_dataset_factory.config import Config


def test_config_loads_and_validates() -> None:
    config = Config.load(Path(__file__).parents[1] / "config.yaml")
    assert config.seed == 20261210
    assert config.generation.semitone_shifts == (-4, 0, 4)
    assert config.export.sample_rate == 40000
    assert config.workflow.guide_source == "user_singing"
    assert config.workflow.target_anchor == "designed"
    assert config.workflow.reference_policy == "original_anchor_only"
    assert config.filter.quality_backend == "dnsmos"
    assert config.models.voxcpm_package_version == "2.0.3"

