#!/usr/bin/env python3
"""
Tests for Stage 2: converter.py (Singing Conversion)
"""

import pytest
import numpy as np
from pathlib import Path
import tempfile
import soundfile as sf
import json


class TestConversionConfig:
    """Tests for ConversionConfig dataclass."""
    
    def test_conversion_config_creation(self):
        """Test ConversionConfig creation."""
        from stages.converter import ConversionConfig
        
        config = ConversionConfig(
            source_path="/path/to/source.wav",
            anchor_path="/path/to/anchor.wav",
            output_path="/path/to/output.wav",
            semitone_shift=2.5,
            f0_extractor="rmvpe",
            vocoder="BigVGAN",
            generation_pass=1,
            max_passes=3
        )
        
        assert config.semitone_shift == 2.5
        assert config.f0_extractor == "rmvpe"
        assert config.generation_pass == 1


class TestConversionResult:
    """Tests for ConversionResult dataclass."""
    
    def test_conversion_result_creation(self):
        """Test ConversionResult creation."""
        from stages.converter import ConversionResult
        
        result = ConversionResult(
            output_path="/path/to/output.wav",
            sha256="a" * 64,
            duration=5.0,
            sample_rate=44100,
            semitone_shift_applied=2.0,
            f0_extractor_used="rmvpe",
            vocoder_used="BigVGAN",
            generation_pass=1,
            created_at="2024-01-01T00:00:00Z",
            anchor_sha256="b" * 64,
            source_sha256="c" * 64
        )
        
        assert result.duration == 5.0
        assert result.semitone_shift_applied == 2.0
        assert result.generation_pass == 1


class TestFormantShifter:
    """Tests for FormantShifter class."""
    
    def test_formant_shifter_initialization(self, mock_config):
        """Test FormantShifter initializes."""
        from stages.converter import FormantShifter
        
        shifter = FormantShifter(mock_config.get('conversion', {}))
        
        assert shifter.max_shift_ratio == 0.15
    
    def test_shift_formants(self, mock_config, sample_audio_44k, temp_dir):
        """Test formant shifting."""
        from stages.converter import FormantShifter
        
        shifter = FormantShifter(mock_config.get('conversion', {}))
        output_path = temp_dir / "shifted.wav"
        
        # This uses mocked parselmouth
        result_path = shifter.shift_formants(sample_audio_44k, str(output_path), shift_ratio=0.05)
        
        assert result_path == str(output_path)
        assert output_path.exists()
        
        # Verify output is valid audio
        import soundfile as sf
        info = sf.info(str(output_path))
        assert info.samplerate == 44100
        assert info.duration > 0
    
    def test_compute_optimal_shift(self, mock_config, sample_audio_44k):
        """Test optimal shift computation."""
        from stages.converter import FormantShifter
        
        shifter = FormantShifter(mock_config.get('conversion', {}))
        shift = shifter._compute_optimal_shift(sample_audio_44k)
        
        assert isinstance(shift, float)
        assert -0.1 <= shift <= 0.1


class TestSemitoneCalculator:
    """Tests for SemitoneCalculator class."""
    
    def test_semitone_calculator_initialization(self, mock_config):
        """Test SemitoneCalculator initializes."""
        from stages.converter import SemitoneCalculator
        
        calc = SemitoneCalculator(mock_config)
        assert calc.config == mock_config
    
    def test_calculate_shift(self, mock_config, sample_audio_44k, sample_audio_48k):
        """Test semitone shift calculation."""
        from stages.converter import SemitoneCalculator
        
        calc = SemitoneCalculator(mock_config)
        shift = calc.calculate_shift(sample_audio_44k, sample_audio_48k)
        
        assert isinstance(shift, float)
        # Shift can be any reasonable value depending on pitch difference
        assert -24 <= shift <= 24


class TestSeedVCWrapper:
    """Tests for SeedVCWrapper class (mocked)."""
    
    def test_seed_vc_initialization(self, mock_config):
        """Test SeedVCWrapper initializes."""
        from stages.converter import SeedVCWrapper
        
        wrapper = SeedVCWrapper(mock_config)
        
        assert wrapper.repo_id == "Plachta/Seed-VC"
        assert wrapper.model_name == "seed-uvit-whisper-base"
        assert wrapper.sample_rate == 44100
        assert wrapper.f0_extractor == "rmvpe"
        assert wrapper.vocoder == "BigVGAN"
        assert not wrapper._loaded
    
    def test_convert(self, mock_config, sample_audio_44k, sample_audio_48k, temp_dir):
        """Test singing conversion."""
        from stages.converter import SeedVCWrapper
        
        wrapper = SeedVCWrapper(mock_config)
        output_path = temp_dir / "converted.wav"
        
        result = wrapper.convert(
            source_path=sample_audio_44k,
            anchor_path=sample_audio_48k,
            output_path=str(output_path),
            semitone_shift=1.5
        )
        
        assert result.output_path == str(output_path)
        assert len(result.sha256) == 64
        assert result.duration > 0
        assert result.sample_rate == 44100
        assert result.semitone_shift_applied == 1.5
        assert result.f0_extractor_used == "rmvpe"
        assert result.vocoder_used == "BigVGAN"
        assert result.generation_pass == 1
        assert len(result.anchor_sha256) == 64
        assert len(result.source_sha256) == 64
        
        # Verify output file exists and is valid
        assert output_path.exists()
        import soundfile as sf
        info = sf.info(str(output_path))
        assert info.samplerate == 44100
    
    def test_unload(self, mock_config):
        """Test model unloading."""
        from stages.converter import SeedVCWrapper
        
        wrapper = SeedVCWrapper(mock_config)
        wrapper._loaded = True
        wrapper.model = "dummy"
        
        wrapper.unload()
        
        assert not wrapper._loaded
        assert wrapper.model is None


class TestConversionPipeline:
    """Tests for ConversionPipeline class."""
    
    def test_pipeline_initialization(self, mock_config):
        """Test ConversionPipeline initializes."""
        from stages.converter import ConversionPipeline
        
        pipeline = ConversionPipeline(mock_config)
        
        assert pipeline.singing_dir.exists()
        assert pipeline.formant_shifter is not None
        assert pipeline.semitone_calc is not None
        assert pipeline.seed_vc is not None
    
    def test_convert_singing(self, mock_config, sample_audio_44k, temp_dir):
        """Test complete conversion pipeline."""
        from stages.converter import ConversionPipeline
        from stages.designer import AnchorManager, VoxCPM2Wrapper
        
        # Create anchor first
        anchor_manager = AnchorManager(mock_config)
        vox = VoxCPM2Wrapper(mock_config)
        candidates = vox.generate_candidates("Anchor prompt", 1, temp_dir / "cands")
        anchor_data = anchor_manager.lock_anchor(candidates[0], "Anchor prompt", {})
        
        pipeline = ConversionPipeline(mock_config)
        
        results = pipeline.convert_singing(
            source_path=sample_audio_44k,
            anchor_data=anchor_data,
            semitone_shift=0.0,
            auto_semitone=False,
            max_passes=2,
            output_name="test_conversion"
        )
        
        assert len(results) == 2
        for i, r in enumerate(results):
            assert r.generation_pass == i + 1
            assert Path(r.output_path).exists()
    
    def test_checkpoint_save_load(self, mock_config, sample_audio_44k, temp_dir):
        """Test checkpoint saving and loading."""
        from stages.converter import ConversionPipeline
        from stages.designer import AnchorManager, VoxCPM2Wrapper
        
        anchor_manager = AnchorManager(mock_config)
        vox = VoxCPM2Wrapper(mock_config)
        candidates = vox.generate_candidates("Anchor", 1, temp_dir / "cands")
        anchor_data = anchor_manager.lock_anchor(candidates[0], "Anchor", {})
        
        pipeline = ConversionPipeline(mock_config)
        
        # Run one pass
        results = pipeline.convert_singing(
            source_path=sample_audio_44k,
            anchor_data=anchor_data,
            max_passes=1,
            output_name="checkpoint_test"
        )
        
        # Check checkpoint file exists during run (would be cleaned up on success)
        # Since it completes, checkpoint should be cleared
        # But we can test the save/load methods directly
        
        # Manually test checkpoint
        source_sha = pipeline._compute_file_sha256(Path(sample_audio_44k))
        anchor_sha = anchor_data.sha256
        
        pipeline._save_checkpoint(source_sha, anchor_sha, 1, results)
        
        # Should be able to load
        loaded = pipeline._load_checkpoint(source_sha, anchor_sha)
        assert loaded == 1
        
        # Clear and verify
        pipeline._clear_checkpoint()
        loaded = pipeline._load_checkpoint(source_sha, anchor_sha)
        assert loaded == 0


def test_convert_singing_function(mock_config, sample_audio_44k, temp_dir):
    """Test convert_singing convenience function."""
    from stages.converter import convert_singing
    from stages.designer import AnchorManager, VoxCPM2Wrapper
    
    anchor_manager = AnchorManager(mock_config)
    vox = VoxCPM2Wrapper(mock_config)
    candidates = vox.generate_candidates("Anchor", 1, temp_dir / "cands")
    anchor_data = anchor_manager.lock_anchor(candidates[0], "Anchor", {})
    
    results = convert_singing(
        source_path=sample_audio_44k,
        anchor_data=anchor_data,
        config=mock_config,
        max_passes=1,
        output_name="func_test"
    )
    
    assert len(results) == 1
    assert results[0].generation_pass == 1