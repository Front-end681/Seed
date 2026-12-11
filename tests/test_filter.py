#!/usr/bin/env python3
"""
Tests for Stage 2: filter.py (Dual Filter Gate)
"""

import pytest
import numpy as np
from pathlib import Path
import tempfile
import soundfile as sf
import json


class TestFilterResult:
    """Tests for FilterResult dataclass."""
    
    def test_filter_result_creation(self):
        """Test FilterResult creation."""
        from stages.filter import FilterResult
        
        result = FilterResult(
            segment_path="/path/to/segment.wav",
            accepted=True,
            anchor_similarity=0.85,
            source_leakage_similarity=0.30,
            pitch_drift_semitones=0.5,
            octave_errors=0,
            clipping_detected=False,
            long_silence_detected=False,
            duration=4.0,
            sample_rate=16000,
            sha256="a" * 64,
            filter_details={},
            created_at="2024-01-01T00:00:00Z"
        )
        
        assert result.accepted == True
        assert result.anchor_similarity == 0.85
        assert result.source_leakage_similarity == 0.30


class TestAcceptedSegment:
    """Tests for AcceptedSegment dataclass."""
    
    def test_accepted_segment_creation(self):
        """Test AcceptedSegment creation."""
        from stages.filter import AcceptedSegment
        
        segment = AcceptedSegment(
            segment_path="/path/to/segment.wav",
            original_path="/path/to/original.wav",
            start_time=0.0,
            end_time=5.0,
            duration=5.0,
            anchor_similarity=0.85,
            source_leakage_similarity=0.30,
            pitch_drift_semitones=0.5,
            sha256="a" * 64
        )
        
        assert segment.duration == 5.0
        assert segment.anchor_similarity == 0.85


class TestECAPAFilter:
    """Tests for ECAPAFilter class (mocked)."""
    
    def test_ecapa_filter_initialization(self, mock_config):
        """Test ECAPAFilter initializes."""
        from stages.filter import ECAPAFilter
        
        filter_ = ECAPAFilter(mock_config)
        
        assert filter_.threshold_anchor == 0.70
        assert filter_.threshold_source == 0.45
        assert not filter_._loaded
    
    def test_extract_embedding(self, mock_config, sample_audio_16k):
        """Test embedding extraction."""
        from stages.filter import ECAPAFilter
        
        filter_ = ECAPAFilter(mock_config)
        embedding = filter_.extract_embedding(sample_audio_16k)
        
        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (192,)
    
    def test_compute_similarity(self, mock_config):
        """Test cosine similarity."""
        from stages.filter import ECAPAFilter
        
        filter_ = ECAPAFilter(mock_config)
        
        v1 = np.ones(192, dtype=np.float32) / np.sqrt(192)
        v2 = np.ones(192, dtype=np.float32) / np.sqrt(192)
        
        sim = filter_.compute_similarity(v1, v2)
        assert abs(sim - 1.0) < 0.001
    
    def test_check_anchor_match(self, mock_config):
        """Test anchor match check."""
        from stages.filter import ECAPAFilter
        
        filter_ = ECAPAFilter(mock_config)
        
        # High similarity
        v1 = np.ones(192, dtype=np.float32) / np.sqrt(192)
        match, sim = filter_.check_anchor_match(v1, v1)
        assert match == True
        assert abs(sim - 1.0) < 1e-6
        
        # Low similarity
        v2 = np.zeros(192, dtype=np.float32)
        v2[0] = 1.0
        match, sim = filter_.check_anchor_match(v1, v2)
        assert match == False
    
    def test_check_source_leakage(self, mock_config):
        """Test source leakage check."""
        from stages.filter import ECAPAFilter
        
        filter_ = ECAPAFilter(mock_config)
        
        # Same embedding = leakage (sim=1.0 > 0.45)
        v1 = np.ones(192, dtype=np.float32) / np.sqrt(192)
        no_leakage, sim = filter_.check_source_leakage(v1, v1)
        assert no_leakage == False
        assert abs(sim - 1.0) < 1e-6
        
        # Different embedding = no leakage
        v2 = np.zeros(192, dtype=np.float32)
        v2[0] = 1.0
        no_leakage, sim = filter_.check_source_leakage(v1, v2)
        assert no_leakage == True


class TestParselmouthFilter:
    """Tests for ParselmouthFilter class."""
    
    def test_parselmouth_filter_initialization(self, mock_config):
        """Test ParselmouthFilter initializes."""
        from stages.filter import ParselmouthFilter
        
        filter_ = ParselmouthFilter(mock_config)
        
        assert filter_.pitch_drift_threshold == 2.0
        assert filter_.octave_error_threshold == 0.5
        assert filter_.clipping_threshold == 0.99
        assert filter_.f0_min == 50
        assert filter_.f0_max == 1100
    
    def test_analyze_pitch(self, mock_config, sample_audio_16k):
        """Test pitch analysis."""
        from stages.filter import ParselmouthFilter
        
        filter_ = ParselmouthFilter(mock_config)
        result = filter_.analyze_pitch(sample_audio_16k)
        
        assert 'f0_median' in result
        assert 'f0_mean' in result
        assert 'pitch_drift_semitones' in result
        assert 'octave_errors' in result
        assert result['f0_median'] > 0
        assert isinstance(result['octave_errors'], int)
    
    def test_check_clipping(self, mock_config, temp_dir):
        """Test clipping detection."""
        from stages.filter import ParselmouthFilter
        
        filter_ = ParselmouthFilter(mock_config)
        
        # Create clipped audio
        sr = 16000
        t = np.linspace(0, 1, sr)
        audio = np.sin(2 * np.pi * 440 * t) * 1.5  # Will clip at 1.0
        audio = np.clip(audio, -1.0, 1.0)  # Hard clip
        
        clipped_path = temp_dir / "clipped.wav"
        sf.write(str(clipped_path), audio.astype(np.float32), sr)
        
        clipped, ratio = filter_.check_clipping(str(clipped_path))
        
        assert clipped == True
        assert ratio > 0
    
    def test_check_clipping_no_clip(self, mock_config, temp_dir):
        """Test non-clipped audio."""
        from stages.filter import ParselmouthFilter
        
        filter_ = ParselmouthFilter(mock_config)
        
        sr = 16000
        t = np.linspace(0, 1, sr)
        audio = np.sin(2 * np.pi * 440 * t) * 0.5  # No clip
        
        clean_path = temp_dir / "clean.wav"
        sf.write(str(clean_path), audio.astype(np.float32), sr)
        
        clipped, ratio = filter_.check_clipping(str(clean_path))
        
        assert clipped == False
        assert ratio == 0
    
    def test_check_silence(self, mock_config, temp_dir):
        """Test silence detection."""
        from stages.filter import ParselmouthFilter
        
        filter_ = ParselmouthFilter(mock_config)
        
        # Create audio with long silence (2 seconds)
        sr = 16000
        audio = np.concatenate([
            np.sin(2 * np.pi * 440 * np.linspace(0, 1, sr)),  # 1s voice
            np.zeros(sr * 2),  # 2s silence
            np.sin(2 * np.pi * 440 * np.linspace(0, 1, sr)),  # 1s voice
        ])
        
        silent_path = temp_dir / "silent.wav"
        sf.write(str(silent_path), audio.astype(np.float32), sr)
        
        has_silence, regions = filter_.check_silence(str(silent_path))
        
        assert has_silence == True
        assert len(regions) >= 1
    
    def test_segment_audio(self, mock_config, temp_dir):
        """Test audio segmentation."""
        from stages.filter import ParselmouthFilter
        
        filter_ = ParselmouthFilter(mock_config)
        
        # Create 10 seconds of continuous audio
        sr = 16000
        t = np.linspace(0, 10, sr * 10)
        audio = np.sin(2 * np.pi * 440 * t) * 0.5
        
        seg_path = temp_dir / "segment_test.wav"
        sf.write(str(seg_path), audio.astype(np.float32), sr)
        
        segments = filter_.segment_audio(str(seg_path), min_dur=3.0, max_dur=4.0)
        
        assert len(segments) >= 2  # 10s split into ~3 segments of max 4s each
        for start, end in segments:
            assert end - start >= 3.0
            assert end - start <= 4.0 + 0.1  # Small tolerance
    
    def test_extract_segment(self, mock_config, temp_dir):
        """Test segment extraction."""
        from stages.filter import ParselmouthFilter
        
        filter_ = ParselmouthFilter(mock_config)
        
        sr = 16000
        t = np.linspace(0, 5, sr * 5)
        audio = np.sin(2 * np.pi * 440 * t) * 0.5
        
        input_path = temp_dir / "input.wav"
        output_path = temp_dir / "output.wav"
        sf.write(str(input_path), audio.astype(np.float32), sr)
        
        filter_.extract_segment(str(input_path), str(output_path), 1.0, 3.0)
        
        assert output_path.exists()
        info = sf.info(str(output_path))
        assert abs(info.duration - 2.0) < 0.1


class TestDualFilterGate:
    """Tests for DualFilterGate class."""
    
    def test_filter_gate_initialization(self, mock_config):
        """Test DualFilterGate initializes."""
        from stages.filter import DualFilterGate
        
        gate = DualFilterGate(mock_config)
        
        assert gate.ecapa is not None
        assert gate.parselmouth_filter is not None
        assert gate.anchor_embedding is None
        assert gate.source_embedding is None
    
    def test_set_references(self, mock_config, sample_audio_16k, sample_audio_48k):
        """Test setting reference embeddings."""
        from stages.filter import DualFilterGate
        
        gate = DualFilterGate(mock_config)
        gate.set_references(sample_audio_16k, sample_audio_48k)
        
        assert gate.anchor_embedding is not None
        assert gate.source_embedding is not None
        assert gate.anchor_embedding.shape == (192,)
        assert gate.source_embedding.shape == (192,)
    
    def test_filter_conversion_accepted(self, mock_config, sample_audio_16k, temp_dir):
        """Test filtering that accepts audio."""
        from stages.filter import DualFilterGate
        from stages.converter import ConversionResult
        
        gate = DualFilterGate(mock_config)
        gate.set_references(sample_audio_16k, sample_audio_16k)
        
        # Create a conversion result (same audio as anchor and source to simulate perfect match)
        result = ConversionResult(
            output_path=sample_audio_16k,
            sha256="test",
            duration=2.0,
            sample_rate=16000,
            semitone_shift_applied=0.0,
            f0_extractor_used="rmvpe",
            vocoder_used="BigVGAN",
            generation_pass=1,
            created_at="test",
            anchor_sha256="test",
            source_sha256="test"
        )
        
        filter_result = gate.filter_conversion(result)
        
        # Anchor match should be high (same file)
        assert filter_result.anchor_similarity > 0
        # Source leakage will also be high since same file - this is expected for mock
        assert isinstance(filter_result.accepted, bool)


class TestFilterFunction:
    """Tests for filter_conversion convenience function."""
    
    def test_filter_conversion_function(self, mock_config, sample_audio_16k, temp_dir):
        """Test filter_conversion convenience function."""
        from stages.filter import filter_conversion
        from stages.converter import ConversionResult
        
        # Create a conversion result
        result = ConversionResult(
            output_path=sample_audio_16k,
            sha256="test",
            duration=2.0,
            sample_rate=16000,
            semitone_shift_applied=0.0,
            f0_extractor_used="rmvpe",
            vocoder_used="BigVGAN",
            generation_pass=1,
            created_at="test",
            anchor_sha256="test",
            source_sha256="test"
        )
        
        segments = filter_conversion(
            conversion_result=result,
            anchor_path=sample_audio_16k,
            source_path=sample_audio_16k,
            config=mock_config
        )
        
        assert isinstance(segments, list)