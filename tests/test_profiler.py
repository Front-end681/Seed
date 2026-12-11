#!/usr/bin/env python3
"""
Tests for Stage 1: profiler.py (Voice Analysis)
"""

import pytest
import numpy as np
from pathlib import Path
import tempfile
import soundfile as sf


class TestVoiceAnalyzer:
    """Tests for VoiceAnalyzer class."""
    
    def test_voice_analyzer_initialization(self, mock_config):
        """Test VoiceAnalyzer initializes with config."""
        from stages.profiler import VoiceAnalyzer
        
        analyzer = VoiceAnalyzer(mock_config)
        
        assert analyzer.f0_min == 50
        assert analyzer.f0_max == 1100
        assert analyzer.hnr_threshold_breathy == 10.0
    
    def test_hz_to_semitones(self, mock_config):
        """Test Hz to semitones conversion."""
        from stages.profiler import VoiceAnalyzer
        
        analyzer = VoiceAnalyzer(mock_config)
        
        # A4 = 440 Hz = 0 semitones
        assert analyzer._hz_to_semitones(440.0) == 0.0
        
        # A5 = 880 Hz = 12 semitones
        assert abs(analyzer._hz_to_semitones(880.0) - 12.0) < 0.01
        
        # A3 = 220 Hz = -12 semitones
        assert abs(analyzer._hz_to_semitones(220.0) - (-12.0)) < 0.01
        
        # Edge case: 0 Hz
        assert analyzer._hz_to_semitones(0) == 0.0
        assert analyzer._hz_to_semitones(-100) == 0.0
    
    def test_classify_voice_category(self, mock_config):
        """Test voice category classification."""
        from stages.profiler import VoiceAnalyzer
        
        analyzer = VoiceAnalyzer(mock_config)
        
        assert analyzer._classify_voice_category(80) == "Bass"
        assert analyzer._classify_voice_category(120) == "Baritone"
        assert analyzer._classify_voice_category(180) == "Tenor"
        assert analyzer._classify_voice_category(250) == "Alto"
        assert analyzer._classify_voice_category(400) == "Soprano"
    
    def test_compute_breathiness(self, mock_config):
        """Test breathiness score computation."""
        from stages.profiler import VoiceAnalyzer
        
        analyzer = VoiceAnalyzer(mock_config)
        
        # High HNR, low flatness = low breathiness
        score = analyzer._compute_breathiness(30.0, 0.01)
        assert score < 0.3
        
        # Low HNR, high flatness = high breathiness
        score = analyzer._compute_breathiness(5.0, 0.1)
        assert score > 0.5
    
    def test_compute_roughness(self, mock_config):
        """Test roughness score computation."""
        from stages.profiler import VoiceAnalyzer
        
        analyzer = VoiceAnalyzer(mock_config)
        
        # Low jitter/shimmer = smooth
        score = analyzer._compute_roughness(0.001, 0.001)
        assert score < 0.1
        
        # High jitter/shimmer = rough
        score = analyzer._compute_roughness(0.05, 0.1)
        assert score > 0.8
    
    def test_compute_warmth(self, mock_config):
        """Test warmth score computation."""
        from stages.profiler import VoiceAnalyzer
        
        analyzer = VoiceAnalyzer(mock_config)
        
        # Negative tilt, low centroid = warm
        score = analyzer._compute_warmth(-10.0, 1500)
        assert score > 0.7
        
        # Positive tilt, high centroid = bright
        score = analyzer._compute_warmth(5.0, 4000)
        assert score < 0.3
    
    def test_compute_airiness(self, mock_config):
        """Test airiness score computation."""
        from stages.profiler import VoiceAnalyzer
        
        analyzer = VoiceAnalyzer(mock_config)
        
        score = analyzer._compute_airiness(5.0, 0.1, 50.0)
        assert 0 <= score <= 1


class TestVoiceCharacteristics:
    """Tests for VoiceCharacteristics dataclass."""
    
    def test_to_dict(self, mock_config):
        """Test VoiceCharacteristics serialization."""
        from stages.profiler import VoiceCharacteristics
        
        chars = VoiceCharacteristics(
            f0_median=200.0,
            f0_mean=205.0,
            f0_std=15.0,
            f0_min=100.0,
            f0_max=350.0,
            f0_range_semitones=22.0,
            voice_category="Tenor",
            hnr_mean=20.0,
            hnr_median=21.0,
            jitter_local=0.01,
            jitter_rap=0.008,
            shimmer_local=0.02,
            shimmer_apq=0.015,
            spectral_centroid_mean=2500.0,
            spectral_centroid_std=300.0,
            spectral_rolloff_mean=5000.0,
            spectral_bandwidth_mean=1500.0,
            spectral_flatness_mean=0.05,
            spectral_tilt=-8.0,
            breathiness_score=0.2,
            roughness_score=0.1,
            warmth_score=0.7,
            airiness_score=0.15,
            duration=5.0,
            sample_rate=48000,
            rms_energy=0.1
        )
        
        d = chars.to_dict()
        
        assert d['f0_median'] == 200.0
        assert d['voice_category'] == "Tenor"
        assert d['sample_rate'] == 48000
        assert len(d) == 26  # All fields present


class TestVoicePrompt:
    """Tests for VoicePrompt dataclass."""
    
    def test_to_dict(self, mock_config):
        """Test VoicePrompt serialization."""
        from stages.profiler import VoicePrompt, VoiceCharacteristics
        
        chars = VoiceCharacteristics(
            f0_median=200.0, f0_mean=205.0, f0_std=15.0,
            f0_min=100.0, f0_max=350.0, f0_range_semitones=22.0,
            voice_category="Tenor", hnr_mean=20.0, hnr_median=21.0,
            jitter_local=0.01, jitter_rap=0.008, shimmer_local=0.02,
            shimmer_apq=0.015, spectral_centroid_mean=2500.0,
            spectral_centroid_std=300.0, spectral_rolloff_mean=5000.0,
            spectral_bandwidth_mean=1500.0, spectral_flatness_mean=0.05,
            spectral_tilt=-8.0, breathiness_score=0.2, roughness_score=0.1,
            warmth_score=0.7, airiness_score=0.15, duration=5.0,
            sample_rate=48000, rms_energy=0.1
        )
        
        prompt = VoicePrompt(
            prompt_text="A tenor voice with median pitch 200 Hz...",
            characteristics=chars,
            confidence=0.85
        )
        
        d = prompt.to_dict()
        
        assert d['prompt_text'] == "A tenor voice with median pitch 200 Hz..."
        assert d['confidence'] == 0.85
        assert 'characteristics' in d
        assert d['characteristics']['voice_category'] == "Tenor"


class TestAnalyzeVoiceIntegration:
    """Integration tests for analyze_voice function (mocked)."""
    
    def test_analyze_voice_returns_prompt(self, mock_config, sample_audio_48k):
        """Test analyze_voice returns a VoicePrompt."""
        from stages.profiler import analyze_voice
        
        # This will use mocked libraries
        prompt = analyze_voice(sample_audio_48k, mock_config)
        
        assert prompt is not None
        assert hasattr(prompt, 'prompt_text')
        assert hasattr(prompt, 'characteristics')
        assert hasattr(prompt, 'confidence')
        assert isinstance(prompt.prompt_text, str)
        assert len(prompt.prompt_text) > 0
        assert 0 <= prompt.confidence <= 1
    
    def test_analyze_voice_characteristics_populated(self, mock_config, sample_audio_48k):
        """Test that characteristics are properly populated."""
        from stages.profiler import analyze_voice
        
        prompt = analyze_voice(sample_audio_48k, mock_config)
        chars = prompt.characteristics
        
        assert chars.f0_median > 0
        assert chars.f0_range_semitones > 0
        assert chars.voice_category in ["Bass", "Baritone", "Tenor", "Alto", "Soprano"]
        assert chars.duration > 0
        assert chars.sample_rate == 48000
        assert 0 <= chars.breathiness_score <= 1
        assert 0 <= chars.roughness_score <= 1
        assert 0 <= chars.warmth_score <= 1
        assert 0 <= chars.airiness_score <= 1


def test_generate_prompt_contains_key_info(mock_config):
    """Test that generated prompt contains key voice information."""
    from stages.profiler import VoiceAnalyzer, VoiceCharacteristics
    
    analyzer = VoiceAnalyzer(mock_config)
    
    chars = VoiceCharacteristics(
        f0_median=220.0, f0_mean=225.0, f0_std=20.0,
        f0_min=120.0, f0_max=400.0, f0_range_semitones=24.0,
        voice_category="Tenor", hnr_mean=15.0, hnr_median=16.0,
        jitter_local=0.015, jitter_rap=0.012, shimmer_local=0.03,
        shimmer_apq=0.025, spectral_centroid_mean=2800.0,
        spectral_centroid_std=400.0, spectral_rolloff_mean=5500.0,
        spectral_bandwidth_mean=1800.0, spectral_flatness_mean=0.08,
        spectral_tilt=-6.0, breathiness_score=0.4, roughness_score=0.3,
        warmth_score=0.6, airiness_score=0.35, duration=5.0,
        sample_rate=48000, rms_energy=0.12
    )
    
    prompt = analyzer.generate_prompt(chars)
    
    assert "tenor" in prompt.prompt_text.lower()
    assert "220" in prompt.prompt_text or "median pitch" in prompt.prompt_text.lower()
    assert "24" in prompt.prompt_text or "semitone" in prompt.prompt_text.lower()
    assert prompt.confidence > 0