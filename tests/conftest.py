#!/usr/bin/env python3
"""
Pytest configuration and fixtures for Voice Studio Factory tests.
"""

import pytest
import numpy as np
import tempfile
import os
from pathlib import Path
import soundfile as sf
import yaml


@pytest.fixture
def config():
    """Load test configuration."""
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test outputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_audio_48k(temp_dir):
    """Generate a 48kHz test audio file (3 seconds)."""
    sr = 48000
    duration = 3.0
    t = np.linspace(0, duration, int(sr * duration))
    
    # Generate a voice-like signal with formants
    f0 = 200 + 30 * np.sin(2 * np.pi * 0.5 * t)  # Varying pitch around 200Hz
    audio = np.sin(2 * np.pi * np.cumsum(f0) / sr)
    
    # Add formants
    audio += 0.3 * np.sin(2 * np.pi * 800 * t)
    audio += 0.15 * np.sin(2 * np.pi * 1200 * t)
    audio += 0.08 * np.sin(2 * np.pi * 2500 * t)
    
    # Add some noise for realism
    audio += 0.02 * np.random.randn(len(t))
    
    # Normalize
    audio = audio / np.max(np.abs(audio)) * 0.8
    
    audio_path = temp_dir / "test_vocal_48k.wav"
    sf.write(str(audio_path), audio.astype(np.float32), sr)
    
    return str(audio_path)


@pytest.fixture
def sample_audio_44k(temp_dir):
    """Generate a 44.1kHz test audio file (5 seconds singing)."""
    sr = 44100
    duration = 5.0
    t = np.linspace(0, duration, int(sr * duration))
    
    # Singing-like signal with more pitch variation
    f0 = 220 + 50 * np.sin(2 * np.pi * 0.3 * t) + 20 * np.sin(2 * np.pi * 1.2 * t)
    audio = np.sin(2 * np.pi * np.cumsum(f0) / sr)
    
    # Formants
    audio += 0.25 * np.sin(2 * np.pi * 700 * t)
    audio += 0.12 * np.sin(2 * np.pi * 1100 * t)
    audio += 0.06 * np.sin(2 * np.pi * 2400 * t)
    
    # Breathiness
    audio += 0.03 * np.random.randn(len(t))
    
    # Normalize
    audio = audio / np.max(np.abs(audio)) * 0.85
    
    audio_path = temp_dir / "test_singing_44k.wav"
    sf.write(str(audio_path), audio.astype(np.float32), sr)
    
    return str(audio_path)


@pytest.fixture
def sample_audio_16k(temp_dir):
    """Generate a 16kHz test audio file for ECAPA testing."""
    sr = 16000
    duration = 2.0
    t = np.linspace(0, duration, int(sr * duration))
    
    f0 = 180 + 20 * np.sin(2 * np.pi * 0.4 * t)
    audio = np.sin(2 * np.pi * np.cumsum(f0) / sr)
    audio += 0.2 * np.sin(2 * np.pi * 750 * t)
    audio += 0.1 * np.sin(2 * np.pi * 1200 * t)
    audio += 0.01 * np.random.randn(len(t))
    
    audio = audio / np.max(np.abs(audio)) * 0.7
    
    audio_path = temp_dir / "test_16k.wav"
    sf.write(str(audio_path), audio.astype(np.float32), sr)
    
    return str(audio_path)


@pytest.fixture
def mock_config(temp_dir):
    """Create a mock config for testing with temp directories."""
    return {
        'project': {'name': 'Voice Studio Factory Test', 'version': '1.0.0'},
        'environment': {
            'python_version': '3.12',
            'venv_path': '/content/venv',
            'requirements': []
        },
        'cache': {
            'hf_home': str(temp_dir / 'models_cache' / 'hf'),
            'torch_home': str(temp_dir / 'models_cache' / 'torch'),
            'seed_vc_path': str(temp_dir / 'models_cache' / 'seed_vc'),
            'download_manifest': str(temp_dir / 'models_cache' / 'download_manifest.json')
        },
        'outputs': {
            'anchors_dir': str(temp_dir / 'outputs' / 'anchors'),
            'singing_dir': str(temp_dir / 'outputs' / 'singing'),
            'exports_dir': str(temp_dir / 'exports')
        },
        'models': {
            'vox_cpm2': {
                'repo_id': 'openbmb/VoxCPM2',
                'sample_rate': 48000,
                'num_candidates': 4
            },
            'seed_vc': {
                'repo_id': 'Plachta/Seed-VC',
                'model_name': 'seed-uvit-whisper-base',
                'sample_rate': 44100,
                'f0_extractor': 'rmvpe',
                'vocoder': 'BigVGAN'
            },
            'ecapa_tdnn': {
                'repo_id': 'speechbrain/spkrec-ecapa-voxceleb',
                'sample_rate': 16000,
                'similarity_threshold_anchor': 0.70,
                'similarity_threshold_source': 0.45
            }
        },
        'audio': {
            'target_sample_rate': 40000,
            'segment_min_duration': 3.0,
            'segment_max_duration': 10.0,
            'clipping_threshold': 0.99
        },
        'analysis': {
            'f0_min': 50,
            'f0_max': 1100,
            'hnr_threshold_breathy': 10.0,
            'jitter_threshold_rough': 0.02,
            'shimmer_threshold_rough': 0.05,
            'spectral_tilt_warm_threshold': -5.0
        },
        'filter': {
            'pitch_drift_threshold_semitones': 2.0,
            'octave_error_threshold': 0.5,
            'clipping_threshold': 0.99,
            'silence_threshold_db': -40,
            'max_silence_duration': 1.0
        },
        'conversion': {
            'max_formant_shift_ratio': 0.15
        },
        'ui': {
            'theme': 'dark',
            'share': True,
            'max_queue_size': 10,
            'allowed_paths': [str(temp_dir), '/content']
        }
    }


# Ensure test directories exist
@pytest.fixture(autouse=True)
def setup_test_dirs(mock_config):
    """Create all required directories from mock config."""
    for key in ['hf_home', 'torch_home', 'seed_vc_path']:
        Path(mock_config['cache'][key]).mkdir(parents=True, exist_ok=True)
    for key in ['anchors_dir', 'singing_dir', 'exports_dir']:
        Path(mock_config['outputs'][key]).mkdir(parents=True, exist_ok=True)
    Path(mock_config['cache']['download_manifest']).parent.mkdir(parents=True, exist_ok=True)