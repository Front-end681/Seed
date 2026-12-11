#!/usr/bin/env python3
"""
Tests for core modules: cache.py and env_setup.py
"""

import pytest
import hashlib
import json
from pathlib import Path
import tempfile
import os


class TestCacheManager:
    """Tests for CacheManager class."""
    
    def test_cache_manager_initialization(self, mock_config):
        """Test CacheManager initializes correctly."""
        from core.cache import CacheManager
        
        manager = CacheManager(mock_config)
        
        assert manager.hf_home.exists()
        assert manager.torch_home.exists()
        assert manager.seed_vc_path.exists()
        assert manager.manifest_path.parent.exists()
        assert os.environ['HF_HOME'] == str(manager.hf_home)
        assert os.environ['TORCH_HOME'] == str(manager.torch_home)
    
    def test_compute_file_sha256(self, mock_config, sample_audio_48k):
        """Test SHA-256 computation."""
        from core.cache import CacheManager
        
        manager = CacheManager(mock_config)
        sha256 = manager._compute_file_sha256(Path(sample_audio_48k))
        
        assert len(sha256) == 64
        assert all(c in '0123456789abcdef' for c in sha256)
        
        # Verify consistency
        sha256_2 = manager._compute_file_sha256(Path(sample_audio_48k))
        assert sha256 == sha256_2
    
    def test_compute_dir_sha256(self, mock_config, temp_dir):
        """Test directory SHA-256 computation."""
        from core.cache import CacheManager
        
        manager = CacheManager(mock_config)
        
        # Create test directory with files
        test_dir = temp_dir / "test_model"
        test_dir.mkdir()
        (test_dir / "file1.txt").write_text("content1")
        (test_dir / "file2.txt").write_text("content2")
        subdir = test_dir / "subdir"
        subdir.mkdir()
        (subdir / "file3.txt").write_text("content3")
        
        sha256 = manager._get_dir_sha256(test_dir)
        assert len(sha256) == 64
        
        # Should be deterministic
        sha256_2 = manager._get_dir_sha256(test_dir)
        assert sha256 == sha256_2
    
    def test_register_and_verify_model(self, mock_config, temp_dir):
        """Test model registration and verification."""
        from core.cache import CacheManager
        
        manager = CacheManager(mock_config)
        
        # Create a mock model directory
        model_dir = temp_dir / "test_model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text('{"test": true}')
        (model_dir / "pytorch_model.bin").write_bytes(b"fake_model_weights")
        
        # Register
        entry = manager.register_model("test/model", model_dir, version="1.0")
        
        assert entry.model_id == "test/model"
        assert entry.version == "1.0"
        assert entry.size_bytes > 0
        assert len(entry.files) == 2
        assert "config.json" in entry.files
        assert "pytorch_model.bin" in entry.files
        
        # Verify it's cached
        assert manager.is_model_cached("test/model")
        assert manager.get_model_path("test/model") == model_dir
    
    def test_cache_status(self, mock_config, temp_dir):
        """Test cache status reporting."""
        from core.cache import CacheManager
        
        manager = CacheManager(mock_config)
        
        # Add a model
        model_dir = temp_dir / "model1"
        model_dir.mkdir()
        (model_dir / "file.txt").write_text("data")
        manager.register_model("model1", model_dir)
        
        status = manager.get_cache_status()
        
        assert status['models_cached'] == 1
        assert 'model1' in status['models']
        assert status['models']['model1']['size_gb'] > 0
    
    def test_clear_cache(self, mock_config, temp_dir):
        """Test cache clearing."""
        from core.cache import CacheManager
        
        manager = CacheManager(mock_config)
        
        # Add models
        for i in range(3):
            model_dir = temp_dir / f"model{i}"
            model_dir.mkdir()
            (model_dir / "file.txt").write_text(f"data{i}")
            manager.register_model(f"model{i}", model_dir)
        
        assert manager.get_cache_status()['models_cached'] == 3
        
        # Clear one
        manager.clear_cache("model1")
        assert manager.get_cache_status()['models_cached'] == 2
        assert not manager.is_model_cached("model1")
        
        # Clear all
        manager.clear_cache()
        assert manager.get_cache_status()['models_cached'] == 0
    
    def test_manifest_persistence(self, mock_config, temp_dir):
        """Test manifest saves and loads correctly."""
        from core.cache import CacheManager
        
        manager = CacheManager(mock_config)
        
        model_dir = temp_dir / "persist_model"
        model_dir.mkdir()
        (model_dir / "weights.bin").write_bytes(b"weights")
        manager.register_model("persist/model", model_dir)
        
        # Create new manager instance (simulates restart)
        manager2 = CacheManager(mock_config)
        
        assert manager2.is_model_cached("persist/model")
        assert manager2.get_model_path("persist/model") == model_dir


class TestEnvironmentSetup:
    """Tests for EnvironmentSetup class."""
    
    def test_environment_setup_initialization(self, mock_config):
        """Test EnvironmentSetup initializes with correct paths."""
        from core.env_setup import EnvironmentSetup
        
        setup = EnvironmentSetup(mock_config)
        
        assert setup.python_version == "3.12"
        assert setup.venv_path == Path("/content/venv")
        assert setup.python_executable == Path("/content/venv/bin/python")
        assert setup.pip_executable == Path("/content/venv/bin/pip")
    
    def test_get_python_path(self, mock_config):
        """Test getting Python executable path."""
        from core.env_setup import EnvironmentSetup
        
        setup = EnvironmentSetup(mock_config)
        path = setup.get_python_path()
        
        assert path == "/content/venv/bin/python"


def test_setup_cache_environment(mock_config):
    """Test setup_cache_environment function."""
    from core.cache import setup_cache_environment, CacheManager
    
    manager = setup_cache_environment(mock_config)
    
    assert isinstance(manager, CacheManager)
    assert os.environ['HF_HOME'] == mock_config['cache']['hf_home']
    assert os.environ['TORCH_HOME'] == mock_config['cache']['torch_home']


def test_setup_environment(mock_config):
    """Test setup_environment function."""
    from core.env_setup import setup_environment, EnvironmentSetup
    
    # This would actually create venv, so we just test initialization
    setup = EnvironmentSetup(mock_config)
    assert isinstance(setup, EnvironmentSetup)