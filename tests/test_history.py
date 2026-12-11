#!/usr/bin/env python3
"""
Tests for Stage 3: history.py (History Manager)
"""

import pytest
import json
import hashlib
from pathlib import Path
import tempfile
import soundfile as sf
import numpy as np


class TestHistoryItem:
    """Tests for HistoryItem dataclass."""
    
    def test_history_item_creation(self):
        """Test HistoryItem creation."""
        from stages.history import HistoryItem
        
        item = HistoryItem(
            name="anchor_20240101_120000",
            path="/path/to/anchor.wav",
            type="anchor",
            duration=5.0,
            sample_rate=48000,
            sha256="a" * 64,
            created_at="2024-01-01T12:00:00Z",
            metadata={"voice_category": "Tenor"}
        )
        
        assert item.name == "anchor_20240101_120000"
        assert item.type == "anchor"
        assert item.duration == 5.0


class TestHistoryManager:
    """Tests for HistoryManager class."""
    
    def test_history_manager_initialization(self, mock_config):
        """Test HistoryManager initializes."""
        from stages.history import HistoryManager
        
        manager = HistoryManager(mock_config)
        
        assert manager.anchors_dir.exists()
        assert manager.singing_dir.exists()
    
    def test_scan_empty_history(self, mock_config):
        """Test scanning empty history."""
        from stages.history import HistoryManager
        
        manager = HistoryManager(mock_config)
        history = manager.scan_history()
        
        assert 'anchors' in history
        assert 'singing' in history
        assert len(history['anchors']) == 0
        assert len(history['singing']) == 0
    
    def test_scan_anchors(self, mock_config, temp_dir):
        """Test scanning anchor directories."""
        from stages.history import HistoryManager
        
        manager = HistoryManager(mock_config)
        
        # Create a mock anchor directory
        anchor_dir = Path(mock_config['outputs']['anchors_dir']) / "anchor_20240101_120000"
        anchor_dir.mkdir(parents=True)
        
        # Create anchor.wav
        sr = 48000
        audio = np.sin(2 * np.pi * 440 * np.linspace(0, 3, sr * 3)) * 0.5
        sf.write(str(anchor_dir / "anchor.wav"), audio.astype(np.float32), sr)
        
        # Create metadata
        metadata = {
            'anchor_sha256': hashlib.sha256((anchor_dir / "anchor.wav").read_bytes()).hexdigest(),
            'prompt_text': "Test prompt",
            'characteristics': {"voice_category": "Tenor"},
            'created_at': "2024-01-01T12:00:00Z",
            'sample_rate': sr,
            'duration': 3.0
        }
        with open(anchor_dir / "metadata.json", 'w') as f:
            json.dump(metadata, f)
        
        anchors = manager._scan_anchors()
        
        assert len(anchors) == 1
        assert anchors[0].name == "anchor_20240101_120000"
        assert anchors[0].type == "anchor"
        assert anchors[0].duration == 3.0
        assert anchors[0].sample_rate == sr
    
    def test_scan_singing(self, mock_config, temp_dir):
        """Test scanning singing output files."""
        from stages.history import HistoryManager
        
        manager = HistoryManager(mock_config)
        
        # Create a mock singing file
        sr = 44100
        audio = np.sin(2 * np.pi * 440 * np.linspace(0, 5, sr * 5)) * 0.5
        wav_path = Path(mock_config['outputs']['singing_dir']) / "test_output.wav"
        sf.write(str(wav_path), audio.astype(np.float32), sr)
        
        singing = manager._scan_singing()
        
        assert len(singing) >= 1
        found = any(s.name == "test_output.wav" for s in singing)
        assert found
    
    def test_get_item_not_found(self, mock_config):
        """Test getting non-existent item."""
        from stages.history import HistoryManager
        
        manager = HistoryManager(mock_config)
        item = manager.get_item('anchor', 'nonexistent')
        
        assert item is None
    
    def test_delete_item_not_found(self, mock_config):
        """Test deleting non-existent item."""
        from stages.history import HistoryManager
        
        manager = HistoryManager(mock_config)
        result = manager.delete_item('anchor', 'nonexistent')
        
        assert result == False
    
    def test_delete_all_empty(self, mock_config):
        """Test deleting all from empty history."""
        from stages.history import HistoryManager
        
        manager = HistoryManager(mock_config)
        results = manager.delete_all()
        
        assert results == {'anchors': 0, 'singing': 0}
    
    def test_save_singing_metadata(self, mock_config, temp_dir):
        """Test saving singing metadata."""
        from stages.history import HistoryManager
        
        manager = HistoryManager(mock_config)
        wav_path = temp_dir / "test.wav"
        wav_path.write_bytes(b"dummy")
        
        metadata = {'anchor_similarity': 0.85, 'source_leakage_similarity': 0.30}
        manager.save_singing_metadata(str(wav_path), metadata)
        
        meta_path = temp_dir / "test.json"
        assert meta_path.exists()
        
        with open(meta_path) as f:
            saved = json.load(f)
        
        assert saved['anchor_similarity'] == 0.85
    
    def test_get_storage_usage(self, mock_config):
        """Test storage usage reporting."""
        from stages.history import HistoryManager
        
        manager = HistoryManager(mock_config)
        usage = manager.get_storage_usage()
        
        assert 'anchors' in usage
        assert 'singing' in usage
        assert 'total_mb' in usage
        assert usage['anchors']['count'] >= 0
        assert usage['singing']['count'] >= 0


class TestHistoryFunctions:
    """Tests for convenience functions."""
    
    def test_get_history(self, mock_config):
        """Test get_history function."""
        from stages.history import get_history
        
        history = get_history(mock_config)
        
        assert 'anchors' in history
        assert 'singing' in history
    
    def test_delete_history_item(self, mock_config):
        """Test delete_history_item function."""
        from stages.history import delete_history_item
        
        result = delete_history_item(mock_config, 'anchor', 'nonexistent')
        assert result == False
    
    def test_delete_all_history(self, mock_config):
        """Test delete_all_history function."""
        from stages.history import delete_all_history
        
        results = delete_all_history(mock_config)
        
        assert 'anchors' in results
        assert 'singing' in results