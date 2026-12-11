#!/usr/bin/env python3
"""
Tests for Stage 1: designer.py (Voice Designer & Anchor Management)
"""

import pytest
import numpy as np
import hashlib
import time
from pathlib import Path
import tempfile
import soundfile as sf
import json


class TestVoiceCandidate:
    """Tests for VoiceCandidate dataclass."""
    
    def test_voice_candidate_creation(self):
        """Test VoiceCandidate creation and fields."""
        from stages.designer import VoiceCandidate
        
        candidate = VoiceCandidate(
            index=0,
            audio_path="/path/to/candidate_00.wav",
            prompt_text="A warm tenor voice...",
            seed=12345,
            duration=5.0,
            sample_rate=48000,
            sha256="a" * 64,
            created_at="2024-01-01T00:00:00Z"
        )
        
        assert candidate.index == 0
        assert candidate.seed == 12345
        assert candidate.duration == 5.0
        assert candidate.sample_rate == 48000


class TestAnchorData:
    """Tests for AnchorData dataclass."""
    
    def test_anchor_data_creation(self):
        """Test AnchorData creation."""
        from stages.designer import AnchorData
        
        anchor = AnchorData(
            anchor_path="/path/to/anchor.wav",
            embedding_path="/path/to/embedding.npy",
            metadata_path="/path/to/metadata.json",
            sha256="b" * 64,
            prompt_text="A warm tenor voice...",
            characteristics={"voice_category": "Tenor", "f0_median": 220},
            created_at="2024-01-01T00:00:00Z",
            sample_rate=48000,
            duration=5.0
        )
        
        assert anchor.sha256 == "b" * 64
        assert anchor.sample_rate == 48000
        assert anchor.characteristics['voice_category'] == "Tenor"


class TestVoxCPM2Wrapper:
    """Tests for VoxCPM2Wrapper class (mocked)."""
    
    def test_vox_cpm2_initialization(self, mock_config):
        """Test VoxCPM2Wrapper initializes with config."""
        from stages.designer import VoxCPM2Wrapper
        
        wrapper = VoxCPM2Wrapper(mock_config)
        
        assert wrapper.repo_id == "openbmb/VoxCPM2"
        assert wrapper.sample_rate == 48000
        assert wrapper.num_candidates == 4
        assert wrapper.device in ['cuda', 'cpu']
        assert not wrapper._loaded
    
    def test_generate_candidates(self, mock_config, temp_dir):
        """Test candidate generation."""
        from stages.designer import VoxCPM2Wrapper
        
        wrapper = VoxCPM2Wrapper(mock_config)
        output_dir = temp_dir / "candidates"
        
        candidates = wrapper.generate_candidates(
            prompt_text="Test prompt",
            num_candidates=3,
            output_dir=output_dir
        )
        
        assert len(candidates) == 3
        for i, c in enumerate(candidates):
            assert c.index == i
            assert c.prompt_text == "Test prompt"
            assert c.duration > 0
            assert c.sample_rate == 48000
            assert len(c.sha256) == 64
            assert Path(c.audio_path).exists()
            
            # Verify audio file is valid
            import soundfile as sf
            info = sf.info(c.audio_path)
            assert info.samplerate == 48000
            assert abs(info.duration - c.duration) < 0.1
    
    def test_unload(self, mock_config):
        """Test model unloading."""
        from stages.designer import VoxCPM2Wrapper
        
        wrapper = VoxCPM2Wrapper(mock_config)
        wrapper._loaded = True
        wrapper.model = "dummy"
        
        wrapper.unload()
        
        assert not wrapper._loaded
        assert wrapper.model is None


class TestECAPAEmbedder:
    """Tests for ECAPAEmbedder class (mocked)."""
    
    def test_ecapa_initialization(self, mock_config):
        """Test ECAPAEmbedder initializes with config."""
        from stages.designer import ECAPAEmbedder
        
        embedder = ECAPAEmbedder(mock_config)
        
        assert embedder.repo_id == "speechbrain/spkrec-ecapa-voxceleb"
        assert embedder.sample_rate == 16000
        assert embedder.threshold_anchor == 0.70
        assert embedder.threshold_source == 0.45
        assert not embedder._loaded
    
    def test_extract_embedding(self, mock_config, sample_audio_16k):
        """Test embedding extraction."""
        from stages.designer import ECAPAEmbedder
        
        embedder = ECAPAEmbedder(mock_config)
        embedding = embedder.extract_embedding(sample_audio_16k)
        
        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (192,)
        assert embedding.dtype == np.float32
        # Should be normalized
        assert abs(np.linalg.norm(embedding) - 1.0) < 0.01
    
    def test_embedding_deterministic(self, mock_config, sample_audio_16k):
        """Test that same audio produces same embedding."""
        from stages.designer import ECAPAEmbedder
        
        embedder = ECAPAEmbedder(mock_config)
        emb1 = embedder.extract_embedding(sample_audio_16k)
        emb2 = embedder.extract_embedding(sample_audio_16k)
        
        np.testing.assert_array_almost_equal(emb1, emb2)
    
    def test_compute_similarity(self, mock_config):
        """Test cosine similarity computation."""
        from stages.designer import ECAPAEmbedder
        
        embedder = ECAPAEmbedder(mock_config)
        
        # Identical vectors
        v1 = np.ones(192, dtype=np.float32)
        v1 = v1 / np.linalg.norm(v1)
        sim = embedder.compute_similarity(v1, v1)
        assert abs(sim - 1.0) < 0.001
        
        # Orthogonal vectors
        v2 = np.zeros(192, dtype=np.float32)
        v2[0] = 1.0
        v3 = np.zeros(192, dtype=np.float32)
        v3[1] = 1.0
        sim = embedder.compute_similarity(v2, v3)
        assert abs(sim - 0.0) < 0.001
    
    def test_verify_anchor_match(self, mock_config):
        """Test anchor match verification."""
        from stages.designer import ECAPAEmbedder
        
        embedder = ECAPAEmbedder(mock_config)
        
        # Same embedding = match
        v = np.ones(192, dtype=np.float32) / np.sqrt(192)
        assert embedder.verify_anchor_match(v, v) == True
        
        # Very different = no match
        v2 = np.zeros(192, dtype=np.float32)
        v2[0] = 1.0
        assert embedder.verify_anchor_match(v, v2) == False
    
    def test_verify_no_source_leakage(self, mock_config):
        """Test source leakage verification."""
        from stages.designer import ECAPAEmbedder
        
        embedder = ECAPAEmbedder(mock_config)
        
        # Same embedding = leakage (similarity 1.0 > 0.45)
        v = np.ones(192, dtype=np.float32) / np.sqrt(192)
        assert embedder.verify_no_source_leakage(v, v) == False
        
        # Very different = no leakage (similarity ~0.0 < 0.45)
        v2 = np.zeros(192, dtype=np.float32)
        v2[0] = 1.0
        assert embedder.verify_no_source_leakage(v, v2) == True


class TestAnchorManager:
    """Tests for AnchorManager class."""
    
    def test_anchor_manager_initialization(self, mock_config):
        """Test AnchorManager initializes."""
        from stages.designer import AnchorManager
        
        manager = AnchorManager(mock_config)
        
        assert manager.anchors_dir.exists()
        assert manager.ecapa is not None
    
    def test_lock_anchor(self, mock_config, temp_dir):
        """Test locking a candidate as anchor."""
        from stages.designer import AnchorManager, VoiceCandidate, VoxCPM2Wrapper
        
        manager = AnchorManager(mock_config)
        wrapper = VoxCPM2Wrapper(mock_config)
        
        # Generate a candidate first
        candidates = wrapper.generate_candidates("Test prompt", 1, temp_dir / "cands")
        candidate = candidates[0]
        
        # Lock as anchor
        characteristics = {"voice_category": "Tenor", "f0_median": 220}
        anchor_data = manager.lock_anchor(candidate, "Test prompt", characteristics)
        
        assert anchor_data.anchor_path.endswith("anchor.wav")
        assert anchor_data.embedding_path.endswith("anchor_embedding.npy")
        assert anchor_data.metadata_path.endswith("metadata.json")
        assert anchor_data.sha256 == candidate.sha256
        assert anchor_data.prompt_text == "Test prompt"
        assert anchor_data.characteristics == characteristics
        
        # Verify files exist
        assert Path(anchor_data.anchor_path).exists()
        assert Path(anchor_data.embedding_path).exists()
        assert Path(anchor_data.metadata_path).exists()
        
        # Verify metadata content
        with open(anchor_data.metadata_path) as f:
            meta = json.load(f)
        assert meta['anchor_sha256'] == candidate.sha256
        assert meta['prompt_text'] == "Test prompt"
    
    def test_lock_anchor_sha256_verification(self, mock_config, temp_dir):
        """Test that lock_anchor verifies SHA-256."""
        from stages.designer import AnchorManager, VoiceCandidate
        from stages.designer import VoxCPM2Wrapper
        
        manager = AnchorManager(mock_config)
        wrapper = VoxCPM2Wrapper(mock_config)
        
        candidates = wrapper.generate_candidates("Test", 1, temp_dir / "cands")
        candidate = candidates[0]
        
        # Corrupt the candidate file
        Path(candidate.audio_path).write_bytes(b"corrupted")
        
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            manager.lock_anchor(candidate, "Test", {})
    
    def test_load_anchor(self, mock_config, temp_dir):
        """Test loading an existing anchor."""
        from stages.designer import AnchorManager, VoxCPM2Wrapper
        
        manager = AnchorManager(mock_config)
        wrapper = VoxCPM2Wrapper(mock_config)
        
        # Create and lock anchor
        candidates = wrapper.generate_candidates("Test prompt", 1, temp_dir / "cands")
        anchor_data = manager.lock_anchor(candidates[0], "Test prompt", {"test": True})
        
        # Load it back
        anchor_dir = Path(anchor_data.anchor_path).parent
        loaded = manager.load_anchor(anchor_dir)
        
        assert loaded.anchor_path == anchor_data.anchor_path
        assert loaded.sha256 == anchor_data.sha256
        assert loaded.prompt_text == anchor_data.prompt_text
        assert loaded.characteristics == anchor_data.characteristics
    
    def test_load_anchor_sha256_mismatch(self, mock_config, temp_dir):
        """Test load_anchor detects SHA-256 mismatch."""
        from stages.designer import AnchorManager, VoxCPM2Wrapper
        
        manager = AnchorManager(mock_config)
        wrapper = VoxCPM2Wrapper(mock_config)
        
        candidates = wrapper.generate_candidates("Test", 1, temp_dir / "cands")
        anchor_data = manager.lock_anchor(candidates[0], "Test", {})
        
        # Corrupt the anchor file
        Path(anchor_data.anchor_path).write_bytes(b"corrupted")
        
        with pytest.raises(ValueError, match="Anchor SHA-256 mismatch"):
            manager.load_anchor(Path(anchor_data.anchor_path).parent)
    
    def test_list_anchors(self, mock_config, temp_dir):
        """Test listing anchors."""
        from stages.designer import AnchorManager, VoxCPM2Wrapper
        
        manager = AnchorManager(mock_config)
        wrapper = VoxCPM2Wrapper(mock_config)
        
        # Create multiple anchors
        for i in range(3):
            candidates = wrapper.generate_candidates(f"Prompt {i}", 1, temp_dir / f"cands{i}")
            manager.lock_anchor(candidates[0], f"Prompt {i}", {"index": i})
            time.sleep(0.01)
        
        anchors = manager.list_anchors()
        
        assert len(anchors) == 3
        for a in anchors:
            assert 'dir' in a
            assert 'name' in a
            assert 'created_at' in a
            assert 'sha256' in a
            assert 'prompt_text' in a
    
    def test_verify_anchor_integrity(self, mock_config, temp_dir):
        """Test anchor integrity verification."""
        from stages.designer import AnchorManager, VoxCPM2Wrapper
        
        manager = AnchorManager(mock_config)
        wrapper = VoxCPM2Wrapper(mock_config)
        
        candidates = wrapper.generate_candidates("Test", 1, temp_dir / "cands")
        anchor_data = manager.lock_anchor(candidates[0], "Test", {})
        
        # Should pass
        assert manager.verify_anchor_integrity(anchor_data) == True
        
        # Corrupt and should fail
        Path(anchor_data.anchor_path).write_bytes(b"corrupted")
        assert manager.verify_anchor_integrity(anchor_data) == False


def test_design_voice_function(mock_config, temp_dir):
    """Test design_voice convenience function."""
    from stages.designer import design_voice
    
    candidates, wrapper = design_voice(
        prompt_text="Test voice",
        config=mock_config,
        output_dir=temp_dir / "design_out",
        num_candidates=2
    )
    
    assert len(candidates) == 2
    assert wrapper is not None


def test_lock_anchor_function(mock_config, temp_dir):
    """Test lock_anchor convenience function."""
    from stages.designer import design_voice, lock_anchor
    
    candidates, _ = design_voice("Test", mock_config, output_dir=temp_dir / "cands", num_candidates=1)
    anchor = lock_anchor(candidates[0], "Test", {"category": "Test"}, mock_config)
    
    assert anchor is not None
    assert anchor.sha256 == candidates[0].sha256