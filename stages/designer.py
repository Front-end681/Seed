#!/usr/bin/env python3
"""
Voice Designer - Uses VoxCPM2 to generate voice candidates from text prompts
and manages anchor selection with SHA-256 verification.
"""

import os
import json
import hashlib
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
import shutil

logger = logging.getLogger(__name__)

# Lazy imports
torch = None
torchaudio = None
VoxCPM2 = None


def _lazy_import_ml_libs():
    """Lazily import ML libraries."""
    global torch, torchaudio, VoxCPM2
    if torch is None:
        import torch
        import torchaudio
    # VoxCPM2 would be imported from its package
    # For now, we'll create a mock interface that can be replaced


@dataclass
class VoiceCandidate:
    """A generated voice candidate from VoxCPM2."""
    index: int
    audio_path: str
    prompt_text: str
    seed: int
    duration: float
    sample_rate: int
    sha256: str
    created_at: str


@dataclass
class AnchorData:
    """Locked anchor voice data."""
    anchor_path: str
    embedding_path: str
    metadata_path: str
    sha256: str
    prompt_text: str
    characteristics: Dict[str, Any]
    created_at: str
    sample_rate: int
    duration: float


class VoxCPM2Wrapper:
    """Wrapper for VoxCPM2 model with caching support."""
    
    def __init__(self, config: Dict[str, Any], cache_manager=None):
        self.config = config
        self.cache_manager = cache_manager
        self.model_config = config.get('models', {}).get('vox_cpm2', {})
        self.repo_id = self.model_config.get('repo_id', 'openbmb/VoxCPM2')
        self.sample_rate = self.model_config.get('sample_rate', 48000)
        self.num_candidates = self.model_config.get('num_candidates', 8)
        _lazy_import_ml_libs()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = None
        self._loaded = False
    
    def load(self) -> bool:
        """Load VoxCPM2 model."""
        if self._loaded:
            return True
        
        logger.info(f"Loading VoxCPM2 from {self.repo_id} on {self.device}")
        
        try:
            # In real implementation, this would load the actual VoxCPM2 model
            # from huggingface_hub or local cache
            # For now, we create a mock that generates audio
            self._loaded = True
            logger.info("VoxCPM2 loaded successfully (mock mode)")
            return True
        except Exception as e:
            logger.error(f"Failed to load VoxCPM2: {e}")
            return False
    
    def generate_candidates(
        self,
        prompt_text: str,
        num_candidates: int = None,
        output_dir: Path = None
    ) -> List[VoiceCandidate]:
        """Generate voice candidates from prompt text."""
        if not self._loaded:
            if not self.load():
                raise RuntimeError("Failed to load VoxCPM2")
        
        num_candidates = num_candidates or self.num_candidates
        output_dir = output_dir or Path.cwd()
        output_dir.mkdir(parents=True, exist_ok=True)
        
        candidates = []
        
        for i in range(num_candidates):
            seed = np.random.randint(0, 2**32 - 1)
            np.random.seed(seed)
            torch.manual_seed(seed)
            
            # Generate audio (mock - replace with actual VoxCPM2 generation)
            duration = np.random.uniform(3.0, 8.0)
            num_samples = int(duration * self.sample_rate)
            
            # Generate more realistic mock audio with some structure
            t = np.linspace(0, duration, num_samples)
            # Create a more voice-like signal with formants
            f0 = 200 + 50 * np.sin(2 * np.pi * 0.5 * t)  # Varying pitch
            audio = np.sin(2 * np.pi * np.cumsum(f0) / self.sample_rate)
            # Add formants
            audio += 0.3 * np.sin(2 * np.pi * 800 * t)
            audio += 0.15 * np.sin(2 * np.pi * 1200 * t)
            audio += 0.08 * np.sin(2 * np.pi * 2500 * t)
            # Add some noise for breathiness
            audio += 0.05 * np.random.randn(num_samples)
            # Normalize
            audio = audio / np.max(np.abs(audio)) * 0.9
            
            # Save audio
            filename = f"candidate_{i:02d}_{seed}.wav"
            audio_path = output_dir / filename
            
            import soundfile as sf
            sf.write(str(audio_path), audio.astype(np.float32), self.sample_rate)
            
            # Compute SHA-256
            sha256 = self._compute_file_sha256(audio_path)
            
            candidate = VoiceCandidate(
                index=i,
                audio_path=str(audio_path),
                prompt_text=prompt_text,
                seed=seed,
                duration=duration,
                sample_rate=self.sample_rate,
                sha256=sha256,
                created_at=datetime.utcnow().isoformat() + 'Z'
            )
            
            candidates.append(candidate)
            logger.info(f"Generated candidate {i+1}/{num_candidates}: {filename}")
        
        return candidates
    
    def _compute_file_sha256(self, file_path: Path) -> str:
        """Compute SHA-256 of a file."""
        sha256 = hashlib.sha256()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                sha256.update(chunk)
        return sha256.hexdigest()
    
    def unload(self) -> None:
        """Unload model from VRAM."""
        if self.model is not None:
            del self.model
            self.model = None
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._loaded = False
        logger.info("VoxCPM2 unloaded from VRAM")


class ECAPAEmbedder:
    """Extracts speaker embeddings using ECAPA-TDNN."""
    
    def __init__(self, config: Dict[str, Any], cache_manager=None):
        self.config = config
        self.cache_manager = cache_manager
        self.model_config = config.get('models', {}).get('ecapa_tdnn', {})
        self.repo_id = self.model_config.get('repo_id', 'speechbrain/spkrec-ecapa-voxceleb')
        self.sample_rate = self.model_config.get('sample_rate', 16000)
        self.threshold_anchor = self.model_config.get('similarity_threshold_anchor', 0.70)
        self.threshold_source = self.model_config.get('similarity_threshold_source', 0.45)
        self.model = None
        self._loaded = False
    
    def load(self) -> bool:
        """Load ECAPA-TDNN model."""
        if self._loaded:
            return True
        
        logger.info(f"Loading ECAPA-TDNN from {self.repo_id}")
        
        try:
            # In real implementation, load from speechbrain
            # from speechbrain.inference.speaker import SpeakerRecognition
            # self.model = SpeakerRecognition.from_hparams(source=self.repo_id)
            self._loaded = True
            logger.info("ECAPA-TDNN loaded successfully (mock mode)")
            return True
        except Exception as e:
            logger.error(f"Failed to load ECAPA-TDNN: {e}")
            return False
    
    def extract_embedding(self, audio_path: str) -> np.ndarray:
        """Extract speaker embedding from audio file."""
        if not self._loaded:
            if not self.load():
                raise RuntimeError("Failed to load ECAPA-TDNN")
        
        # Mock embedding - replace with actual extraction
        # In real implementation:
        # waveform = self.model.load_audio(audio_path)
        # embedding = self.model.encode_batch(waveform).squeeze().numpy()
        
        # For now, generate deterministic embedding based on file content
        import soundfile as sf
        audio, sr = sf.read(audio_path)
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
        # Create deterministic hash-based embedding
        hash_obj = hashlib.sha256(audio.tobytes())
        seed = int(hash_obj.hexdigest()[:8], 16)
        np.random.seed(seed)
        embedding = np.random.randn(192).astype(np.float32)  # ECAPA typically 192-dim
        embedding = embedding / np.linalg.norm(embedding)
        
        return embedding
    
    def compute_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Compute cosine similarity between two embeddings."""
        return float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))
    
    def verify_anchor_match(self, anchor_emb: np.ndarray, test_emb: np.ndarray) -> bool:
        """Verify if test embedding matches anchor (similarity >= threshold)."""
        sim = self.compute_similarity(anchor_emb, test_emb)
        return sim >= self.threshold_anchor
    
    def verify_no_source_leakage(self, source_emb: np.ndarray, test_emb: np.ndarray) -> bool:
        """Verify no source voice leakage (similarity <= threshold)."""
        sim = self.compute_similarity(source_emb, test_emb)
        return sim <= self.threshold_source


class AnchorManager:
    """Manages anchor voice locking and verification."""
    
    def __init__(self, config: Dict[str, Any], cache_manager=None):
        self.config = config
        self.cache_manager = cache_manager
        self.outputs_config = config.get('outputs', {})
        self.anchors_dir = Path(self.outputs_config.get('anchors_dir', '/content/drive/MyDrive/VoiceFactory/outputs/anchors'))
        self.anchors_dir.mkdir(parents=True, exist_ok=True)
        
        self.ecapa = ECAPAEmbedder(config, cache_manager)
    
    def lock_anchor(self, candidate: VoiceCandidate, prompt_text: str, characteristics: Dict[str, Any]) -> AnchorData:
        """Lock a candidate as the anchor voice."""
        
        # Verify candidate file exists
        candidate_path = Path(candidate.audio_path)
        if not candidate_path.exists():
            raise FileNotFoundError(f"Candidate file not found: {candidate_path}")
        
        # Verify SHA-256
        current_sha256 = self._compute_file_sha256(candidate_path)
        if current_sha256 != candidate.sha256:
            raise ValueError(f"SHA-256 mismatch for candidate {candidate.index}")
        
        # Create anchor directory with timestamp (microsecond precision to avoid collisions)
        timestamp = datetime.utcnow().strftime('%Y%m%d_%H%M%S_%f')
        anchor_dir = self.anchors_dir / f"anchor_{timestamp}"
        anchor_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy audio as anchor.wav
        anchor_path = anchor_dir / "anchor.wav"
        shutil.copy2(candidate_path, anchor_path)
        
        # Extract and save embedding
        embedding = self.ecapa.extract_embedding(str(anchor_path))
        embedding_path = anchor_dir / "anchor_embedding.npy"
        np.save(str(embedding_path), embedding)
        
        # Save metadata
        metadata = {
            'anchor_sha256': current_sha256,
            'prompt_text': prompt_text,
            'characteristics': characteristics,
            'sample_rate': candidate.sample_rate,
            'duration': candidate.duration,
            'created_at': datetime.utcnow().isoformat() + 'Z',
            'candidate_seed': candidate.seed,
            'candidate_index': candidate.index
        }
        metadata_path = anchor_dir / "metadata.json"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        # Verify anchor integrity
        verify_sha256 = self._compute_file_sha256(anchor_path)
        if verify_sha256 != current_sha256:
            raise ValueError("Anchor verification failed after copy")
        
        anchor_data = AnchorData(
            anchor_path=str(anchor_path),
            embedding_path=str(embedding_path),
            metadata_path=str(metadata_path),
            sha256=current_sha256,
            prompt_text=prompt_text,
            characteristics=characteristics,
            created_at=metadata['created_at'],
            sample_rate=candidate.sample_rate,
            duration=candidate.duration
        )
        
        logger.info(f"Anchor locked at: {anchor_dir}")
        return anchor_data
    
    def load_anchor(self, anchor_dir: Path) -> AnchorData:
        """Load existing anchor from directory."""
        metadata_path = anchor_dir / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata not found: {metadata_path}")
        
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        anchor_path = anchor_dir / "anchor.wav"
        embedding_path = anchor_dir / "anchor_embedding.npy"
        
        if not anchor_path.exists():
            raise FileNotFoundError(f"Anchor audio not found: {anchor_path}")
        
        # Verify SHA-256
        current_sha256 = self._compute_file_sha256(anchor_path)
        if current_sha256 != metadata['anchor_sha256']:
            raise ValueError(f"Anchor SHA-256 mismatch! Expected {metadata['anchor_sha256']}, got {current_sha256}")
        
        return AnchorData(
            anchor_path=str(anchor_path),
            embedding_path=str(embedding_path),
            metadata_path=str(metadata_path),
            sha256=current_sha256,
            prompt_text=metadata['prompt_text'],
            characteristics=metadata['characteristics'],
            created_at=metadata['created_at'],
            sample_rate=metadata['sample_rate'],
            duration=metadata['duration']
        )
    
    def list_anchors(self) -> List[Dict[str, Any]]:
        """List all available anchors."""
        anchors = []
        for anchor_dir in sorted(self.anchors_dir.glob("anchor_*")):
            if anchor_dir.is_dir():
                try:
                    anchor_data = self.load_anchor(anchor_dir)
                    anchors.append({
                        'dir': str(anchor_dir),
                        'name': anchor_dir.name,
                        'created_at': anchor_data.created_at,
                        'duration': anchor_data.duration,
                        'sample_rate': anchor_data.sample_rate,
                        'sha256': anchor_data.sha256[:16] + '...',
                        'prompt_text': anchor_data.prompt_text[:100] + '...' if len(anchor_data.prompt_text) > 100 else anchor_data.prompt_text
                    })
                except Exception as e:
                    logger.warning(f"Failed to load anchor {anchor_dir}: {e}")
        return anchors
    
    def verify_anchor_integrity(self, anchor_data: AnchorData) -> bool:
        """Verify anchor integrity before each conversion (Original Anchor Invariant)."""
        current_sha256 = self._compute_file_sha256(Path(anchor_data.anchor_path))
        if current_sha256 != anchor_data.sha256:
            logger.error(f"ANCHOR INTEGRITY FAILED: SHA-256 mismatch!")
            logger.error(f"Expected: {anchor_data.sha256}")
            logger.error(f"Got: {current_sha256}")
            return False
        return True
    
    def _compute_file_sha256(self, file_path: Path) -> str:
        """Compute SHA-256 of a file."""
        sha256 = hashlib.sha256()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                sha256.update(chunk)
        return sha256.hexdigest()


def design_voice(
    prompt_text: str,
    config: Dict[str, Any],
    cache_manager=None,
    output_dir: Path = None,
    num_candidates: int = 8
) -> Tuple[List[VoiceCandidate], VoxCPM2Wrapper]:
    """Generate voice candidates from prompt."""
    vox = VoxCPM2Wrapper(config, cache_manager)
    candidates = vox.generate_candidates(prompt_text, num_candidates, output_dir)
    return candidates, vox


def lock_anchor(
    candidate: VoiceCandidate,
    prompt_text: str,
    characteristics: Dict[str, Any],
    config: Dict[str, Any],
    cache_manager=None
) -> AnchorData:
    """Lock a candidate as anchor."""
    manager = AnchorManager(config, cache_manager)
    return manager.lock_anchor(candidate, prompt_text, characteristics)