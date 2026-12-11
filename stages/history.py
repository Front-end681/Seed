#!/usr/bin/env python3
"""
History Manager - Manages previous outputs: listing, playback, deletion.
"""

import os
import json
import logging
import hashlib
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
import shutil

logger = logging.getLogger(__name__)


@dataclass
class HistoryItem:
    """A single item in the history."""
    name: str
    path: str
    type: str  # 'anchor' or 'singing'
    duration: float
    sample_rate: int
    sha256: str
    created_at: str
    metadata: Dict[str, Any]
    # For singing segments
    anchor_similarity: Optional[float] = None
    source_leakage_similarity: Optional[float] = None
    pitch_drift_semitones: Optional[float] = None


class HistoryManager:
    """Manages history of generated outputs on Google Drive."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.outputs_config = config.get('outputs', {})
        self.anchors_dir = Path(self.outputs_config.get('anchors_dir', '/content/drive/MyDrive/VoiceFactory/outputs/anchors'))
        self.singing_dir = Path(self.outputs_config.get('singing_dir', '/content/drive/MyDrive/VoiceFactory/outputs/singing'))
        
        self.anchors_dir.mkdir(parents=True, exist_ok=True)
        self.singing_dir.mkdir(parents=True, exist_ok=True)
    
    def scan_history(self) -> Dict[str, List[HistoryItem]]:
        """Scan and return all history items."""
        anchors = self._scan_anchors()
        singing = self._scan_singing()
        
        return {
            'anchors': anchors,
            'singing': singing
        }
    
    def _scan_anchors(self) -> List[HistoryItem]:
        """Scan anchor directories."""
        items = []
        
        for anchor_dir in sorted(self.anchors_dir.glob("anchor_*")):
            if not anchor_dir.is_dir():
                continue
            
            try:
                metadata_path = anchor_dir / "metadata.json"
                if not metadata_path.exists():
                    continue
                
                with open(metadata_path, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)
                
                anchor_path = anchor_dir / "anchor.wav"
                if not anchor_path.exists():
                    continue
                
                # Get audio info
                import soundfile as sf
                info = sf.info(str(anchor_path))
                
                # Compute SHA-256
                sha256 = self._compute_file_sha256(anchor_path)
                
                item = HistoryItem(
                    name=anchor_dir.name,
                    path=str(anchor_path),
                    type='anchor',
                    duration=info.duration,
                    sample_rate=info.samplerate,
                    sha256=sha256,
                    created_at=metadata.get('created_at', ''),
                    metadata=metadata,
                    anchor_similarity=None,
                    source_leakage_similarity=None,
                    pitch_drift_semitones=None
                )
                
                items.append(item)
                
            except Exception as e:
                logger.warning(f"Failed to scan anchor {anchor_dir}: {e}")
        
        return items
    
    def _scan_singing(self) -> List[HistoryItem]:
        """Scan singing output files."""
        items = []
        
        # Look for WAV files in singing directory
        for wav_file in sorted(self.singing_dir.rglob("*.wav")):
            if not wav_file.is_file():
                continue
            
            try:
                # Get audio info
                import soundfile as sf
                info = sf.info(str(wav_file))
                
                # Compute SHA-256
                sha256 = self._compute_file_sha256(wav_file)
                
                # Try to load metadata from companion JSON
                metadata_path = wav_file.with_suffix('.json')
                metadata = {}
                anchor_sim = None
                source_leak = None
                pitch_drift = None
                
                if metadata_path.exists():
                    try:
                        with open(metadata_path, 'r', encoding='utf-8') as f:
                            metadata = json.load(f)
                        anchor_sim = metadata.get('anchor_similarity')
                        source_leak = metadata.get('source_leakage_similarity')
                        pitch_drift = metadata.get('pitch_drift_semitones')
                    except Exception:
                        pass
                
                item = HistoryItem(
                    name=wav_file.name,
                    path=str(wav_file),
                    type='singing',
                    duration=info.duration,
                    sample_rate=info.samplerate,
                    sha256=sha256,
                    created_at=datetime.fromtimestamp(wav_file.stat().st_mtime).isoformat() + 'Z',
                    metadata=metadata,
                    anchor_similarity=anchor_sim,
                    source_leakage_similarity=source_leak,
                    pitch_drift_semitones=pitch_drift
                )
                
                items.append(item)
                
            except Exception as e:
                logger.warning(f"Failed to scan singing file {wav_file}: {e}")
        
        return items
    
    def get_item(self, item_type: str, name: str) -> Optional[HistoryItem]:
        """Get a specific history item."""
        if item_type == 'anchor':
            anchor_dir = self.anchors_dir / name
            if anchor_dir.exists():
                return self._load_anchor_item(anchor_dir)
        elif item_type == 'singing':
            # Search in singing directory
            for wav_file in self.singing_dir.rglob(name):
                if wav_file.is_file():
                    return self._load_singing_item(wav_file)
        return None
    
    def _load_anchor_item(self, anchor_dir: Path) -> Optional[HistoryItem]:
        """Load anchor item from directory."""
        try:
            metadata_path = anchor_dir / "metadata.json"
            with open(metadata_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
            
            anchor_path = anchor_dir / "anchor.wav"
            import soundfile as sf
            info = sf.info(str(anchor_path))
            sha256 = self._compute_file_sha256(anchor_path)
            
            return HistoryItem(
                name=anchor_dir.name,
                path=str(anchor_path),
                type='anchor',
                duration=info.duration,
                sample_rate=info.samplerate,
                sha256=sha256,
                created_at=metadata.get('created_at', ''),
                metadata=metadata
            )
        except Exception as e:
            logger.error(f"Failed to load anchor {anchor_dir}: {e}")
            return None
    
    def _load_singing_item(self, wav_file: Path) -> Optional[HistoryItem]:
        """Load singing item from file."""
        try:
            import soundfile as sf
            info = sf.info(str(wav_file))
            sha256 = self._compute_file_sha256(wav_file)
            
            metadata_path = wav_file.with_suffix('.json')
            metadata = {}
            anchor_sim = None
            source_leak = None
            pitch_drift = None
            
            if metadata_path.exists():
                with open(metadata_path, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)
                anchor_sim = metadata.get('anchor_similarity')
                source_leak = metadata.get('source_leakage_similarity')
                pitch_drift = metadata.get('pitch_drift_semitones')
            
            return HistoryItem(
                name=wav_file.name,
                path=str(wav_file),
                type='singing',
                duration=info.duration,
                sample_rate=info.samplerate,
                sha256=sha256,
                created_at=datetime.fromtimestamp(wav_file.stat().st_mtime).isoformat() + 'Z',
                metadata=metadata,
                anchor_similarity=anchor_sim,
                source_leakage_similarity=source_leak,
                pitch_drift_semitones=pitch_drift
            )
        except Exception as e:
            logger.error(f"Failed to load singing {wav_file}: {e}")
            return None
    
    def delete_item(self, item_type: str, name: str) -> bool:
        """Delete a single history item."""
        try:
            if item_type == 'anchor':
                anchor_dir = self.anchors_dir / name
                if anchor_dir.exists():
                    shutil.rmtree(anchor_dir)
                    logger.info(f"Deleted anchor: {name}")
                    return True
                return False
            
            elif item_type == 'singing':
                # Find and delete file + metadata
                deleted = False
                for wav_file in self.singing_dir.rglob(name):
                    if wav_file.is_file():
                        wav_file.unlink()
                        deleted = True
                        # Also delete metadata JSON if exists
                        meta_file = wav_file.with_suffix('.json')
                        if meta_file.exists():
                            meta_file.unlink()
                        logger.info(f"Deleted singing: {name}")
                
                # Clean up empty directories
                self._cleanup_empty_dirs(self.singing_dir)
                return deleted
            
            return False
            
        except Exception as e:
            logger.error(f"Failed to delete {item_type}/{name}: {e}")
            return False
    
    def delete_all(self, item_type: str = None) -> Dict[str, int]:
        """Delete all history items of a type, or all if type is None."""
        results = {'anchors': 0, 'singing': 0}
        
        if item_type is None or item_type == 'anchor':
            for anchor_dir in self.anchors_dir.glob("anchor_*"):
                if anchor_dir.is_dir():
                    shutil.rmtree(anchor_dir)
                    results['anchors'] += 1
            logger.info(f"Deleted {results['anchors']} anchors")
        
        if item_type is None or item_type == 'singing':
            for wav_file in self.singing_dir.rglob("*.wav"):
                if wav_file.is_file():
                    wav_file.unlink()
                    results['singing'] += 1
                    # Delete metadata
                    meta_file = wav_file.with_suffix('.json')
                    if meta_file.exists():
                        meta_file.unlink()
            
            self._cleanup_empty_dirs(self.singing_dir)
            logger.info(f"Deleted {results['singing']} singing files")
        
        return results
    
    def _cleanup_empty_dirs(self, root: Path) -> None:
        """Remove empty directories recursively."""
        for dir_path in sorted(root.rglob('*'), key=lambda p: len(p.parts), reverse=True):
            if dir_path.is_dir() and not any(dir_path.iterdir()):
                try:
                    dir_path.rmdir()
                except Exception:
                    pass
    
    def save_singing_metadata(self, wav_path: str, metadata: Dict[str, Any]) -> None:
        """Save metadata JSON for a singing file."""
        wav_file = Path(wav_path)
        meta_file = wav_file.with_suffix('.json')
        
        with open(meta_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    def get_storage_usage(self) -> Dict[str, Any]:
        """Get storage usage statistics."""
        anchor_size = 0
        anchor_count = 0
        for f in self.anchors_dir.rglob('*'):
            if f.is_file():
                anchor_size += f.stat().st_size
                if f.suffix == '.wav':
                    anchor_count += 1
        
        singing_size = 0
        singing_count = 0
        for f in self.singing_dir.rglob('*.wav'):
            if f.is_file():
                singing_size += f.stat().st_size
                singing_count += 1
        
        return {
            'anchors': {
                'count': anchor_count,
                'size_bytes': anchor_size,
                'size_mb': anchor_size / 1e6
            },
            'singing': {
                'count': singing_count,
                'size_bytes': singing_size,
                'size_mb': singing_size / 1e6
            },
            'total_mb': (anchor_size + singing_size) / 1e6
        }
    
    def _compute_file_sha256(self, file_path: Path) -> str:
        """Compute SHA-256 of a file."""
        sha256 = hashlib.sha256()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                sha256.update(chunk)
        return sha256.hexdigest()


def get_history(config: Dict[str, Any]) -> Dict[str, List[HistoryItem]]:
    """Convenience function to get history."""
    manager = HistoryManager(config)
    return manager.scan_history()


def delete_history_item(config: Dict[str, Any], item_type: str, name: str) -> bool:
    """Convenience function to delete history item."""
    manager = HistoryManager(config)
    return manager.delete_item(item_type, name)


def delete_all_history(config: Dict[str, Any], item_type: str = None) -> Dict[str, int]:
    """Convenience function to delete all history."""
    manager = HistoryManager(config)
    return manager.delete_all(item_type)