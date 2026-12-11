#!/usr/bin/env python3
"""
Cache Management for Voice Studio Factory
Handles persistent model caching on Google Drive with zero-redownload policy.
"""

import os
import json
import hashlib
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
import logging

logger = logging.getLogger(__name__)


@dataclass
class ModelManifestEntry:
    """Represents a single model in the download manifest."""
    model_id: str
    local_path: str
    sha256: str
    size_bytes: int
    files: List[str]
    downloaded_at: str
    version: str = "1.0"


class CacheManager:
    """Manages persistent model caching on Google Drive."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.cache_config = config.get('cache', {})
        self.hf_home = Path(self.cache_config.get('hf_home', '/content/drive/MyDrive/VoiceFactory/models_cache/hf'))
        self.torch_home = Path(self.cache_config.get('torch_home', '/content/drive/MyDrive/VoiceFactory/models_cache/torch'))
        self.seed_vc_path = Path(self.cache_config.get('seed_vc_path', '/content/drive/MyDrive/VoiceFactory/models_cache/seed_vc'))
        self.manifest_path = Path(self.cache_config.get('download_manifest', '/content/drive/MyDrive/VoiceFactory/models_cache/download_manifest.json'))
        
        # Create directories
        self.hf_home.mkdir(parents=True, exist_ok=True)
        self.torch_home.mkdir(parents=True, exist_ok=True)
        self.seed_vc_path.mkdir(parents=True, exist_ok=True)
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Set environment variables BEFORE importing any ML libraries
        os.environ['HF_HOME'] = str(self.hf_home)
        os.environ['TORCH_HOME'] = str(self.torch_home)
        os.environ['TRANSFORMERS_CACHE'] = str(self.hf_home / 'transformers')
        os.environ['HF_DATASETS_CACHE'] = str(self.hf_home / 'datasets')
        os.environ['HF_METRICS_CACHE'] = str(self.hf_home / 'metrics')
        
        self.manifest: Dict[str, ModelManifestEntry] = {}
        self._load_manifest()
    
    def _load_manifest(self) -> None:
        """Load the download manifest from disk."""
        if self.manifest_path.exists():
            try:
                with open(self.manifest_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.manifest = {
                        k: ModelManifestEntry(**v) for k, v in data.items()
                    }
                logger.info(f"Loaded manifest with {len(self.manifest)} entries")
            except Exception as e:
                logger.warning(f"Failed to load manifest: {e}, starting fresh")
                self.manifest = {}
        else:
            self.manifest = {}
    
    def _save_manifest(self) -> None:
        """Save the download manifest to disk."""
        try:
            with open(self.manifest_path, 'w', encoding='utf-8') as f:
                json.dump(
                    {k: asdict(v) for k, v in self.manifest.items()},
                    f,
                    indent=2,
                    ensure_ascii=False
                )
            logger.info(f"Saved manifest with {len(self.manifest)} entries")
        except Exception as e:
            logger.error(f"Failed to save manifest: {e}")
            raise
    
    def _compute_file_sha256(self, file_path: Path) -> str:
        """Compute SHA-256 hash of a file."""
        sha256 = hashlib.sha256()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                sha256.update(chunk)
        return sha256.hexdigest()

    def _compute_sha256(self, file_path: Path) -> str:
        """Alias for _compute_file_sha256."""
        return self._compute_file_sha256(file_path)
    
    def _get_dir_sha256(self, dir_path: Path) -> str:
        """Compute combined SHA-256 of all files in a directory."""
        hashes = []
        for file_path in sorted(dir_path.rglob('*')):
            if file_path.is_file():
                hashes.append(self._compute_sha256(file_path))
        combined = ''.join(hashes)
        return hashlib.sha256(combined.encode()).hexdigest()
    
    def is_model_cached(self, model_id: str) -> bool:
        """Check if a model is fully cached and valid."""
        if model_id not in self.manifest:
            return False
        
        entry = self.manifest[model_id]
        local_path = Path(entry.local_path)
        
        if not local_path.exists():
            logger.warning(f"Model {model_id} path missing: {local_path}")
            return False
        
        # Verify all files exist
        for rel_file in entry.files:
            file_path = local_path / rel_file
            if not file_path.exists():
                logger.warning(f"Model {model_id} file missing: {file_path}")
                return False
        
        # Verify SHA-256
        current_sha256 = self._get_dir_sha256(local_path)
        if current_sha256 != entry.sha256:
            logger.warning(f"Model {model_id} SHA-256 mismatch")
            return False
        
        logger.info(f"Model {model_id} verified from cache")
        return True
    
    def register_model(self, model_id: str, local_path: Path, version: str = "1.0") -> ModelManifestEntry:
        """Register a newly downloaded model in the manifest."""
        files = [str(f.relative_to(local_path)) for f in local_path.rglob('*') if f.is_file()]
        size_bytes = sum(f.stat().st_size for f in local_path.rglob('*') if f.is_file())
        sha256 = self._get_dir_sha256(local_path)
        
        from datetime import datetime
        entry = ModelManifestEntry(
            model_id=model_id,
            local_path=str(local_path),
            sha256=sha256,
            size_bytes=size_bytes,
            files=files,
            downloaded_at=datetime.utcnow().isoformat() + 'Z',
            version=version
        )
        
        self.manifest[model_id] = entry
        self._save_manifest()
        logger.info(f"Registered model {model_id} ({size_bytes / 1e9:.2f} GB)")
        return entry
    
    def get_model_path(self, model_id: str) -> Optional[Path]:
        """Get the local path of a cached model."""
        if model_id in self.manifest:
            return Path(self.manifest[model_id].local_path)
        return None
    
    def get_cache_status(self) -> Dict[str, Any]:
        """Get overall cache status."""
        total_size = sum(e.size_bytes for e in self.manifest.values())
        return {
            'models_cached': len(self.manifest),
            'total_size_gb': total_size / 1e9,
            'models': {
                k: {
                    'path': v.local_path,
                    'size_gb': v.size_bytes / 1e9,
                    'downloaded_at': v.downloaded_at
                }
                for k, v in self.manifest.items()
            }
        }
    
    def clear_cache(self, model_id: Optional[str] = None) -> None:
        """Clear cache for a specific model or all models."""
        if model_id:
            if model_id in self.manifest:
                entry = self.manifest[model_id]
                shutil.rmtree(entry.local_path, ignore_errors=True)
                del self.manifest[model_id]
                self._save_manifest()
                logger.info(f"Cleared cache for {model_id}")
        else:
            for entry in self.manifest.values():
                shutil.rmtree(entry.local_path, ignore_errors=True)
            self.manifest.clear()
            self._save_manifest()
            logger.info("Cleared all cache")


def setup_cache_environment(config: Dict[str, Any]) -> CacheManager:
    """Setup cache environment variables and return CacheManager instance.
    
    This MUST be called before importing any ML libraries (torch, transformers, etc.)
    """
    return CacheManager(config)