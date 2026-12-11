"""
Centralized Model Loader with Singleton Pattern and LRU Cache for Target Features.

This module provides:
1. Singleton model loading to avoid duplicate model initialization
2. LRU cache for target features (style2, mel2, S_ori) keyed by target_path
3. Automatic GPU memory management
4. Thread-safe model access
"""

import torch
import threading
import numpy as np
from functools import lru_cache
from typing import Dict, Any, Optional, Tuple
import hashlib
import gc

# Global model cache
_model_cache: Dict[str, Any] = {}
_model_cache_lock = threading.Lock()

# Target features cache (LRU with max 8 entries)
_target_features_cache: Dict[str, Dict[str, Any]] = {}
_target_features_order: list = []  # For LRU tracking
_MAX_TARGET_CACHE_SIZE = 8
_target_cache_lock = threading.Lock()


def get_device() -> torch.device:
    """Get the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _compute_cache_key(target_path: str, f0_condition: bool, max_ref_sec: float, 
                       blend_target_path: Optional[str], blend_ratio: float) -> str:
    """Compute a unique cache key for target features."""
    key_parts = [
        target_path,
        str(f0_condition),
        str(max_ref_sec),
        blend_target_path or "",
        str(blend_ratio)
    ]
    key_string = "|".join(key_parts)
    return hashlib.md5(key_string.encode()).hexdigest()[:16]


def get_cached_target_features(cache_key: str) -> Optional[Dict[str, Any]]:
    """Get target features from LRU cache."""
    with _target_cache_lock:
        if cache_key in _target_features_cache:
            # Move to end (most recently used)
            _target_features_order.remove(cache_key)
            _target_features_order.append(cache_key)
            return _target_features_cache[cache_key]
    return None


def set_cached_target_features(cache_key: str, features: Dict[str, Any]) -> None:
    """Set target features in LRU cache."""
    with _target_cache_lock:
        if cache_key in _target_features_cache:
            _target_features_order.remove(cache_key)
        elif len(_target_features_cache) >= _MAX_TARGET_CACHE_SIZE:
            # Evict least recently used
            oldest_key = _target_features_order.pop(0)
            del _target_features_cache[oldest_key]
        
        _target_features_cache[cache_key] = features
        _target_features_order.append(cache_key)


def clear_target_features_cache() -> None:
    """Clear the target features cache."""
    with _target_cache_lock:
        _target_features_cache.clear()
        _target_features_order.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_model_cache_key(model_type: str, checkpoint: Optional[str], config: Optional[str], 
                        f0_condition: bool, fp16: bool) -> str:
    """Generate a unique cache key for a model configuration."""
    key_parts = [model_type, checkpoint or "default", config or "default", 
                 str(f0_condition), str(fp16)]
    key_string = "|".join(key_parts)
    return hashlib.md5(key_string.encode()).hexdigest()[:16]


def get_cached_model(cache_key: str) -> Optional[Any]:
    """Get a model from the global cache."""
    with _model_cache_lock:
        return _model_cache.get(cache_key)


def set_cached_model(cache_key: str, model: Any) -> None:
    """Store a model in the global cache."""
    with _model_cache_lock:
        _model_cache[cache_key] = model


def clear_model_cache() -> None:
    """Clear all cached models and free GPU memory."""
    with _model_cache_lock:
        _model_cache.clear()
    with _target_cache_lock:
        _target_features_cache.clear()
        _target_features_order.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class ModelLoader:
    """
    Singleton model loader that manages model lifecycle and caching.
    
    Usage:
        loader = ModelLoader()
        models = loader.load_models(args)
        # Subsequent calls with same args return cached models
    """
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.device = get_device()
        self._current_models = None
        self._current_args_hash = None
    
    def load_models(self, args) -> Tuple[Any, ...]:
        """
        Load models with caching. Returns cached models if args match.
        
        Args:
            args: Namespace with checkpoint, config, f0_condition, fp16
            
        Returns:
            Tuple of (model, semantic_fn, f0_fn, vocoder_fn, campplus_model, to_mel, mel_fn_args)
        """
        args_hash = get_model_cache_key(
            "seed_vc_v1",
            getattr(args, 'checkpoint', None),
            getattr(args, 'config', None),
            getattr(args, 'f0_condition', False),
            getattr(args, 'fp16', False)
        )
        
        # Check cache first
        cached = get_cached_model(args_hash)
        if cached is not None:
            print("[ModelLoader] Returning cached models")
            self._current_models = cached
            self._current_args_hash = args_hash
            return cached
        
        # Load models (import here to avoid circular imports)
        from inference import load_models as _load_models
        
        print("[ModelLoader] Loading models (first time or config changed)...")
        models = _load_models(args)
        
        # Cache the models
        set_cached_model(args_hash, models)
        self._current_models = models
        self._current_args_hash = args_hash
        
        return models
    
    def load_v2_models(self, args) -> Any:
        """Load V2 models with caching."""
        args_hash = get_model_cache_key(
            "seed_vc_v2",
            getattr(args, 'ar_checkpoint_path', None),
            getattr(args, 'cfm_checkpoint_path', None),
            getattr(args, 'f0_condition', True),  # V2 always uses F0
            getattr(args, 'fp16', True)
        )
        
        cached = get_cached_model(args_hash)
        if cached is not None:
            print("[ModelLoader] Returning cached V2 models")
            return cached
        
        from inference_v2 import load_v2_models as _load_v2_models
        
        print("[ModelLoader] Loading V2 models...")
        models = _load_v2_models(args)
        
        set_cached_model(args_hash, models)
        return models
    
    def get_current_models(self) -> Optional[Tuple[Any, ...]]:
        """Get currently loaded models."""
        return self._current_models
    
    def unload_models(self) -> None:
        """Unload current models and free memory."""
        self._current_models = None
        self._current_args_hash = None
        clear_model_cache()


# Global instance
_model_loader = None


def get_model_loader() -> ModelLoader:
    """Get the global ModelLoader instance."""
    global _model_loader
    if _model_loader is None:
        _model_loader = ModelLoader()
    return _model_loader


# Convenience functions for target features caching
def prepare_target_features_cached(
    target_path: str,
    models_bundle: Tuple,
    f0_condition: bool,
    max_ref_sec: float = 12.0,
    max_prompt_sec: float = 5.0,
    blend_target_path: Optional[str] = None,
    blend_ratio: float = 0.0,
    style_override: Optional[torch.Tensor] = None,
    target_array: Optional[torch.Tensor] = None,
    anti_leak: bool = False,
) -> Dict[str, Any]:
    """
    Prepare target features with LRU caching.
    
    This avoids recomputing style2, mel2, S_ori for the same target reference
    across multiple source conversions.
    """
    from inference import prepare_target_features as _prepare_target_features
    
    cache_key = _compute_cache_key(target_path, f0_condition, max_ref_sec, 
                                   blend_target_path, blend_ratio)
    
    # Try cache first
    cached = get_cached_target_features(cache_key)
    if cached is not None:
        print(f"[Cache] Using cached target features for {target_path}")
        # If style_override is provided, we need to merge it
        if style_override is not None:
            cached = cached.copy()
            cached["style2"] = style_override
        return cached
    
    # Compute features
    print(f"[Cache] Computing target features for {target_path}")
    features = _prepare_target_features(
        target_path=target_path,
        models_bundle=models_bundle,
        f0_condition=f0_condition,
        max_ref_sec=max_ref_sec,
        max_prompt_sec=max_prompt_sec,
        blend_target_path=blend_target_path,
        blend_ratio=blend_ratio,
        style_override=style_override,
        target_array=target_array,
        anti_leak=anti_leak,
    )
    
    # Cache the result
    set_cached_target_features(cache_key, features)
    
    return features


def convert_audio_with_cache(
    source_path: str,
    target_path: str,
    models_bundle: Tuple,
    output_path: Optional[str] = None,
    diffusion_steps: int = 45,
    length_adjust: float = 1.0,
    inference_cfg_rate: float = 0.65,
    f0_condition: bool = False,
    auto_f0_adjust: bool = False,
    semi_tone_shift: int = 0,
    target_features: Optional[Dict] = None,
    source_audio_array: Optional[torch.Tensor] = None,
    anti_leak: bool = False,
    anti_leak_tau: float = 0.30,
    clean_source: bool = True,
    max_ref_sec: float = 12.0,
    blend_target_path: Optional[str] = None,
    blend_ratio: float = 0.0,
    melody_f0: Optional[np.ndarray] = None,
) -> Tuple[torch.Tensor, int]:
    """
    Convert audio with automatic target features caching.
    
    If target_features is not provided, it will be computed and cached
    based on target_path and other parameters.
    """
    from inference import convert_audio as _convert_audio
    from inference import prepare_target_features as _prepare_target_features
    
    # Prepare target features with caching if not provided
    if target_features is None:
        target_features = prepare_target_features_cached(
            target_path=target_path,
            models_bundle=models_bundle,
            f0_condition=f0_condition,
            max_ref_sec=max_ref_sec,
            blend_target_path=blend_target_path,
            blend_ratio=blend_ratio,
            anti_leak=anti_leak,
        )
    
    return _convert_audio(
        source_path=source_path,
        target_path=target_path,
        models_bundle=models_bundle,
        output_path=output_path,
        diffusion_steps=diffusion_steps,
        length_adjust=length_adjust,
        inference_cfg_rate=inference_cfg_rate,
        f0_condition=f0_condition,
        auto_f0_adjust=auto_f0_adjust,
        semi_tone_shift=semi_tone_shift,
        target_features=target_features,
        source_audio_array=source_audio_array,
        anti_leak=anti_leak,
        anti_leak_tau=anti_leak_tau,
        clean_source=clean_source,
        melody_f0=melody_f0,
    )


# Batch processing helper
def convert_batch_parallel(
    source_paths: list,
    target_path: str,
    models_bundle: Tuple,
    diffusion_steps: int = 45,
    length_adjust: float = 1.0,
    inference_cfg_rate: float = 0.65,
    f0_condition: bool = False,
    auto_f0_adjust: bool = False,
    semi_tone_shift: int = 0,
    anti_leak: bool = False,
    anti_leak_tau: float = 0.30,
    max_ref_sec: float = 12.0,
    blend_target_path: Optional[str] = None,
    blend_ratio: float = 0.0,
    batch_size: int = 4,
    melody_f0: Optional[np.ndarray] = None,
) -> list:
    """
    Convert multiple source files in parallel batches.
    
    This reuses target features across all conversions and processes
    sources in batches for better GPU utilization.
    """
    from inference import convert_audio as _convert_audio
    
    # Prepare target features once (with caching)
    target_features = prepare_target_features_cached(
        target_path=target_path,
        models_bundle=models_bundle,
        f0_condition=f0_condition,
        max_ref_sec=max_ref_sec,
        blend_target_path=blend_target_path,
        blend_ratio=blend_ratio,
        anti_leak=anti_leak,
    )
    
    results = []
    
    # Process in batches
    for i in range(0, len(source_paths), batch_size):
        batch = source_paths[i:i + batch_size]
        print(f"[Batch] Processing batch {i//batch_size + 1}/{(len(source_paths) + batch_size - 1)//batch_size} ({len(batch)} files)")
        
        for source_path in batch:
            try:
                audio, sr = _convert_audio(
                    source_path=source_path,
                    target_path=target_path,
                    models_bundle=models_bundle,
                    output_path=None,
                    diffusion_steps=diffusion_steps,
                    length_adjust=length_adjust,
                    inference_cfg_rate=inference_cfg_rate,
                    f0_condition=f0_condition,
                    auto_f0_adjust=auto_f0_adjust,
                    semi_tone_shift=semi_tone_shift,
                    target_features=target_features,
                    source_audio_array=None,
                    anti_leak=anti_leak,
                    anti_leak_tau=anti_leak_tau,
                    clean_source=True,
                    melody_f0=melody_f0,
                )
                results.append((source_path, audio, sr))
            except Exception as e:
                print(f"[Batch] Error processing {source_path}: {e}")
                results.append((source_path, None, None))
        
        # Clear cache between batches to avoid OOM
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    return results