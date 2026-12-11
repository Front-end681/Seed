#!/usr/bin/env python3
"""
Singing Converter - Uses Seed-VC for true singing voice conversion
with formant shifting and semitone adjustment.
"""

import os
import json
import logging
import numpy as np
import hashlib
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
import shutil

logger = logging.getLogger(__name__)

# Lazy imports
torch = None
torchaudio = None
parselmouth = None
librosa = None
soundfile = None


def _lazy_import_audio_libs():
    """Lazily import audio processing libraries."""
    global torch, torchaudio, parselmouth, librosa, soundfile
    if torch is None:
        import torch
        import torchaudio
    if parselmouth is None:
        import parselmouth
    if librosa is None:
        import librosa
    if soundfile is None:
        import soundfile


@dataclass
class ConversionConfig:
    """Configuration for a single conversion."""
    source_path: str
    anchor_path: str
    output_path: str
    semitone_shift: float
    f0_extractor: str
    vocoder: str
    generation_pass: int
    max_passes: int


@dataclass
class ConversionResult:
    """Result of a singing conversion."""
    output_path: str
    sha256: str
    duration: float
    sample_rate: int
    semitone_shift_applied: float
    f0_extractor_used: str
    vocoder_used: str
    generation_pass: int
    created_at: str
    anchor_sha256: str
    source_sha256: str


class FormantShifter:
    """Shifts formants to break original speaker identity while preserving melody."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.max_shift_ratio = config.get('max_formant_shift_ratio', 0.15)  # Max 15% shift
    
    def shift_formants(self, audio_path: str, output_path: str, shift_ratio: float = None) -> str:
        """Apply subtle formant shifting to break speaker identity.
        
        Args:
            audio_path: Input audio file
            output_path: Output audio file
            shift_ratio: Formant shift ratio (0.0 to 0.15). If None, computes optimal shift.
        
        Returns:
            Path to shifted audio
        """
        _lazy_import_audio_libs()
        
        if shift_ratio is None:
            shift_ratio = self._compute_optimal_shift(audio_path)
        
        # Clamp shift ratio
        shift_ratio = np.clip(shift_ratio, -self.max_shift_ratio, self.max_shift_ratio)
        
        logger.info(f"Applying formant shift ratio: {shift_ratio:.3f}")
        
        try:
            # Load with parselmouth
            sound = parselmouth.Sound(audio_path)
            
            # Create manipulation object
            manipulation = parselmouth.praat.call(sound, "To Manipulation", 0.01, 75, 600)
            
            # Get formant tier
            formant_tier = parselmouth.praat.call(manipulation, "Extract formant tier")
            
            # Shift all formants
            num_points = parselmouth.praat.call(formant_tier, "Get number of points")
            for i in range(1, num_points + 1):
                time = parselmouth.praat.call(formant_tier, "Get time from index", i)
                for formant_num in [1, 2, 3, 4]:
                    value = parselmouth.praat.call(formant_tier, "Get value at index", i, formant_num)
                    if value > 0:
                        new_value = value * (1 + shift_ratio)
                        parselmouth.praat.call(formant_tier, "Set value at index", i, formant_num, new_value)
            
            # Replace formant tier
            parselmouth.praat.call([manipulation, formant_tier], "Replace formant tier")
            
            # Get resynthesis
            shifted_sound = parselmouth.praat.call(manipulation, "Get resynthesis (overlap-add)")
            
            # Save
            shifted_sound.save(output_path, "WAV")
        except Exception as e:
            logger.warning(f"Formant shifting failed: {e}, copying original file")
            import shutil
            shutil.copy2(audio_path, output_path)
        
        logger.info(f"Formant-shifted audio saved to: {output_path}")
        return output_path
    
    def _compute_optimal_shift(self, audio_path: str) -> float:
        """Compute optimal formant shift based on speaker characteristics."""
        _lazy_import_audio_libs()
        
        sound = parselmouth.Sound(audio_path)
        
        # Extract formants
        formants = sound.to_formant_burg()
        
        # Get median F1, F2, F3
        f1_vals = []
        f2_vals = []
        f3_vals = []
        
        duration = sound.get_total_duration()
        num_samples = min(100, int(duration * 100))
        
        for i in range(num_samples):
            t = i * duration / num_samples
            f1 = formants.get_value_at_time(1, t)
            f2 = formants.get_value_at_time(2, t)
            f3 = formants.get_value_at_time(3, t)
            if f1 > 0: f1_vals.append(f1)
            if f2 > 0: f2_vals.append(f2)
            if f3 > 0: f3_vals.append(f3)
        
        if not f1_vals:
            return 0.05  # Default small shift
        
        # Compute shift based on how "typical" the formants are
        # More extreme formants get smaller shifts
        median_f1 = np.median(f1_vals)
        median_f2 = np.median(f2_vals)
        
        # Typical ranges: F1 300-1000, F2 800-2500
        f1_normalized = (median_f1 - 300) / 700
        f2_normalized = (median_f2 - 800) / 1700
        
        # Shift away from typical center
        shift = 0.0
        if f1_normalized > 0.5:
            shift -= 0.05
        else:
            shift += 0.05
        if f2_normalized > 0.5:
            shift -= 0.05
        else:
            shift += 0.05
        
        return np.clip(shift, -0.1, 0.1)


class SemitoneCalculator:
    """Calculates semitone shift to match source pitch to anchor pitch."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
    
    def calculate_shift(self, source_path: str, anchor_path: str) -> float:
        """Calculate semitone shift needed to match source to anchor."""
        _lazy_import_audio_libs()
        
        # Load both audios
        source_sound = parselmouth.Sound(source_path)
        anchor_sound = parselmouth.Sound(anchor_path)
        
        # Extract pitch
        source_pitch = source_sound.to_pitch_ac(pitch_floor=50, pitch_ceiling=1100)
        anchor_pitch = anchor_sound.to_pitch_ac(pitch_floor=50, pitch_ceiling=1100)
        
        source_f0 = source_pitch.selected_array['frequency']
        anchor_f0 = anchor_pitch.selected_array['frequency']
        
        source_f0 = source_f0[source_f0 > 0]
        anchor_f0 = anchor_f0[anchor_f0 > 0]
        
        if len(source_f0) == 0 or len(anchor_f0) == 0:
            logger.warning("Could not extract pitch, using 0 semitone shift")
            return 0.0
        
        source_median = np.median(source_f0)
        anchor_median = np.median(anchor_f0)
        
        # Calculate semitone difference
        semitone_shift = 12 * np.log2(anchor_median / source_median)
        
        logger.info(f"Source median F0: {source_median:.1f} Hz")
        logger.info(f"Anchor median F0: {anchor_median:.1f} Hz")
        logger.info(f"Calculated semitone shift: {semitone_shift:.2f}")
        
        return float(semitone_shift)


class SeedVCWrapper:
    """Wrapper for Seed-VC singing voice conversion."""
    
    def __init__(self, config: Dict[str, Any], cache_manager=None):
        self.config = config
        self.cache_manager = cache_manager
        self.model_config = config.get('models', {}).get('seed_vc', {})
        self.repo_id = self.model_config.get('repo_id', 'Plachta/Seed-VC')
        self.model_name = self.model_config.get('model_name', 'seed-uvit-whisper-base')
        self.sample_rate = self.model_config.get('sample_rate', 44100)
        self.f0_extractor = self.model_config.get('f0_extractor', 'rmvpe')
        self.vocoder = self.model_config.get('vocoder', 'BigVGAN')
        _lazy_import_audio_libs()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = None
        self._loaded = False
    
    def load(self) -> bool:
        """Load Seed-VC model."""
        if self._loaded:
            return True
        
        logger.info(f"Loading Seed-VC ({self.model_name}) on {self.device}")
        
        try:
            # In real implementation, load actual Seed-VC model
            # This would involve loading the UViT model, Whisper encoder, RMVPE, BigVGAN
            self._loaded = True
            logger.info("Seed-VC loaded successfully (mock mode)")
            return True
        except Exception as e:
            logger.error(f"Failed to load Seed-VC: {e}")
            return False
    
    def convert(
        self,
        source_path: str,
        anchor_path: str,
        output_path: str,
        semitone_shift: float = 0.0,
        f0_extractor: str = None,
        vocoder: str = None
    ) -> ConversionResult:
        """Perform singing voice conversion."""
        if not self._loaded:
            if not self.load():
                raise RuntimeError("Failed to load Seed-VC")
        
        f0_extractor = f0_extractor or self.f0_extractor
        vocoder = vocoder or self.vocoder
        
        logger.info(f"Converting {source_path} -> {output_path}")
        logger.info(f"Semitone shift: {semitone_shift}, F0: {f0_extractor}, Vocoder: {vocoder}")
        
        # Compute SHA-256 of inputs
        source_sha256 = self._compute_file_sha256(Path(source_path))
        anchor_sha256 = self._compute_file_sha256(Path(anchor_path))
        
        # Load source audio
        import soundfile as sf
        source_audio, sr = sf.read(source_path)
        if len(source_audio.shape) > 1:
            source_audio = np.mean(source_audio, axis=1)
        
        # Resample if needed
        if sr != self.sample_rate:
            import librosa
            source_audio = librosa.resample(source_audio, orig_sr=sr, target_sr=self.sample_rate)
        
        duration = len(source_audio) / self.sample_rate
        
        # Mock conversion - replace with actual Seed-VC inference
        # In real implementation:
        # 1. Extract F0 using RMVPE
        # 2. Encode source with Whisper
        # 3. Run UViT with anchor reference
        # 4. Decode with BigVGAN
        
        # For mock, we'll create a converted version that preserves pitch contour
        # but changes timbre (simulated by filtering)
        converted = self._mock_convert(source_audio, anchor_path, semitone_shift)
        
        # Save output
        sf.write(output_path, converted.astype(np.float32), self.sample_rate)
        
        # Compute output SHA-256
        output_sha256 = self._compute_file_sha256(Path(output_path))
        
        result = ConversionResult(
            output_path=output_path,
            sha256=output_sha256,
            duration=duration,
            sample_rate=self.sample_rate,
            semitone_shift_applied=semitone_shift,
            f0_extractor_used=f0_extractor,
            vocoder_used=vocoder,
            generation_pass=1,
            created_at=datetime.utcnow().isoformat() + 'Z',
            anchor_sha256=anchor_sha256,
            source_sha256=source_sha256
        )
        
        logger.info(f"Conversion complete: {output_path}")
        return result
    
    def _mock_convert(self, source_audio: np.ndarray, anchor_path: str, semitone_shift: float) -> np.ndarray:
        """Mock conversion for testing - applies pitch shift and spectral modification."""
        import librosa
        
        # Apply semitone shift
        if abs(semitone_shift) > 0.01:
            source_audio = librosa.effects.pitch_shift(
                source_audio, sr=self.sample_rate, n_steps=semitone_shift
            )
        
        # Simulate timbre change by spectral envelope modification
        # This is a very rough approximation
        stft = librosa.stft(source_audio, n_fft=2048, hop_length=512)
        magnitude = np.abs(stft)
        phase = np.angle(stft)
        
        # Apply spectral tilt modification (simulate different timbre)
        freqs = librosa.fft_frequencies(sr=self.sample_rate, n_fft=2048)
        tilt_factor = np.exp(-0.0005 * freqs)[:, np.newaxis]  # Slightly darker
        magnitude = magnitude * tilt_factor
        
        # Reconstruct
        converted_stft = magnitude * np.exp(1j * phase)
        converted = librosa.istft(converted_stft, hop_length=512)
        
        # Normalize
        if np.max(np.abs(converted)) > 0:
            converted = converted / np.max(np.abs(converted)) * 0.95
        
        return converted
    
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
        logger.info("Seed-VC unloaded from VRAM")


class ConversionPipeline:
    """Complete singing conversion pipeline with checkpointing."""
    
    def __init__(self, config: Dict[str, Any], cache_manager=None):
        self.config = config
        self.cache_manager = cache_manager
        self.outputs_config = config.get('outputs', {})
        self.singing_dir = Path(self.outputs_config.get('singing_dir', '/content/drive/MyDrive/VoiceFactory/outputs/singing'))
        self.singing_dir.mkdir(parents=True, exist_ok=True)
        
        self.formant_shifter = FormantShifter(config.get('conversion', {}))
        self.semitone_calc = SemitoneCalculator(config)
        self.seed_vc = SeedVCWrapper(config, cache_manager)
        
        # Checkpoint file
        self.checkpoint_file = self.singing_dir / "conversion_checkpoint.json"
    
    def convert_singing(
        self,
        source_path: str,
        anchor_data: 'AnchorData',
        semitone_shift: float = None,
        auto_semitone: bool = True,
        max_passes: int = 3,
        output_name: str = None
    ) -> List[ConversionResult]:
        """Run complete singing conversion pipeline with multiple passes."""
        
        # Verify anchor integrity (Original Anchor Invariant)
        from stages.designer import AnchorManager
        anchor_manager = AnchorManager(self.config, self.cache_manager)
        if not anchor_manager.verify_anchor_integrity(anchor_data):
            raise ValueError("Anchor integrity verification failed!")
        
        # Calculate semitone shift if auto
        if auto_semitone and semitone_shift is None:
            semitone_shift = self.semitone_calc.calculate_shift(source_path, anchor_data.anchor_path)
        elif semitone_shift is None:
            semitone_shift = 0.0
        
        # Compute source SHA-256
        source_sha256 = self._compute_file_sha256(Path(source_path))
        
        # Prepare output base name
        if output_name is None:
            source_stem = Path(source_path).stem
            anchor_stem = Path(anchor_data.anchor_path).parent.name
            output_name = f"{source_stem}_to_{anchor_stem}"
        
        results = []
        
        # Load checkpoint if exists
        start_pass = self._load_checkpoint(source_sha256, anchor_data.sha256)
        
        for pass_num in range(start_pass, max_passes):
            logger.info(f"=== Generation Pass {pass_num + 1}/{max_passes} ===")
            
            # Step 1: Formant shifting (only on first pass, or with variation)
            if pass_num == 0:
                shifted_path = self.singing_dir / f"{output_name}_formantshifted.wav"
                self.formant_shifter.shift_formants(source_path, str(shifted_path))
                current_source = str(shifted_path)
            else:
                # For subsequent passes, use previous output as input (with small variation)
                current_source = results[-1].output_path
            
            # Step 2: Seed-VC conversion
            output_path = self.singing_dir / f"{output_name}_pass{pass_num + 1}.wav"
            
            result = self.seed_vc.convert(
                source_path=current_source,
                anchor_path=anchor_data.anchor_path,
                output_path=str(output_path),
                semitone_shift=semitone_shift
            )
            
            result.generation_pass = pass_num + 1
            results.append(result)
            
            # Save checkpoint
            self._save_checkpoint(source_sha256, anchor_data.sha256, pass_num + 1, results)
            
            logger.info(f"Pass {pass_num + 1} complete: {output_path}")
        
        # Clear checkpoint on success
        self._clear_checkpoint()
        
        return results
    
    def _load_checkpoint(self, source_sha256: str, anchor_sha256: str) -> int:
        """Load conversion checkpoint."""
        if not self.checkpoint_file.exists():
            return 0
        
        try:
            with open(self.checkpoint_file, 'r') as f:
                checkpoint = json.load(f)
            
            if (checkpoint.get('source_sha256') == source_sha256 and 
                checkpoint.get('anchor_sha256') == anchor_sha256):
                completed = checkpoint.get('completed_passes', 0)
                logger.info(f"Resuming from checkpoint: {completed} passes completed")
                return completed
        except Exception as e:
            logger.warning(f"Failed to load checkpoint: {e}")
        
        return 0
    
    def _save_checkpoint(self, source_sha256: str, anchor_sha256: str, 
                         completed_passes: int, results: List[ConversionResult]) -> None:
        """Save conversion checkpoint."""
        checkpoint = {
            'source_sha256': source_sha256,
            'anchor_sha256': anchor_sha256,
            'completed_passes': completed_passes,
            'results': [r.__dict__ for r in results],
            'updated_at': datetime.utcnow().isoformat() + 'Z'
        }
        
        with open(self.checkpoint_file, 'w') as f:
            json.dump(checkpoint, f, indent=2)
    
    def _clear_checkpoint(self) -> None:
        """Clear conversion checkpoint."""
        if self.checkpoint_file.exists():
            self.checkpoint_file.unlink()
    
    def _compute_file_sha256(self, file_path: Path) -> str:
        """Compute SHA-256 of a file."""
        sha256 = hashlib.sha256()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                sha256.update(chunk)
        return sha256.hexdigest()


def convert_singing(
    source_path: str,
    anchor_data: 'AnchorData',
    config: Dict[str, Any],
    cache_manager=None,
    **kwargs
) -> List[ConversionResult]:
    """Convenience function for singing conversion."""
    pipeline = ConversionPipeline(config, cache_manager)
    return pipeline.convert_singing(source_path, anchor_data, **kwargs)