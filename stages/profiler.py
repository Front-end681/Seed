#!/usr/bin/env python3
"""
Voice Profiler - Analyzes dry vocal samples to extract physical characteristics
and generate detailed voice prompts for VoxCPM2.
"""

import os
import json
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
import hashlib

logger = logging.getLogger(__name__)

# These will be imported lazily to avoid issues during testing
parselmouth = None
librosa = None
soundfile = None


def _lazy_import_audio_libs():
    """Lazily import audio processing libraries."""
    global parselmouth, librosa, soundfile
    if parselmouth is None:
        import parselmouth
    if librosa is None:
        import librosa
    if soundfile is None:
        import soundfile


@dataclass
class VoiceCharacteristics:
    """Physical voice characteristics extracted from audio."""
    f0_median: float
    f0_mean: float
    f0_std: float
    f0_min: float
    f0_max: float
    f0_range_semitones: float
    voice_category: str  # Bass, Baritone, Tenor, Alto, Soprano
    
    hnr_mean: float
    hnr_median: float
    jitter_local: float
    jitter_rap: float
    shimmer_local: float
    shimmer_apq: float
    
    spectral_centroid_mean: float
    spectral_centroid_std: float
    spectral_rolloff_mean: float
    spectral_bandwidth_mean: float
    spectral_flatness_mean: float
    spectral_tilt: float
    
    breathiness_score: float  # 0-1
    roughness_score: float    # 0-1
    warmth_score: float       # 0-1
    airiness_score: float     # 0-1
    
    duration: float
    sample_rate: int
    rms_energy: float
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VoicePrompt:
    """Generated voice prompt for VoxCPM2."""
    prompt_text: str
    characteristics: VoiceCharacteristics
    confidence: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'prompt_text': self.prompt_text,
            'characteristics': self.characteristics.to_dict(),
            'confidence': self.confidence
        }


class VoiceAnalyzer:
    """Analyzes dry vocal audio to extract physical voice characteristics."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.analysis_config = config.get('analysis', {})
        self.f0_min = self.analysis_config.get('f0_min', 50)
        self.f0_max = self.analysis_config.get('f0_max', 1100)
        self.hnr_threshold_breathy = self.analysis_config.get('hnr_threshold_breathy', 10.0)
        self.jitter_threshold_rough = self.analysis_config.get('jitter_threshold_rough', 0.02)
        self.shimmer_threshold_rough = self.analysis_config.get('shimmer_threshold_rough', 0.05)
        self.spectral_tilt_warm_threshold = self.analysis_config.get('spectral_tilt_warm_threshold', -5.0)
    
    def _hz_to_semitones(self, hz: float, ref_hz: float = 440.0) -> float:
        """Convert Hz to semitones relative to reference."""
        if hz <= 0:
            return 0.0
        return 12 * np.log2(hz / ref_hz)
    
    def _classify_voice_category(self, f0_median: float) -> str:
        """Classify voice category based on median F0."""
        # Typical ranges for singing voices
        if f0_median < 110:
            return "Bass"
        elif f0_median < 165:
            return "Baritone"
        elif f0_median < 220:
            return "Tenor"
        elif f0_median < 330:
            return "Alto"
        else:
            return "Soprano"
    
    def _compute_breathiness(self, hnr_mean: float, spectral_flatness: float) -> float:
        """Compute breathiness score (0-1). Lower HNR and higher flatness = more breathy."""
        hnr_score = max(0, 1 - (hnr_mean / 30.0))  # Normalize HNR
        flatness_score = min(1, spectral_flatness * 10)  # Spectral flatness is usually small
        return (hnr_score + flatness_score) / 2
    
    def _compute_roughness(self, jitter_local: float, shimmer_local: float) -> float:
        """Compute roughness score (0-1). Higher jitter/shimmer = rougher."""
        jitter_score = min(1, jitter_local / 0.05)
        shimmer_score = min(1, shimmer_local / 0.1)
        return (jitter_score + shimmer_score) / 2
    
    def _compute_warmth(self, spectral_tilt: float, spectral_centroid: float) -> float:
        """Compute warmth score (0-1). More negative tilt and lower centroid = warmer."""
        tilt_score = max(0, min(1, (-spectral_tilt + 10) / 20))  # Negative tilt = warm
        centroid_score = max(0, min(1, (4000 - spectral_centroid) / 4000))  # Lower centroid = warm
        return (tilt_score + centroid_score) / 2
    
    def _compute_airiness(self, hnr_mean: float, spectral_flatness: float, f0_std: float) -> float:
        """Compute airiness score (0-1)."""
        hnr_score = max(0, 1 - (hnr_mean / 25.0))
        flatness_score = min(1, spectral_flatness * 15)
        f0_var_score = min(1, f0_std / 50.0)
        return (hnr_score + flatness_score + f0_var_score) / 3
    
    def analyze(self, audio_path: str) -> VoiceCharacteristics:
        """Analyze a dry vocal audio file and extract characteristics."""
        _lazy_import_audio_libs()
        
        logger.info(f"Analyzing audio: {audio_path}")
        
        # Load audio
        audio, sr = librosa.load(audio_path, sr=None, mono=True)
        duration = len(audio) / sr
        rms_energy = np.sqrt(np.mean(audio**2))
        
        # Parse with parselmouth for detailed voice analysis
        sound = parselmouth.Sound(audio_path)
        
        # Pitch analysis
        pitch = sound.to_pitch_ac(
            time_step=0.01,
            pitch_floor=self.f0_min,
            pitch_ceiling=self.f0_max
        )
        pitch_values = pitch.selected_array['frequency']
        pitch_values = pitch_values[pitch_values > 0]
        
        if len(pitch_values) == 0:
            raise ValueError("No pitch detected in audio")
        
        f0_median = np.median(pitch_values)
        f0_mean = np.mean(pitch_values)
        f0_std = np.std(pitch_values)
        f0_min = np.min(pitch_values)
        f0_max = np.max(pitch_values)
        f0_range_semitones = self._hz_to_semitones(f0_max) - self._hz_to_semitones(f0_min)
        voice_category = self._classify_voice_category(f0_median)
        
        # Voice quality (HNR, Jitter, Shimmer)
        # Harmonicity
        harmonicity = sound.to_harmonicity_cc()
        hnr_values = harmonicity.values[harmonicity.values > 0]
        hnr_mean = np.mean(hnr_values) if len(hnr_values) > 0 else 0
        hnr_median = np.median(hnr_values) if len(hnr_values) > 0 else 0
        
        # Jitter and Shimmer using point process
        try:
            point_process = sound.to_point_process()
        except AttributeError:
            try:
                point_process = parselmouth.praat.call(sound, "To PointProcess (periodic)", 0, 0, 0.02)
            except Exception:
                point_process = None
        
        if point_process is not None:
            try:
                jitter_local = parselmouth.praat.call(
                    point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3
                )
            except Exception:
                jitter_local = 0.0
            
            try:
                jitter_rap = parselmouth.praat.call(
                    point_process, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3
                )
            except Exception:
                jitter_rap = 0.0
            
            # Shimmer
            try:
                shimmer_local = parselmouth.praat.call(
                    [sound, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6
                )
            except Exception:
                shimmer_local = 0.0
            
            try:
                shimmer_apq = parselmouth.praat.call(
                    [sound, point_process], "Get shimmer (apq)", 0, 0, 0.0001, 0.02, 1.3, 1.6
                )
            except Exception:
                shimmer_apq = 0.0
        else:
            jitter_local = 0.0
            jitter_rap = 0.0
            shimmer_local = 0.0
            shimmer_apq = 0.0
        
        # Spectral features using librosa
        stft = np.abs(librosa.stft(audio, n_fft=2048, hop_length=512))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
        
        spectral_centroids = librosa.feature.spectral_centroid(S=stft, sr=sr)[0]
        spectral_rolloff = librosa.feature.spectral_rolloff(S=stft, sr=sr)[0]
        spectral_bandwidth = librosa.feature.spectral_bandwidth(S=stft, sr=sr)[0]
        spectral_flatness = librosa.feature.spectral_flatness(S=stft)[0]
        
        spectral_centroid_mean = np.mean(spectral_centroids)
        spectral_centroid_std = np.std(spectral_centroids)
        spectral_rolloff_mean = np.mean(spectral_rolloff)
        spectral_bandwidth_mean = np.mean(spectral_bandwidth)
        spectral_flatness_mean = np.mean(spectral_flatness)
        
        # Spectral tilt (linear regression of log spectrum)
        mean_spectrum = np.mean(stft, axis=1)
        log_spectrum = np.log(mean_spectrum + 1e-10)
        valid = np.isfinite(log_spectrum)
        if np.sum(valid) > 2:
            x = freqs[valid]
            y = log_spectrum[valid]
            slope = np.polyfit(x, y, 1)[0]
            spectral_tilt = slope * 1000  # Scale for readability
        else:
            spectral_tilt = 0.0
        
        # Compute perceptual scores
        breathiness = self._compute_breathiness(hnr_mean, spectral_flatness_mean)
        roughness = self._compute_roughness(jitter_local, shimmer_local)
        warmth = self._compute_warmth(spectral_tilt, spectral_centroid_mean)
        airiness = self._compute_airiness(hnr_mean, spectral_flatness_mean, f0_std)
        
        characteristics = VoiceCharacteristics(
            f0_median=float(f0_median),
            f0_mean=float(f0_mean),
            f0_std=float(f0_std),
            f0_min=float(f0_min),
            f0_max=float(f0_max),
            f0_range_semitones=float(f0_range_semitones),
            voice_category=voice_category,
            hnr_mean=float(hnr_mean),
            hnr_median=float(hnr_median),
            jitter_local=float(jitter_local),
            jitter_rap=float(jitter_rap),
            shimmer_local=float(shimmer_local),
            shimmer_apq=float(shimmer_apq),
            spectral_centroid_mean=float(spectral_centroid_mean),
            spectral_centroid_std=float(spectral_centroid_std),
            spectral_rolloff_mean=float(spectral_rolloff_mean),
            spectral_bandwidth_mean=float(spectral_bandwidth_mean),
            spectral_flatness_mean=float(spectral_flatness_mean),
            spectral_tilt=float(spectral_tilt),
            breathiness_score=float(breathiness),
            roughness_score=float(roughness),
            warmth_score=float(warmth),
            airiness_score=float(airiness),
            duration=float(duration),
            sample_rate=int(sr),
            rms_energy=float(rms_energy)
        )
        
        logger.info(f"Analysis complete: {voice_category}, F0 median: {f0_median:.1f}Hz")
        return characteristics
    
    def generate_prompt(self, characteristics: VoiceCharacteristics) -> VoicePrompt:
        """Generate a detailed voice prompt for VoxCPM2 from characteristics."""
        
        parts = []
        
        # Voice category and pitch
        parts.append(f"A {characteristics.voice_category.lower()} voice")
        parts.append(f"with a median pitch of {characteristics.f0_median:.0f} Hz")
        parts.append(f"and a range of {characteristics.f0_range_semitones:.1f} semitones")
        
        # Breathiness
        if characteristics.breathiness_score > 0.6:
            parts.append("noticeably breathy and airy")
        elif characteristics.breathiness_score > 0.3:
            parts.append("slightly breathy")
        else:
            parts.append("clear and non-breathy")
        
        # Roughness
        if characteristics.roughness_score > 0.6:
            parts.append("with a rough, gritty texture")
        elif characteristics.roughness_score > 0.3:
            parts.append("with slight vocal fry and roughness")
        else:
            parts.append("with a smooth, clean texture")
        
        # Warmth
        if characteristics.warmth_score > 0.6:
            parts.append("warm and rich in low frequencies")
        elif characteristics.warmth_score > 0.3:
            parts.append("moderately warm")
        else:
            parts.append("bright and forward")
        
        # Airiness
        if characteristics.airiness_score > 0.5:
            parts.append("with an airy, open quality")
        
        # HNR detail
        if characteristics.hnr_mean < 10:
            parts.append("low harmonic-to-noise ratio")
        elif characteristics.hnr_mean > 20:
            parts.append("high harmonic-to-noise ratio, very tonal")
        
        # Jitter/Shimmer detail
        if characteristics.jitter_local > 0.02 or characteristics.shimmer_local > 0.05:
            parts.append("natural micro-variations in pitch and amplitude")
        
        prompt_text = ", ".join(parts) + "."
        
        # Confidence based on audio duration and quality
        confidence = min(1.0, characteristics.duration / 10.0) * 0.8 + 0.2
        
        return VoicePrompt(
            prompt_text=prompt_text,
            characteristics=characteristics,
            confidence=confidence
        )


def analyze_voice(audio_path: str, config: Dict[str, Any]) -> VoicePrompt:
    """Convenience function to analyze voice and generate prompt."""
    analyzer = VoiceAnalyzer(config)
    characteristics = analyzer.analyze(audio_path)
    prompt = analyzer.generate_prompt(characteristics)
    return prompt