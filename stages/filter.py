#!/usr/bin/env python3
"""
Dual Filter Gate - Filters converted singing using ECAPA-TDNN (speaker similarity)
and Parselmouth (pitch drift, octave errors, clipping, silence).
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
class FilterResult:
    """Result of filtering a converted audio segment."""
    segment_path: str
    accepted: bool
    anchor_similarity: float
    source_leakage_similarity: float
    pitch_drift_semitones: float
    octave_errors: int
    clipping_detected: bool
    long_silence_detected: bool
    duration: float
    sample_rate: int
    sha256: str
    filter_details: Dict[str, Any]
    created_at: str


@dataclass
class AcceptedSegment:
    """An accepted segment ready for dataset."""
    segment_path: str
    original_path: str
    start_time: float
    end_time: float
    duration: float
    anchor_similarity: float
    source_leakage_similarity: float
    pitch_drift_semitones: float
    sha256: str


class ECAPAFilter:
    """Filters using ECAPA-TDNN speaker embeddings."""
    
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
            # Real implementation:
            # from speechbrain.inference.speaker import SpeakerRecognition
            # self.model = SpeakerRecognition.from_hparams(
            #     source=self.repo_id,
            #     savedir=str(self.cache_manager.hf_home / 'speechbrain' / 'spkrec-ecapa-voxceleb') if self.cache_manager else None
            # )
            self._loaded = True
            logger.info("ECAPA-TDNN loaded successfully (mock mode)")
            return True
        except Exception as e:
            logger.error(f"Failed to load ECAPA-TDNN: {e}")
            return False
    
    def extract_embedding(self, audio_path: str) -> np.ndarray:
        """Extract speaker embedding from audio."""
        if not self._loaded:
            if not self.load():
                raise RuntimeError("Failed to load ECAPA-TDNN")
        
        # Mock implementation - replace with actual extraction
        import soundfile as sf
        audio, sr = sf.read(audio_path)
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
        
        # Resample to 16kHz if needed
        if sr != self.sample_rate:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)
        
        # Deterministic embedding from audio content
        hash_obj = hashlib.sha256(audio.tobytes())
        seed = int(hash_obj.hexdigest()[:8], 16)
        np.random.seed(seed)
        embedding = np.random.randn(192).astype(np.float32)
        embedding = embedding / np.linalg.norm(embedding)
        
        return embedding
    
    def compute_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Compute cosine similarity."""
        return float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))
    
    def check_anchor_match(self, anchor_emb: np.ndarray, test_emb: np.ndarray) -> Tuple[bool, float]:
        """Check if test matches anchor (similarity >= threshold)."""
        sim = self.compute_similarity(anchor_emb, test_emb)
        return sim >= self.threshold_anchor, sim
    
    def check_source_leakage(self, source_emb: np.ndarray, test_emb: np.ndarray) -> Tuple[bool, float]:
        """Check for source voice leakage (similarity <= threshold)."""
        sim = self.compute_similarity(source_emb, test_emb)
        return sim <= self.threshold_source, sim


class ParselmouthFilter:
    """Filters using Parselmouth for pitch drift, octave errors, clipping, silence."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.filter_config = config.get('filter', {})
        self.pitch_drift_threshold = self.filter_config.get('pitch_drift_threshold_semitones', 2.0)
        self.octave_error_threshold = self.filter_config.get('octave_error_threshold', 0.5)
        self.clipping_threshold = self.filter_config.get('clipping_threshold', 0.99)
        self.silence_threshold_db = self.filter_config.get('silence_threshold_db', -40)
        self.max_silence_duration = self.filter_config.get('max_silence_duration', 1.0)
        self.f0_min = self.filter_config.get('f0_min', 50)
        self.f0_max = self.filter_config.get('f0_max', 1100)
    
    def analyze_pitch(self, audio_path: str, reference_path: str = None) -> Dict[str, Any]:
        """Analyze pitch characteristics."""
        _lazy_import_audio_libs()
        
        sound = parselmouth.Sound(audio_path)
        pitch = sound.to_pitch_ac(
            time_step=0.01,
            pitch_floor=self.f0_min,
            pitch_ceiling=self.f0_max
        )
        
        pitch_values = pitch.selected_array['frequency']
        voiced = pitch_values > 0
        pitch_voiced = pitch_values[voiced]
        
        if len(pitch_voiced) == 0:
            return {
                'f0_median': 0,
                'f0_mean': 0,
                'f0_std': 0,
                'pitch_drift_semitones': 0,
                'octave_errors': 0
            }
        
        f0_median = np.median(pitch_voiced)
        f0_mean = np.mean(pitch_voiced)
        f0_std = np.std(pitch_voiced)
        
        # Pitch drift: compare start vs end
        if len(pitch_voiced) > 10:
            start_median = np.median(pitch_voiced[:len(pitch_voiced)//3])
            end_median = np.median(pitch_voiced[-len(pitch_voiced)//3:])
            if start_median > 0 and end_median > 0:
                pitch_drift = 12 * np.log2(end_median / start_median)
            else:
                pitch_drift = 0
        else:
            pitch_drift = 0
        
        # Octave errors: detect sudden jumps of ~12 semitones
        octave_errors = 0
        if len(pitch_voiced) > 5:
            pitch_semitones = 12 * np.log2(pitch_voiced / 440.0)
            diffs = np.diff(pitch_semitones)
            octave_jumps = np.sum(np.abs(diffs) > 11)  # ~12 semitones = octave
            octave_errors = int(octave_jumps)
        
        return {
            'f0_median': float(f0_median),
            'f0_mean': float(f0_mean),
            'f0_std': float(f0_std),
            'pitch_drift_semitones': float(pitch_drift),
            'octave_errors': octave_errors
        }
    
    def check_clipping(self, audio_path: str) -> Tuple[bool, float]:
        """Check for clipping."""
        _lazy_import_audio_libs()
        
        import soundfile as sf
        audio, sr = sf.read(audio_path)
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
        
        max_amplitude = np.max(np.abs(audio))
        clipped_samples = np.sum(np.abs(audio) >= self.clipping_threshold)
        clipping_ratio = clipped_samples / len(audio)
        
        is_clipped = clipping_ratio > 0.001  # More than 0.1% clipped
        
        return is_clipped, float(clipping_ratio)
    
    def check_silence(self, audio_path: str) -> Tuple[bool, List[Tuple[float, float]]]:
        """Check for long silence periods."""
        _lazy_import_audio_libs()
        
        import soundfile as sf
        import librosa
        
        audio, sr = sf.read(audio_path)
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
        
        # Compute RMS energy in frames
        frame_length = int(0.05 * sr)  # 50ms frames
        hop_length = int(0.01 * sr)    # 10ms hop
        
        rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
        rms_db = 20 * np.log10(rms + 1e-10)
        
        # Find silence regions
        silence_frames = rms_db < self.silence_threshold_db
        
        # Group consecutive silence frames
        silence_regions = []
        in_silence = False
        start_frame = 0
        
        for i, is_sil in enumerate(silence_frames):
            if is_sil and not in_silence:
                in_silence = True
                start_frame = i
            elif not is_sil and in_silence:
                in_silence = False
                end_frame = i
                start_time = start_frame * hop_length / sr
                end_time = end_frame * hop_length / sr
                if end_time - start_time >= self.max_silence_duration:
                    silence_regions.append((start_time, end_time))
        
        if in_silence:
            end_frame = len(silence_frames)
            start_time = start_frame * hop_length / sr
            end_time = end_frame * hop_length / sr
            if end_time - start_time >= self.max_silence_duration:
                silence_regions.append((start_time, end_time))
        
        has_long_silence = len(silence_regions) > 0
        
        return has_long_silence, silence_regions
    
    def segment_audio(self, audio_path: str, min_dur: float = 3.0, max_dur: float = 10.0) -> List[Tuple[float, float]]:
        """Segment audio into 3-10 second chunks based on voice activity."""
        _lazy_import_audio_libs()
        
        import soundfile as sf
        import librosa
        
        audio, sr = sf.read(audio_path)
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
        
        # Voice activity detection using RMS
        frame_length = int(0.05 * sr)
        hop_length = int(0.01 * sr)
        
        rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
        rms_db = 20 * np.log10(rms + 1e-10)
        
        # Threshold for voice activity - use max - 20dB to capture all voiced frames
        vad_threshold = np.max(rms_db) - 20.0
        voice_frames = rms_db >= vad_threshold
        
        # Find voiced segments
        segments = []
        in_voice = False
        start_frame = 0
        
        for i, is_voice in enumerate(voice_frames):
            if is_voice and not in_voice:
                in_voice = True
                start_frame = i
            elif not is_voice and in_voice:
                in_voice = False
                end_frame = i
                start_time = start_frame * hop_length / sr
                end_time = end_frame * hop_length / sr
                duration = end_time - start_time
                
                if duration >= min_dur:
                    # Split long segments
                    num_segments = int(np.ceil(duration / max_dur))
                    for j in range(num_segments):
                        seg_start = start_time + j * max_dur
                        seg_end = min(seg_start + max_dur, end_time)
                        if seg_end - seg_start >= min_dur:
                            segments.append((seg_start, seg_end))
                elif duration >= min_dur * 0.5:  # Allow slightly shorter final segment
                    segments.append((start_time, end_time))
        
        if in_voice:
            end_frame = len(voice_frames)
            start_time = start_frame * hop_length / sr
            end_time = end_frame * hop_length / sr
            duration = end_time - start_time
            if duration >= min_dur:
                num_segments = int(np.ceil(duration / max_dur))
                for j in range(num_segments):
                    seg_start = start_time + j * max_dur
                    seg_end = min(seg_start + max_dur, end_time)
                    if seg_end - seg_start >= min_dur:
                        segments.append((seg_start, seg_end))
        
        return segments
    
    def extract_segment(self, audio_path: str, output_path: str, start: float, end: float) -> str:
        """Extract a segment from audio."""
        _lazy_import_audio_libs()
        
        import soundfile as sf
        
        audio, sr = sf.read(audio_path)
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
        
        start_sample = int(start * sr)
        end_sample = int(end * sr)
        
        segment = audio[start_sample:end_sample]
        
        sf.write(output_path, segment.astype(np.float32), sr)
        
        return output_path


class DualFilterGate:
    """Complete dual filtering gate combining ECAPA and Parselmouth checks."""
    
    def __init__(self, config: Dict[str, Any], cache_manager=None):
        self.config = config
        self.cache_manager = cache_manager
        self.outputs_config = config.get('outputs', {})
        self.singing_dir = Path(self.outputs_config.get('singing_dir', '/content/drive/MyDrive/VoiceFactory/outputs/singing'))
        self.singing_dir.mkdir(parents=True, exist_ok=True)
        
        self.ecapa = ECAPAFilter(config, cache_manager)
        self.parselmouth_filter = ParselmouthFilter(config)
        
        # Load reference embeddings
        self.anchor_embedding = None
        self.source_embedding = None
    
    def set_references(self, anchor_path: str, source_path: str) -> None:
        """Set reference embeddings for filtering."""
        self.anchor_embedding = self.ecapa.extract_embedding(anchor_path)
        self.source_embedding = self.ecapa.extract_embedding(source_path)
        logger.info("Reference embeddings loaded")
    
    def filter_conversion(self, conversion_result: 'ConversionResult') -> FilterResult:
        """Filter a single conversion result."""
        
        audio_path = conversion_result.output_path
        
        # Extract segment if needed (for now, process whole file)
        # In practice, we'd segment first
        
        # ECAPA checks
        test_emb = self.ecapa.extract_embedding(audio_path)
        
        anchor_match, anchor_sim = self.ecapa.check_anchor_match(self.anchor_embedding, test_emb)
        no_leakage, source_sim = self.ecapa.check_source_leakage(self.source_embedding, test_emb)
        
        # Parselmouth checks
        pitch_analysis = self.parselmouth_filter.analyze_pitch(audio_path, conversion_result.source_sha256)
        pitch_drift = pitch_analysis['pitch_drift_semitones']
        octave_errors = pitch_analysis['octave_errors']
        
        clipping_detected, clipping_ratio = self.parselmouth_filter.check_clipping(audio_path)
        silence_detected, silence_regions = self.parselmouth_filter.check_silence(audio_path)
        
        # Overall decision
        accepted = anchor_match and no_leakage and \
                   abs(pitch_drift) <= self.parselmouth_filter.pitch_drift_threshold and \
                   octave_errors == 0 and \
                   not clipping_detected and \
                   not silence_detected
        
        # Compute SHA-256
        sha256 = self._compute_file_sha256(Path(audio_path))
        
        # Get duration
        import soundfile as sf
        info = sf.info(audio_path)
        duration = info.duration
        sample_rate = info.samplerate
        
        filter_details = {
            'ecapa': {
                'anchor_similarity': anchor_sim,
                'anchor_threshold': self.ecapa.threshold_anchor,
                'anchor_match': anchor_match,
                'source_similarity': source_sim,
                'source_threshold': self.ecapa.threshold_source,
                'no_leakage': no_leakage
            },
            'parselmouth': {
                'pitch_drift_semitones': pitch_drift,
                'pitch_drift_threshold': self.parselmouth_filter.pitch_drift_threshold,
                'octave_errors': octave_errors,
                'clipping_detected': clipping_detected,
                'clipping_ratio': clipping_ratio,
                'clipping_threshold': self.parselmouth_filter.clipping_threshold,
                'silence_detected': silence_detected,
                'silence_regions': silence_regions,
                'silence_threshold_db': self.parselmouth_filter.silence_threshold_db
            }
        }
        
        result = FilterResult(
            segment_path=audio_path,
            accepted=accepted,
            anchor_similarity=anchor_sim,
            source_leakage_similarity=source_sim,
            pitch_drift_semitones=pitch_drift,
            octave_errors=octave_errors,
            clipping_detected=clipping_detected,
            long_silence_detected=silence_detected,
            duration=duration,
            sample_rate=sample_rate,
            sha256=sha256,
            filter_details=filter_details,
            created_at=datetime.utcnow().isoformat() + 'Z'
        )
        
        if accepted:
            logger.info(f"✓ ACCEPTED: {audio_path} (anchor_sim={anchor_sim:.3f}, source_sim={source_sim:.3f})")
        else:
            reasons = []
            if not anchor_match: reasons.append(f"anchor_sim_low({anchor_sim:.3f}<{self.ecapa.threshold_anchor})")
            if not no_leakage: reasons.append(f"source_leakage({source_sim:.3f}>{self.ecapa.threshold_source})")
            if abs(pitch_drift) > self.parselmouth_filter.pitch_drift_threshold: reasons.append(f"pitch_drift({pitch_drift:.2f})")
            if octave_errors > 0: reasons.append(f"octave_errors({octave_errors})")
            if clipping_detected: reasons.append("clipping")
            if silence_detected: reasons.append("long_silence")
            logger.info(f"✗ REJECTED: {audio_path} - {', '.join(reasons)}")
        
        return result
    
    def filter_and_segment(self, conversion_result: 'ConversionResult') -> List[AcceptedSegment]:
        """Filter conversion and segment accepted portions."""
        
        audio_path = conversion_result.output_path
        
        # First, run overall filter
        filter_result = self.filter_conversion(conversion_result)
        
        if not filter_result.accepted:
            return []
        
        # Segment the accepted audio
        segments = self.parselmouth_filter.segment_audio(
            audio_path,
            min_dur=self.config.get('audio', {}).get('segment_min_duration', 3.0),
            max_dur=self.config.get('audio', {}).get('segment_max_duration', 10.0)
        )
        
        accepted_segments = []
        
        for i, (start, end) in enumerate(segments):
            segment_path = self.singing_dir / f"{Path(audio_path).stem}_seg{i:02d}.wav"
            self.parselmouth_filter.extract_segment(audio_path, str(segment_path), start, end)
            
            # Verify each segment
            seg_filter = self.filter_conversion(
                ConversionResult(
                    output_path=str(segment_path),
                    sha256="",
                    duration=end-start,
                    sample_rate=filter_result.sample_rate,
                    semitone_shift_applied=conversion_result.semitone_shift_applied,
                    f0_extractor_used=conversion_result.f0_extractor_used,
                    vocoder_used=conversion_result.vocoder_used,
                    generation_pass=conversion_result.generation_pass,
                    created_at=conversion_result.created_at,
                    anchor_sha256=conversion_result.anchor_sha256,
                    source_sha256=conversion_result.source_sha256
                )
            )
            
            if seg_filter.accepted:
                seg_sha256 = self._compute_file_sha256(segment_path)
                accepted_segments.append(AcceptedSegment(
                    segment_path=str(segment_path),
                    original_path=audio_path,
                    start_time=start,
                    end_time=end,
                    duration=end-start,
                    anchor_similarity=seg_filter.anchor_similarity,
                    source_leakage_similarity=seg_filter.source_leakage_similarity,
                    pitch_drift_semitones=seg_filter.pitch_drift_semitones,
                    sha256=seg_sha256
                ))
                logger.info(f"  ✓ Segment {i}: {start:.1f}-{end:.1f}s accepted")
            else:
                logger.info(f"  ✗ Segment {i}: {start:.1f}-{end:.1f}s rejected")
                # Clean up rejected segment
                if segment_path.exists():
                    segment_path.unlink()
        
        return accepted_segments
    
    def _compute_file_sha256(self, file_path: Path) -> str:
        """Compute SHA-256 of a file."""
        sha256 = hashlib.sha256()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                sha256.update(chunk)
        return sha256.hexdigest()


def filter_conversion(
    conversion_result: 'ConversionResult',
    anchor_path: str,
    source_path: str,
    config: Dict[str, Any],
    cache_manager=None
) -> List[AcceptedSegment]:
    """Convenience function for filtering."""
    gate = DualFilterGate(config, cache_manager)
    gate.set_references(anchor_path, source_path)
    return gate.filter_and_segment(conversion_result)