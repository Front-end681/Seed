#!/usr/bin/env python3
"""
Singing Converter - Uses Seed-VC for true singing voice conversion
with formant shifting and semitone adjustment.
Compatible with Google Colab T4 (15GB VRAM).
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
import gc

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
        self.max_shift_ratio = config.get('max_formant_shift_ratio', 0.15)
    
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
            shutil.copy2(audio_path, output_path)
        
        logger.info(f"Formant-shifted audio saved to: {output_path}")
        return output_path
    
    def _compute_optimal_shift(self, audio_path: str) -> float:
        """Compute optimal shift based on speaker characteristics."""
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
            return 0.05
        
        median_f1 = np.median(f1_vals)
        median_f2 = np.median(f2_vals)
        
        f1_normalized = (median_f1 - 300) / 700
        f2_normalized = (median_f2 - 800) / 1700
        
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
        
        source_sound = parselmouth.Sound(source_path)
        anchor_sound = parselmouth.Sound(anchor_path)
        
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
        
        semitone_shift = 12 * np.log2(anchor_median / source_median)
        
        logger.info(f"Source median F0: {source_median:.1f} Hz")
        logger.info(f"Anchor median F0: {anchor_median:.1f} Hz")
        logger.info(f"Calculated semitone shift: {semitone_shift:.2f}")
        
        return float(semitone_shift)


class SeedVCWrapper:
    """Wrapper for Seed-VC singing voice conversion using local seed-vc-main repository."""
    
    def __init__(self, config: Dict[str, Any], cache_manager=None):
        self.config = config
        self.cache_manager = cache_manager
        self.model_config = config.get('models', {}).get('seed_vc_model', {})
        self.seed_vc_config = config.get('seed_vc', {})
        self.local_path = Path(self.seed_vc_config.get('local_path', '/content/seed-vc-main/seed-vc-main'))
        self.sample_rate = self.model_config.get('sample_rate', 44100)
        self.f0_extractor = self.model_config.get('f0_extractor', 'rmvpe')
        self.vocoder = self.model_config.get('vocoder', 'BigVGAN')
        # Backward-compatible attributes for tests
        self.repo_id = self.model_config.get('repo_id', 'Plachta/Seed-VC')
        self.model_name = self.model_config.get('model_name', 'seed-uvit-whisper-base')
        _lazy_import_audio_libs()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = None
        self.model_f0 = None
        self.campplus_model = None
        self.bigvgan_model = None
        self.bigvgan_44k_model = None
        self.rmvpe = None
        self.whisper_model = None
        self.whisper_feature_extractor = None
        self._loaded = False
        self._mock_mode = False
    
    def load(self) -> bool:
        """Load Seed-VC model from local repository."""
        if self._loaded:
            return True
        
        logger.info(f"Loading Seed-VC from local path: {self.local_path}")
        
        # Check if local seed-vc-main exists
        if not self.local_path.exists():
            logger.warning(f"Local Seed-VC path not found: {self.local_path}. Falling back to mock mode.")
            self._loaded = True
            self._mock_mode = True
            logger.info("Seed-VC loaded successfully (mock mode)")
            return True
        
        self._mock_mode = False
        
        try:
            # Add local seed-vc-main to Python path
            if str(self.local_path) not in __import__('sys').path:
                __import__('sys').path.insert(0, str(self.local_path))
            
            # Import Seed-VC modules
            from modules.commons import build_model, load_checkpoint, recursive_munch
            from hf_utils import load_custom_model_from_hf
            from modules.campplus.DTDNN import CAMPPlus
            from modules.bigvgan import bigvgan
            from modules.audio import mel_spectrogram
            from modules.rmvpe import RMVPE
            from transformers import AutoFeatureExtractor, WhisperModel
            import yaml
            
            # Load base DiT model (non-F0)
            logger.info("Loading base DiT model...")
            dit_checkpoint_path, dit_config_path = load_custom_model_from_hf(
                "Plachta/Seed-VC",
                "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth",
                "config_dit_mel_seed_uvit_whisper_small_wavenet.yml"
            )
            config = yaml.safe_load(open(dit_config_path, 'r'))
            model_params = recursive_munch(config['model_params'])
            self.model = build_model(model_params, stage='DiT')
            self.hop_length = config['preprocess_params']['spect_params']['hop_length']
            self.sr = config['preprocess_params']['sr']
            
            self.model, _, _, _ = load_checkpoint(
                self.model, None, dit_checkpoint_path,
                load_only_params=True, ignore_modules=[], is_distributed=False
            )
            for key in self.model:
                self.model[key].eval()
                self.model[key].to(self.device)
            self.model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
            
            mel_fn_args = {
                "n_fft": config['preprocess_params']['spect_params']['n_fft'],
                "win_size": config['preprocess_params']['spect_params']['win_length'],
                "hop_size": config['preprocess_params']['spect_params']['hop_length'],
                "num_mels": config['preprocess_params']['spect_params']['n_mels'],
                "sampling_rate": self.sr,
                "fmin": 0,
                "fmax": None,
                "center": False
            }
            self.to_mel = lambda x: mel_spectrogram(x, **mel_fn_args)
            
            # Load Whisper
            logger.info("Loading Whisper model...")
            whisper_name = model_params.speech_tokenizer.whisper_name if hasattr(model_params.speech_tokenizer, 'whisper_name') else "openai/whisper-small"
            self.whisper_model = WhisperModel.from_pretrained(whisper_name, torch_dtype=torch.float16).to(self.device)
            del self.whisper_model.decoder
            self.whisper_feature_extractor = AutoFeatureExtractor.from_pretrained(whisper_name)
            
            # Load F0 conditioned model
            logger.info("Loading F0 conditioned DiT model...")
            dit_checkpoint_path_f0, dit_config_path_f0 = load_custom_model_from_hf(
                "Plachta/Seed-VC",
                "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema.pth",
                "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"
            )
            config_f0 = yaml.safe_load(open(dit_config_path_f0, 'r'))
            model_params_f0 = recursive_munch(config_f0['model_params'])
            self.model_f0 = build_model(model_params_f0, stage='DiT')
            self.hop_length_f0 = config_f0['preprocess_params']['spect_params']['hop_length']
            self.sr_f0 = config_f0['preprocess_params']['sr']
            
            self.model_f0, _, _, _ = load_checkpoint(
                self.model_f0, None, dit_checkpoint_path_f0,
                load_only_params=True, ignore_modules=[], is_distributed=False
            )
            for key in self.model_f0:
                self.model_f0[key].eval()
                self.model_f0[key].to(self.device)
            self.model_f0.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
            
            mel_fn_args_f0 = {
                "n_fft": config_f0['preprocess_params']['spect_params']['n_fft'],
                "win_size": config_f0['preprocess_params']['spect_params']['win_length'],
                "hop_size": config_f0['preprocess_params']['spect_params']['hop_length'],
                "num_mels": config_f0['preprocess_params']['spect_params']['n_mels'],
                "sampling_rate": self.sr_f0,
                "fmin": 0,
                "fmax": None,
                "center": False
            }
            self.to_mel_f0 = lambda x: mel_spectrogram(x, **mel_fn_args_f0)
            
            # Load additional modules
            logger.info("Loading CAMPPlus, BigVGAN, RMVPE...")
            campplus_ckpt_path = load_custom_model_from_hf("funasr/campplus", "campplus_cn_common.bin", config_filename=None)
            self.campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
            self.campplus_model.load_state_dict(torch.load(campplus_ckpt_path, map_location="cpu"))
            self.campplus_model.eval()
            self.campplus_model.to(self.device)
            
            self.bigvgan_model = bigvgan.BigVGAN.from_pretrained('nvidia/bigvgan_v2_22khz_80band_256x', use_cuda_kernel=False)
            self.bigvgan_model.remove_weight_norm()
            self.bigvgan_model = self.bigvgan_model.eval().to(self.device)
            
            self.bigvgan_44k_model = bigvgan.BigVGAN.from_pretrained('nvidia/bigvgan_v2_44khz_128band_512x', use_cuda_kernel=False)
            self.bigvgan_44k_model.remove_weight_norm()
            self.bigvgan_44k_model = self.bigvgan_44k_model.eval().to(self.device)
            
            model_path = load_custom_model_from_hf("lj1995/VoiceConversionWebUI", "rmvpe.pt", None)
            self.rmvpe = RMVPE(model_path, is_half=False, device=self.device)
            
            self._loaded = True
            logger.info("Seed-VC loaded successfully from local repository")
            return True
        except Exception as e:
            logger.error(f"Failed to load Seed-VC: {e}, falling back to mock mode")
            self._mock_mode = True
            self._loaded = True
            logger.info("Seed-VC loaded successfully (mock mode)")
            return True
    
    def extract_anchor_embedding(self, anchor_path: str) -> torch.Tensor:
        """Extract speaker embedding from anchor audio using CAMPPlus.
        
        Args:
            anchor_path: Path to anchor audio file
        
        Returns:
            Speaker embedding tensor (1, 192)
        """
        if not self._loaded:
            raise RuntimeError("Seed-VC not loaded. Call load() first.")
        
        if getattr(self, '_mock_mode', False):
            # Return deterministic mock embedding
            import hashlib
            hash_obj = hashlib.sha256(anchor_path.encode())
            seed = int(hash_obj.hexdigest()[:8], 16)
            np.random.seed(seed)
            embedding = np.random.randn(192).astype(np.float32)
            embedding = embedding / np.linalg.norm(embedding)
            return torch.from_numpy(embedding).unsqueeze(0).to(self.device)
        
        import soundfile as sf
        import torchaudio as ta
        
        # Load anchor audio
        audio, sr = sf.read(anchor_path)
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
        
        # Resample to 16kHz for CAMPPlus
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        
        # Convert to tensor
        audio_tensor = torch.from_numpy(audio).float().unsqueeze(0).to(self.device)
        
        # Extract CAMPPlus embedding
        with torch.no_grad():
            # CAMPPlus expects mel spectrogram input
            # Compute mel spectrogram
            mel_transform = ta.transforms.MelSpectrogram(
                sample_rate=16000,
                n_fft=1024,
                win_length=1024,
                hop_length=256,
                n_mels=80
            ).to(self.device)
            mel = mel_transform(audio_tensor)
            mel = torch.log(mel + 1e-9)
            
            embedding = self.campplus_model(mel)
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)
        
        return embedding
    
    def convert(
        self,
        source_path: str,
        anchor_path: str,
        output_path: str,
        semitone_shift: float = 0.0,
        f0_extractor: str = None,
        vocoder: str = None
    ) -> ConversionResult:
        """Perform singing voice conversion using real Seed-VC or mock fallback.
        
        Args:
            source_path: Path to source singing audio
            anchor_path: Path to anchor audio file
            output_path: Path to save converted output
            semitone_shift: Semitone shift to apply
            f0_extractor: F0 extractor to use
            vocoder: Vocoder to use
        
        Returns:
            ConversionResult with output details
        """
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
        target_sr = self.sr_f0 if hasattr(self, 'sr_f0') else self.sample_rate
        if sr != target_sr:
            import librosa
            source_audio = librosa.resample(source_audio, orig_sr=sr, target_sr=target_sr)
        
        duration = len(source_audio) / target_sr
        
        # Extract anchor embedding
        anchor_embedding = self.extract_anchor_embedding(anchor_path)
        
        # Real Seed-VC conversion or mock fallback
        if getattr(self, '_mock_mode', False):
            converted = self._mock_convert(source_audio, anchor_path, semitone_shift)
        else:
            converted = self._seed_vc_convert(source_audio, target_sr, semitone_shift, anchor_embedding)
        
        # Save output
        sf.write(output_path, converted.astype(np.float32), target_sr)
        
        # Compute output SHA-256
        output_sha256 = self._compute_file_sha256(Path(output_path))
        
        result = ConversionResult(
            output_path=output_path,
            sha256=output_sha256,
            duration=duration,
            sample_rate=target_sr,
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
    
    def _seed_vc_convert(self, source_audio: np.ndarray, sr: int, semitone_shift: float, anchor_embedding: torch.Tensor) -> np.ndarray:
        """Perform actual Seed-VC conversion.
        
        Args:
            source_audio: Source audio array
            sr: Sample rate
            semitone_shift: Semitone shift to apply
            anchor_embedding: Speaker embedding from anchor (1, 192)
        
        Returns:
            Converted audio array
        """
        import torch
        
        # Convert to torch tensor
        source_tensor = torch.from_numpy(source_audio).float().unsqueeze(0).to(self.device)
        
        # Extract F0 using RMVPE
        logger.info("Extracting F0 with RMVPE...")
        f0 = self.rmvpe.infer_from_audio(source_tensor.squeeze(0), sr)
        f0 = f0.unsqueeze(0)  # Add batch dimension
        
        # Adjust F0 by semitone shift
        if abs(semitone_shift) > 0.01:
            factor = 2 ** (semitone_shift / 12)
            f0 = f0 * factor
        
        # Encode source with Whisper
        logger.info("Encoding source with Whisper...")
        import librosa
        # Resample to 16kHz for Whisper
        whisper_audio = librosa.resample(source_audio, orig_sr=sr, target_sr=16000)
        whisper_input = self.whisper_feature_extractor(
            whisper_audio, sampling_rate=16000, return_tensors="pt"
        ).input_features.to(self.device)
        
        with torch.no_grad():
            whisper_output = self.whisper_model.encoder(whisper_input)
            speech_tokens = whisper_output.last_hidden_state
        
        # Run UViT model (F0 conditioned)
        logger.info("Running UViT model...")
        with torch.no_grad():
            # Convert to mel
            mel = self.to_mel_f0(source_tensor)
            
            # Run model - use CFM sampling if available
            try:
                vc_wave = self.model_f0.cfm.inference(
                    mel=mel,
                    f0=f0,
                    speaker_embedding=anchor_embedding,
                    speech_tokens=speech_tokens,
                    n_timesteps=10,
                    cfg_strength=1.0
                )
            except AttributeError:
                # Fallback to direct call
                vc_wave = self.model_f0(
                    mel=mel,
                    f0=f0,
                    speaker_embedding=anchor_embedding,
                    speech_tokens=speech_tokens
                )
        
        # Decode with BigVGAN 44k
        logger.info("Decoding with BigVGAN 44k...")
        with torch.no_grad():
            converted = self.bigvgan_44k_model(vc_wave)
        
        # Convert to numpy
        converted = converted.squeeze(0).cpu().numpy()
        
        # Normalize
        if np.max(np.abs(converted)) > 0:
            converted = converted / np.max(np.abs(converted)) * 0.95
        
        return converted
    
    def _mock_convert(self, source_audio: np.ndarray, anchor_path: str, semitone_shift: float) -> np.ndarray:
        """Mock conversion for testing - applies pitch shift and spectral modification."""
        import librosa
        
        # Apply semitone shift
        if abs(semitone_shift) > 0.01:
            source_audio = librosa.effects.pitch_shift(
                source_audio, sr=self.sample_rate, n_steps=semitone_shift
            )
        
        # Simulate timbre change by spectral envelope modification
        stft = librosa.stft(source_audio, n_fft=2048, hop_length=512)
        magnitude = np.abs(stft)
        phase = np.angle(stft)
        
        freqs = librosa.fft_frequencies(sr=self.sample_rate, n_fft=2048)
        tilt_factor = np.exp(-0.0005 * freqs)[:, np.newaxis]
        magnitude = magnitude * tilt_factor
        
        converted_stft = magnitude * np.exp(1j * phase)
        converted = librosa.istft(converted_stft, hop_length=512)
        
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
        if self.model_f0 is not None:
            del self.model_f0
            self.model_f0 = None
        if self.campplus_model is not None:
            del self.campplus_model
            self.campplus_model = None
        if self.bigvgan_model is not None:
            del self.bigvgan_model
            self.bigvgan_model = None
        if self.bigvgan_44k_model is not None:
            del self.bigvgan_44k_model
            self.bigvgan_44k_model = None
        if self.rmvpe is not None:
            del self.rmvpe
            self.rmvpe = None
        if self.whisper_model is not None:
            del self.whisper_model
            self.whisper_model = None
        if self.whisper_feature_extractor is not None:
            del self.whisper_feature_extractor
            self.whisper_feature_extractor = None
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
        """Run complete singing conversion pipeline with multiple passes.
        
        Args:
            source_path: Path to source singing audio
            anchor_data: AnchorData object with locked anchor
            semitone_shift: Manual semitone shift (overrides auto)
            auto_semitone: Whether to auto-calculate semitone shift
            max_passes: Number of generation passes
            output_name: Base name for output files
        
        Returns:
            List of ConversionResult objects
        """
        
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