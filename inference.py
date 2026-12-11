import os

import numpy as np

os.environ.setdefault('HF_HUB_CACHE', './checkpoints/hf_cache')
import shutil
import warnings
import argparse
import torch
import yaml

warnings.simplefilter('ignore')

# Performance optimizations
if torch.cuda.is_available():
    torch.set_float32_matmul_precision('high')
    # Enable TF32 for Ampere+ GPUs
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

# load packages
import random

from modules.commons import *
import time

import torchaudio
import librosa
import soundfile as sf
from scipy.signal import butter, sosfiltfilt
from modules.commons import str2bool

try:
    from modules.commons import safe_torch_load, compute_shifted_f0, smooth_f0_octave_guard
except ImportError:
    import math as _math

    def safe_torch_load(path, map_location="cpu"):
        try:
            return torch.load(path, map_location=map_location, weights_only=False)
        except TypeError:
            return torch.load(path, map_location=map_location)

    def compute_shifted_f0(F0_ori, F0_alt, auto_f0_adjust=False, pitch_shift=0):
        voiced_F0_ori = F0_ori[F0_ori > 1]
        voiced_F0_alt = F0_alt[F0_alt > 1]
        log_f0_alt = torch.log(F0_alt + 1e-5)
        shifted_log_f0_alt = log_f0_alt.clone()
        if auto_f0_adjust and voiced_F0_ori.numel() > 0 and voiced_F0_alt.numel() > 0:
            diff = torch.median(torch.log(voiced_F0_ori + 1e-5)) - torch.median(torch.log(voiced_F0_alt + 1e-5))
            semitones_auto = float(diff / _math.log(2) * 12)
            clamped_semi = max(-12.0, min(12.0, semitones_auto))
            diff = diff * (clamped_semi / semitones_auto) if abs(semitones_auto) > 1e-4 else diff
            print(f"[F0] Auto F0 shift applied: {clamped_semi:+.1f} semitones (raw {semitones_auto:+.1f})")
            shifted_log_f0_alt[F0_alt > 1] = log_f0_alt[F0_alt > 1] + diff
        shifted_f0_alt = torch.exp(shifted_log_f0_alt)
        if pitch_shift != 0:
            shifted_f0_alt[F0_alt > 1] = shifted_f0_alt[F0_alt > 1] * (2 ** (pitch_shift / 12))
        return shifted_f0_alt

    def smooth_f0_octave_guard(f0_tensor, max_jump_octaves=0.7, median_window=5):
        """
        Improved F0 smoothing with median filtering and octave guard.
        
        Args:
            f0_tensor: F0 tensor to smooth
            max_jump_octaves: Maximum allowed octave jump between adjacent frames
            median_window: Window size for median filtering (odd number)
        
        Returns:
            Smoothed F0 tensor
        """
        if f0_tensor is None or f0_tensor.numel() < 3:
            return f0_tensor
        
        out = f0_tensor.clone()
        flat = out.view(-1)
        voiced = flat > 1.0
        
        if int(voiced.sum()) < 3:
            return out
        
        # Step 1: Median filtering to remove outliers
        if median_window > 1 and median_window % 2 == 1:
            log2_f0 = torch.where(voiced, torch.log2(flat.clamp(min=1.0)), torch.zeros_like(flat))
            # Apply median filter only on voiced regions
            voiced_indices = torch.where(voiced)[0]
            if len(voiced_indices) >= median_window:
                half_window = median_window // 2
                for idx in voiced_indices[half_window:-half_window]:
                    window_start = idx - half_window
                    window_end = idx + half_window + 1
                    window_voiced = voiced[window_start:window_end]
                    if window_voiced.all():  # All frames in window are voiced
                        window_log2 = log2_f0[window_start:window_end]
                        median_val = torch.median(window_log2)
                        # Only apply if not too far from original
                        if abs(log2_f0[idx] - median_val) < max_jump_octaves:
                            log2_f0[idx] = median_val
                flat[voiced] = 2.0 ** log2_f0[voiced]
        
        # Step 2: Octave guard - prevent sudden octave jumps
        log2_f0 = torch.where(voiced, torch.log2(flat.clamp(min=1.0)), torch.zeros_like(flat))
        for i in range(1, len(flat) - 1):
            if voiced[i] and voiced[i - 1] and voiced[i + 1]:
                left, mid, right = log2_f0[i - 1], log2_f0[i], log2_f0[i + 1]
                # Check if neighbors are stable (small difference)
                if abs(left - right) < 0.4:
                    expected = 0.5 * (left + right)
                    if abs(mid - expected) > max_jump_octaves:
                        flat[i] = 2.0 ** expected
        
        # Step 3: Light smoothing pass (3-point moving average on log2 scale)
        log2_f0 = torch.where(voiced, torch.log2(flat.clamp(min=1.0)), torch.zeros_like(flat))
        smoothed_log2 = log2_f0.clone()
        for i in range(1, len(flat) - 1):
            if voiced[i] and voiced[i - 1] and voiced[i + 1]:
                smoothed_log2[i] = (log2_f0[i - 1] + log2_f0[i] + log2_f0[i + 1]) / 3.0
        flat[voiced] = 2.0 ** smoothed_log2[voiced]
        
        return out

from hf_utils import load_custom_model_from_hf


# Load model and configuration
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

fp16 = False
_TONE_COLOR_CONVERTER = None


def get_tone_color_converter():
    """Lazy-load OpenVoiceV2 ToneColorConverter to strip source timbre before Whisper."""
    global _TONE_COLOR_CONVERTER
    if _TONE_COLOR_CONVERTER is None:
        from modules.openvoice.api import ToneColorConverter

        ckpt_converter, config_converter = load_custom_model_from_hf(
            "myshell-ai/OpenVoiceV2", "converter/checkpoint.pth", "converter/config.json"
        )
        tcc = ToneColorConverter(config_converter, device=str(device))
        tcc.load_ckpt(ckpt_converter)
        tcc.model.eval()
        _TONE_COLOR_CONVERTER = tcc
    return _TONE_COLOR_CONVERTER
def load_models(args):
    global fp16
    fp16 = args.fp16
    if not args.f0_condition:
        if args.checkpoint is None:
            dit_checkpoint_path, dit_config_path = load_custom_model_from_hf("Plachta/Seed-VC",
                                                                            "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth",
                                                                            "config_dit_mel_seed_uvit_whisper_small_wavenet.yml")
        else:
            dit_checkpoint_path = args.checkpoint
            dit_config_path = args.config
        f0_fn = None
    else:
        if args.checkpoint is None:
            dit_checkpoint_path, dit_config_path = load_custom_model_from_hf("Plachta/Seed-VC",
                                                                             "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema.pth",
                                                                             "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml")
        else:
            dit_checkpoint_path = args.checkpoint
            dit_config_path = args.config
        # f0 extractor
        from modules.rmvpe import RMVPE

        model_path = load_custom_model_from_hf("lj1995/VoiceConversionWebUI", "rmvpe.pt", None)
        f0_extractor = RMVPE(model_path, is_half=False, device=device)
        f0_fn = f0_extractor.infer_from_audio

    config = yaml.safe_load(open(dit_config_path, "r"))
    model_params = recursive_munch(config["model_params"])
    model_params.dit_type = 'DiT'
    model = build_model(model_params, stage="DiT")
    hop_length = config["preprocess_params"]["spect_params"]["hop_length"]
    sr = config["preprocess_params"]["sr"]

    # Load checkpoints
    model, _, _, _ = load_checkpoint(
        model,
        None,
        dit_checkpoint_path,
        load_only_params=True,
        ignore_modules=[],
        is_distributed=False,
    )
    for key in model:
        model[key].eval()
        model[key].to(device)
    
    # Enable KV-Cache for faster autoregressive inference
    model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192, use_kv_cache=True)
    
    # Compile the DiT estimator for 20-40% faster inference (requires PyTorch 2.0+)
    if torch.cuda.is_available() and hasattr(torch, 'compile'):
        try:
            model.cfm.estimator = torch.compile(model.cfm.estimator, mode="max-autotune", fullgraph=False)
            print("[Performance] DiT estimator compiled with torch.compile (max-autotune)")
        except Exception as e:
            print(f"[Performance] torch.compile failed, falling back to eager mode: {e}")

    # Load additional modules
    from modules.campplus.DTDNN import CAMPPlus

    campplus_ckpt_path = load_custom_model_from_hf(
        "funasr/campplus", "campplus_cn_common.bin", config_filename=None
    )
    campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
    campplus_model.load_state_dict(safe_torch_load(campplus_ckpt_path, map_location="cpu"))
    campplus_model.eval()
    campplus_model.to(device)

    vocoder_type = model_params.vocoder.type

    if vocoder_type == 'bigvgan':
        from modules.bigvgan import bigvgan
        bigvgan_name = model_params.vocoder.name
        # Use CUDA kernels for 2-3x faster vocoder inference
        bigvgan_model = bigvgan.BigVGAN.from_pretrained(bigvgan_name, use_cuda_kernel=True)
        # remove weight norm in the model and set to eval mode
        bigvgan_model.remove_weight_norm()
        bigvgan_model = bigvgan_model.eval().to(device)
        vocoder_fn = bigvgan_model
    elif vocoder_type == 'hifigan':
        from modules.hifigan.generator import HiFTGenerator
        from modules.hifigan.f0_predictor import ConvRNNF0Predictor
        hift_config = yaml.safe_load(open('configs/hifigan.yml', 'r'))
        hift_gen = HiFTGenerator(**hift_config['hift'], f0_predictor=ConvRNNF0Predictor(**hift_config['f0_predictor']))
        hift_path = load_custom_model_from_hf("FunAudioLLM/CosyVoice-300M", 'hift.pt', None)
        hift_gen.load_state_dict(safe_torch_load(hift_path, map_location='cpu'))
        hift_gen.eval()
        hift_gen.to(device)
        vocoder_fn = hift_gen
    elif vocoder_type == "vocos":
        vocos_config = yaml.safe_load(open(model_params.vocoder.vocos.config, 'r'))
        vocos_path = model_params.vocoder.vocos.path
        vocos_model_params = recursive_munch(vocos_config['model_params'])
        vocos = build_model(vocos_model_params, stage='mel_vocos')
        vocos_checkpoint_path = vocos_path
        vocos, _, _, _ = load_checkpoint(vocos, None, vocos_checkpoint_path,
                                         load_only_params=True, ignore_modules=[], is_distributed=False)
        _ = [vocos[key].eval().to(device) for key in vocos]
        _ = [vocos[key].to(device) for key in vocos]
        total_params = sum(sum(p.numel() for p in vocos[key].parameters() if p.requires_grad) for key in vocos.keys())
        print(f"Vocoder model total parameters: {total_params / 1_000_000:.2f}M")
        vocoder_fn = vocos.decoder
    else:
        raise ValueError(f"Unknown vocoder type: {vocoder_type}")

    speech_tokenizer_type = model_params.speech_tokenizer.type
    if speech_tokenizer_type == 'whisper':
        # whisper
        from transformers import AutoFeatureExtractor, WhisperModel
        whisper_name = model_params.speech_tokenizer.name
        whisper_model = WhisperModel.from_pretrained(whisper_name, torch_dtype=torch.float16).to(device)
        del whisper_model.decoder
        whisper_feature_extractor = AutoFeatureExtractor.from_pretrained(whisper_name)

        def semantic_fn(waves_16k):
            ori_inputs = whisper_feature_extractor([waves_16k.squeeze(0).cpu().numpy()],
                                                   return_tensors="pt",
                                                   return_attention_mask=True)
            ori_input_features = whisper_model._mask_input_features(
                ori_inputs.input_features, attention_mask=ori_inputs.attention_mask).to(device)
            with torch.no_grad():
                ori_outputs = whisper_model.encoder(
                    ori_input_features.to(whisper_model.encoder.dtype),
                    head_mask=None,
                    output_attentions=False,
                    output_hidden_states=False,
                    return_dict=True,
                )
            S_ori = ori_outputs.last_hidden_state.to(torch.float32)
            S_ori = S_ori[:, :waves_16k.size(-1) // 320 + 1]
            return S_ori
    elif speech_tokenizer_type == 'cnhubert':
        from transformers import (
            Wav2Vec2FeatureExtractor,
            HubertModel,
        )
        hubert_model_name = config['model_params']['speech_tokenizer']['name']
        hubert_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(hubert_model_name)
        hubert_model = HubertModel.from_pretrained(hubert_model_name)
        hubert_model = hubert_model.to(device)
        hubert_model = hubert_model.eval()
        hubert_model = hubert_model.half()

        def semantic_fn(waves_16k):
            ori_waves_16k_input_list = [
                waves_16k[bib].cpu().numpy()
                for bib in range(len(waves_16k))
            ]
            ori_inputs = hubert_feature_extractor(ori_waves_16k_input_list,
                                                  return_tensors="pt",
                                                  return_attention_mask=True,
                                                  padding=True,
                                                  sampling_rate=16000).to(device)
            with torch.no_grad():
                ori_outputs = hubert_model(
                    ori_inputs.input_values.half(),
                )
            S_ori = ori_outputs.last_hidden_state.float()
            return S_ori
    elif speech_tokenizer_type == 'xlsr':
        from transformers import (
            Wav2Vec2FeatureExtractor,
            Wav2Vec2Model,
        )
        model_name = config['model_params']['speech_tokenizer']['name']
        output_layer = config['model_params']['speech_tokenizer']['output_layer']
        wav2vec_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
        wav2vec_model = Wav2Vec2Model.from_pretrained(model_name)
        wav2vec_model.encoder.layers = wav2vec_model.encoder.layers[:output_layer]
        wav2vec_model = wav2vec_model.to(device)
        wav2vec_model = wav2vec_model.eval()
        wav2vec_model = wav2vec_model.half()

        def semantic_fn(waves_16k):
            ori_waves_16k_input_list = [
                waves_16k[bib].cpu().numpy()
                for bib in range(len(waves_16k))
            ]
            ori_inputs = wav2vec_feature_extractor(ori_waves_16k_input_list,
                                                   return_tensors="pt",
                                                   return_attention_mask=True,
                                                   padding=True,
                                                   sampling_rate=16000).to(device)
            with torch.no_grad():
                ori_outputs = wav2vec_model(
                    ori_inputs.input_values.half(),
                )
            S_ori = ori_outputs.last_hidden_state.float()
            return S_ori
    else:
        raise ValueError(f"Unknown speech tokenizer type: {speech_tokenizer_type}")
    # Generate mel spectrograms
    mel_fn_args = {
        "n_fft": config['preprocess_params']['spect_params']['n_fft'],
        "win_size": config['preprocess_params']['spect_params']['win_length'],
        "hop_size": config['preprocess_params']['spect_params']['hop_length'],
        "num_mels": config['preprocess_params']['spect_params']['n_mels'],
        "sampling_rate": sr,
        "fmin": config['preprocess_params']['spect_params'].get('fmin', 0),
        "fmax": None if config['preprocess_params']['spect_params'].get('fmax', "None") == "None" else 8000,
        "center": False
    }
    from modules.audio import mel_spectrogram

    to_mel = lambda x: mel_spectrogram(x, **mel_fn_args)

    return (
        model,
        semantic_fn,
        f0_fn,
        vocoder_fn,
        campplus_model,
        to_mel,
        mel_fn_args,
    )

def adjust_f0_semitones(f0_sequence, n_semitones):
    factor = 2 ** (n_semitones / 12)
    return f0_sequence * factor

def crossfade(chunk1, chunk2, overlap, window_type: str = "tukey"):
    """
    Crossfade between two audio chunks with improved window functions.
    
    Args:
        chunk1: Previous audio chunk (ending portion)
        chunk2: Next audio chunk (starting portion) - modified in place
        overlap: Number of samples to crossfade
        window_type: Window function type - "tukey" (default), "cosine", "hann"
    
    Returns:
        Modified chunk2 with crossfade applied
    """
    if window_type == "tukey":
        # Tukey window (tapered cosine) - better spectral properties, less phase distortion
        from scipy.signal.windows import tukey
        window = tukey(2 * overlap, alpha=0.5)
        fade_out = window[:overlap]
        fade_in = window[overlap:]
    elif window_type == "hann":
        # Hann window - good for general purpose
        window = np.hanning(2 * overlap)
        fade_out = window[:overlap]
        fade_in = window[overlap:]
    else:
        # Original cosine^2 window
        fade_out = np.cos(np.linspace(0, np.pi / 2, overlap)) ** 2
        fade_in = np.cos(np.linspace(np.pi / 2, 0, overlap)) ** 2
    
    if len(chunk2) < overlap:
        chunk2[:overlap] = chunk2[:overlap] * fade_in[:len(chunk2)] + (chunk1[-overlap:] * fade_out)[:len(chunk2)]
    else:
        chunk2[:overlap] = chunk2[:overlap] * fade_in + chunk1[-overlap:] * fade_out
    return chunk2

def clean_vocal_array(wave, sr, highpass_hz=0.0, target_peak=0.85):
    """Remove DC offset (optional sub-rumble filter) and gently level-guard without thinning bass."""
    wave = np.asarray(wave, dtype=np.float32)
    if len(wave) == 0:
        return wave
    wave = wave - float(np.mean(wave))
    if highpass_hz and highpass_hz > 0 and len(wave) > int(sr * 0.1):
        sos = butter(4, highpass_hz, btype="highpass", fs=sr, output="sos")
        wave = sosfiltfilt(sos, wave).astype(np.float32)
    peak = float(np.max(np.abs(wave)))
    if peak > 0.95:
        wave = wave * (0.90 / peak)
    elif 1e-4 < peak < 0.25:
        wave = wave * min(0.65 / peak, 4.0)
    return np.clip(wave, -0.95, 0.95).astype(np.float32)


def _extract_ref_arrays(target_path, sr, max_ref_sec=12.0):
    """Load and edge-trim a reference clip while keeping natural pauses and chest resonance."""
    ref_audio = librosa.load(target_path, sr=sr)[0].astype(np.float32)
    ref_trimmed, _ = librosa.effects.trim(ref_audio, top_db=30)
    if len(ref_trimmed) > int(sr * 0.5):
        ref_audio = ref_trimmed
    ref_audio = ref_audio - float(np.mean(ref_audio))
    ref_peak = float(np.max(np.abs(ref_audio))) if len(ref_audio) > 0 else 0.0
    if ref_peak > 1e-4:
        ref_audio = ref_audio * (0.7 / ref_peak)

    max_samples = int(sr * max_ref_sec)
    return torch.tensor(ref_audio[:max_samples]).unsqueeze(0).float().to(device)


def _pick_loudest_window(wave_tensor, sr, window_sec):
    """Select the highest-RMS continuous window of length window_sec."""
    win_len = int(sr * window_sec)
    if wave_tensor.size(-1) <= win_len or win_len <= 0:
        return wave_tensor
    arr = wave_tensor[0].detach().cpu().numpy()
    step = max(1, int(sr * 0.25))
    best_start, best_rms = 0, -1.0
    for pos in range(0, len(arr) - win_len + 1, step):
        rms = float(np.sqrt(np.mean(arr[pos : pos + win_len] ** 2)))
        if rms > best_rms:
            best_rms = rms
            best_start = pos
    return wave_tensor[:, best_start : best_start + win_len]


@torch.inference_mode()
def prepare_target_features(
    target_path,
    models_bundle,
    f0_condition,
    max_ref_sec=12.0,
    max_prompt_sec=5.0,
    blend_target_path=None,
    blend_ratio=0.0,
    style_override=None,
    target_array=None,
    anti_leak=False,
):
    """Extract full-clip CAMPPlus style2 and a compact acoustic mel2 prompt for singing."""
    _, semantic_fn, f0_fn, _, campplus_model, mel_fn, mel_fn_args = models_bundle
    sr = mel_fn_args['sampling_rate']
    if target_array is not None:
        cleaned = clean_vocal_array(target_array, sr=sr, highpass_hz=0.0, target_peak=0.70)
        ref_audio = torch.tensor(cleaned[: int(sr * max_ref_sec)]).unsqueeze(0).float().to(device)
    else:
        ref_audio = _extract_ref_arrays(target_path, sr=sr, max_ref_sec=max_ref_sec)

    ori_waves_16k = torchaudio.functional.resample(ref_audio, sr, 16000)

    # Keep full clip for speaker identity (style2), but use compact prompt mel2 for TTS-to-singing flexibility
    if f0_condition and target_array is None and max_prompt_sec and max_prompt_sec > 0:
        prompt_audio = _pick_loudest_window(ref_audio, sr, max_prompt_sec)
        prompt_waves_16k = torchaudio.functional.resample(prompt_audio, sr, 16000)
    else:
        prompt_audio = ref_audio
        prompt_waves_16k = ori_waves_16k

    S_ori = semantic_fn(prompt_waves_16k)
    mel2 = mel_fn(prompt_audio.to(device).float())
    target2_lengths = torch.LongTensor([mel2.size(2)]).to(mel2.device)

    tgt_se = None
    if anti_leak:
        tcc = get_tone_color_converter()
        tcc_sr = tcc.hps.data.sampling_rate
        ref_22k = torchaudio.functional.resample(ref_audio, sr, tcc_sr)
        tgt_se = tcc.extract_se(ref_22k, torch.LongTensor([ref_22k.size(-1)]).to(device))

    if style_override is not None:
        style2 = style_override
    else:
        feat2 = torchaudio.compliance.kaldi.fbank(
            ori_waves_16k, num_mel_bins=80, dither=0, sample_frequency=16000
        )
        feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
        style2 = campplus_model(feat2.unsqueeze(0))

        if blend_target_path and float(blend_ratio) > 0.0:
            r = max(0.0, min(1.0, float(blend_ratio)))
            ref2 = _extract_ref_arrays(blend_target_path, sr=sr, max_ref_sec=max_ref_sec)
            ori2_16k = torchaudio.functional.resample(ref2, sr, 16000)
            feat_b = torchaudio.compliance.kaldi.fbank(
                ori2_16k, num_mel_bins=80, dither=0, sample_frequency=16000
            )
            feat_b = feat_b - feat_b.mean(dim=0, keepdim=True)
            style_b = campplus_model(feat_b.unsqueeze(0))
            norm_a = torch.nn.functional.normalize(style2, dim=-1)
            norm_b = torch.nn.functional.normalize(style_b, dim=-1)
            blended = torch.nn.functional.normalize((1.0 - r) * norm_a + r * norm_b, dim=-1)
            style2 = blended * style2.norm(dim=-1, keepdim=True)

            if anti_leak and tgt_se is not None:
                ref2_22k = torchaudio.functional.resample(ref2, sr, tcc.hps.data.sampling_rate)
                tgt_se_b = tcc.extract_se(ref2_22k, torch.LongTensor([ref2_22k.size(-1)]).to(device))
                tgt_se = (1.0 - r) * tgt_se + r * tgt_se_b

    if f0_condition:
        F0_ori = torch.from_numpy(f0_fn(prompt_waves_16k[0], thred=0.03)).to(device)[None]
        F0_ori = smooth_f0_octave_guard(F0_ori)
    else:
        F0_ori = None

    return {
        "S_ori": S_ori,
        "mel2": mel2,
        "target2_lengths": target2_lengths,
        "style2": style2,
        "F0_ori": F0_ori,
        "tgt_se": tgt_se,
    }


@torch.inference_mode()
def convert_audio(
    source_path,
    target_path,
    models_bundle,
    output_path=None,
    diffusion_steps=45,
    length_adjust=1.0,
    inference_cfg_rate=0.65,
    f0_condition=False,
    auto_f0_adjust=False,
    semi_tone_shift=0,
    target_features=None,
    source_audio_array=None,
    anti_leak=False,
    anti_leak_tau=0.30,
    clean_source=True,
    melody_f0=None,
):
    """Convert a single source audio file (or preloaded array) to the target voice timbre.

    Args:
        melody_f0: Optional external melody curve (Hz per frame). If provided and
            f0_condition is True, this curve is used as the target F0 instead of
            extracting F0 from the source audio. Leave None to auto-extract from source.
    """
    model, semantic_fn, f0_fn, vocoder_fn, _, mel_fn, mel_fn_args = models_bundle
    sr = mel_fn_args['sampling_rate']
    if target_features is None:
        target_features = prepare_target_features(
            target_path, models_bundle, f0_condition, anti_leak=anti_leak
        )

    S_ori = target_features["S_ori"]
    mel2 = target_features["mel2"]
    target2_lengths = target_features["target2_lengths"]
    style2 = target_features["style2"]
    F0_ori = target_features["F0_ori"]
    tgt_se = target_features.get("tgt_se")

    if source_audio_array is not None:
        source_audio = np.asarray(source_audio_array, dtype=np.float32)
        if clean_source:
            source_audio = clean_vocal_array(source_audio, sr=sr, highpass_hz=0.0, target_peak=0.85)
    else:
        source_audio = librosa.load(source_path, sr=sr)[0]
        if clean_source:
            source_audio = clean_vocal_array(source_audio, sr=sr, highpass_hz=0.0, target_peak=0.85)
    sr = 22050 if not f0_condition else 44100
    hop_length = 256 if not f0_condition else 512
    max_context_window = sr // hop_length * 30
    overlap_frame_len = 24
    overlap_wave_len = overlap_frame_len * hop_length

    source_audio = torch.tensor(source_audio).unsqueeze(0).float().to(device)
    time_vc_start = time.time()
    converted_waves_16k = torchaudio.functional.resample(source_audio, sr, 16000)

    # Strip source speaker timbre using OpenVoice before Whisper while keeping original F0 intact
    semantic_waves_16k = converted_waves_16k
    if anti_leak and tgt_se is not None:
        tcc = get_tone_color_converter()
        tcc_sr = tcc.hps.data.sampling_rate
        src_22k = torchaudio.functional.resample(source_audio, sr, tcc_sr)
        src_len = torch.LongTensor([src_22k.size(-1)]).to(device)
        src_se = tcc.extract_se(src_22k, src_len)
        neutral_22k = tcc.convert(src_22k, src_len, src_se, tgt_se, tau=float(anti_leak_tau))
        if neutral_22k.ndim == 3:
            neutral_22k = neutral_22k.squeeze(1)
        elif neutral_22k.ndim == 1:
            neutral_22k = neutral_22k.unsqueeze(0)
        semantic_waves_16k = torchaudio.functional.resample(neutral_22k.float(), tcc_sr, 16000)
        # Match length to converted_waves_16k so Whisper frame alignment matches F0 exactly
        target_16k_len = converted_waves_16k.size(-1)
        if semantic_waves_16k.size(-1) > target_16k_len:
            semantic_waves_16k = semantic_waves_16k[:, :target_16k_len]
        elif semantic_waves_16k.size(-1) < target_16k_len:
            semantic_waves_16k = torch.nn.functional.pad(
                semantic_waves_16k, (0, target_16k_len - semantic_waves_16k.size(-1))
            )

    if semantic_waves_16k.size(-1) <= 16000 * 30:
        S_alt = semantic_fn(semantic_waves_16k)
    else:
        overlapping_time = 5
        S_alt_list = []
        buffer = None
        traversed_time = 0
        while traversed_time < semantic_waves_16k.size(-1):
            if buffer is None:
                chunk = semantic_waves_16k[:, traversed_time:traversed_time + 16000 * 30]
            else:
                chunk = torch.cat(
                    [buffer, semantic_waves_16k[:, traversed_time:traversed_time + 16000 * (30 - overlapping_time)]],
                    dim=-1)
            S_alt = semantic_fn(chunk)
            if traversed_time == 0:
                S_alt_list.append(S_alt)
            else:
                S_alt_list.append(S_alt[:, 50 * overlapping_time:])
            buffer = chunk[:, -16000 * overlapping_time:]
            traversed_time += 30 * 16000 if traversed_time == 0 else chunk.size(-1) - 16000 * overlapping_time
        S_alt = torch.cat(S_alt_list, dim=1)

    mel = mel_fn(source_audio.to(device).float())
    target_lengths = torch.LongTensor([int(mel.size(2) * length_adjust)]).to(mel.device)

    if f0_condition:
        if melody_f0 is not None:
            # Use provided external melody curve as target F0 (no source extraction)
            if isinstance(melody_f0, np.ndarray):
                F0_alt = melody_f0.astype(np.float32)
            else:
                F0_alt = np.asarray(melody_f0, dtype=np.float32)
            F0_alt = smooth_f0_octave_guard(torch.from_numpy(F0_alt).to(device)[None])
        else:
            F0_alt = f0_fn(converted_waves_16k[0], thred=0.03)
            F0_alt = smooth_f0_octave_guard(torch.from_numpy(F0_alt).to(device)[None])
        shifted_f0_alt = compute_shifted_f0(
            F0_ori, F0_alt, auto_f0_adjust=auto_f0_adjust, pitch_shift=semi_tone_shift
        )
    else:
        shifted_f0_alt = None

    cond, _, _, _, _ = model.length_regulator(
        S_alt, ylens=target_lengths, n_quantizers=3, f0=shifted_f0_alt
    )
    prompt_condition, _, _, _, _ = model.length_regulator(
        S_ori, ylens=target2_lengths, n_quantizers=3, f0=F0_ori
    )

    max_source_window = max_context_window - mel2.size(2)
    processed_frames = 0
    generated_wave_chunks = []
    while processed_frames < cond.size(1):
        chunk_cond = cond[:, processed_frames:processed_frames + max_source_window]
        is_last_chunk = processed_frames + max_source_window >= cond.size(1)
        cat_condition = torch.cat([prompt_condition, chunk_cond], dim=1)
        with torch.autocast(device_type=device.type, dtype=torch.float16 if fp16 else torch.float32):
            vc_target = model.cfm.inference(
                cat_condition,
                torch.LongTensor([cat_condition.size(1)]).to(mel2.device),
                mel2,
                style2,
                None,
                diffusion_steps,
                inference_cfg_rate=inference_cfg_rate,
            )
            vc_target = vc_target[:, :, mel2.size(-1):]
        vc_wave = vocoder_fn(vc_target.float()).squeeze()
        vc_wave = vc_wave[None, :]
        if processed_frames == 0:
            if is_last_chunk:
                generated_wave_chunks.append(vc_wave[0].cpu().numpy())
                break
            generated_wave_chunks.append(vc_wave[0, :-overlap_wave_len].cpu().numpy())
            previous_chunk = vc_wave[0, -overlap_wave_len:]
            processed_frames += vc_target.size(2) - overlap_frame_len
        elif is_last_chunk:
            output_wave = crossfade(previous_chunk.cpu().numpy(), vc_wave[0].cpu().numpy(), overlap_wave_len)
            generated_wave_chunks.append(output_wave)
            processed_frames += vc_target.size(2) - overlap_frame_len
            break
        else:
            output_wave = crossfade(
                previous_chunk.cpu().numpy(), vc_wave[0, :-overlap_wave_len].cpu().numpy(), overlap_wave_len
            )
            generated_wave_chunks.append(output_wave)
            previous_chunk = vc_wave[0, -overlap_wave_len:]
            processed_frames += vc_target.size(2) - overlap_frame_len

    wave_np = np.concatenate(generated_wave_chunks).astype(np.float32)
    time_vc_end = time.time()
    print(f"RTF: {(time_vc_end - time_vc_start) / max(len(wave_np), 1) * sr:.4f}")

    if output_path is not None:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        sf.write(output_path, wave_np, sr, subtype="PCM_16")
    return wave_np, sr


@torch.no_grad()
def main(args):
    models_bundle = load_models(args)
    source_name = os.path.basename(args.source).split(".")[0]
    target_name = os.path.basename(args.target).split(".")[0]
    out_path = os.path.join(
        args.output,
        f"vc_{source_name}_{target_name}_{args.length_adjust}_{args.diffusion_steps}_{args.inference_cfg_rate}.wav",
    )
    convert_audio(
        source_path=args.source,
        target_path=args.target,
        models_bundle=models_bundle,
        output_path=out_path,
        diffusion_steps=args.diffusion_steps,
        length_adjust=args.length_adjust,
        inference_cfg_rate=args.inference_cfg_rate,
        f0_condition=args.f0_condition,
        auto_f0_adjust=args.auto_f0_adjust,
        semi_tone_shift=args.semi_tone_shift,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="./examples/source/source_s1.wav")
    parser.add_argument("--target", type=str, default="./examples/reference/s1p1.wav")
    parser.add_argument("--output", type=str, default="./reconstructed")
    parser.add_argument("--diffusion-steps", type=int, default=30)
    parser.add_argument("--length-adjust", type=float, default=1.0)
    parser.add_argument("--inference-cfg-rate", type=float, default=0.7)
    parser.add_argument("--f0-condition", type=str2bool, default=False)
    parser.add_argument("--auto-f0-adjust", type=str2bool, default=False)
    parser.add_argument("--semi-tone-shift", type=int, default=0)
    parser.add_argument("--checkpoint", type=str, help="Path to the checkpoint file", default=None)
    parser.add_argument("--config", type=str, help="Path to the config file", default=None)
    parser.add_argument("--fp16", type=str2bool, default=True)
    args = parser.parse_args()
    main(args)
