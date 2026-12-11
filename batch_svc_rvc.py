import argparse
import gc
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

try:
    from modules.commons import str2bool
except ImportError:
    def str2bool(v):
        if isinstance(v, bool):
            return v
        if str(v).lower() in ("yes", "true", "t", "y", "1"):
            return True
        if str(v).lower() in ("no", "false", "f", "n", "0"):
            return False
        raise argparse.ArgumentTypeError("Boolean value expected.")


def _import_seedvc():
    from inference import clean_vocal_array, convert_audio, load_models, prepare_target_features
    return clean_vocal_array, convert_audio, load_models, prepare_target_features


# Import new model loader for caching and batch processing
try:
    from model_loader import (
        get_model_loader,
        prepare_target_features_cached,
        convert_batch_parallel,
        clear_model_cache,
    )
    _HAS_MODEL_LOADER = True
except ImportError:
    _HAS_MODEL_LOADER = False
    print("[Warning] model_loader not available, using legacy loading")

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def collect_audio_files(source_path):
    """Return sorted audio file paths from a single file or directory."""
    p = Path(source_path)
    if p.is_file():
        return [p]
    if p.is_dir():
        return sorted(
            [f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in AUDIO_EXTS]
        )
    raise FileNotFoundError(f"Source path not found: {source_path}")


def _apply_edge_fade(seg, fade_samples):
    if len(seg) <= fade_samples * 2 or fade_samples <= 0:
        return seg
    out = seg.copy()
    out[:fade_samples] *= np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
    out[-fade_samples:] *= np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
    return out


def _pick_stem(output_files, output_dir, keywords):
    """Select the matching stem path from audio-separator outputs."""
    resolved = [
        p if os.path.isabs(p) else os.path.join(output_dir, p) for p in output_files
    ]
    for kw in keywords:
        for p in resolved:
            if kw in os.path.basename(p).lower():
                return p
    return resolved[0]


def clean_with_roformer(
    input_paths,
    work_dir="./roformer_cleaned",
    remove_music=True,
    remove_reverb=True,
):
    """Separate vocals and/or strip reverb using Mel-Band RoFormer before Seed-VC."""
    if not remove_music and not remove_reverb:
        return [str(p) for p in input_paths]

    try:
        from audio_separator.separator import Separator
    except ImportError:
        print("Installing audio-separator (first time only)...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "samplerate==0.1.0"])
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "audio-separator>=0.24.0"])
        from audio_separator.separator import Separator

    if os.environ.get("SEEDVC_CHECKPOINTS_DIR"):
        base_cache = os.environ["SEEDVC_CHECKPOINTS_DIR"]
        model_dir = os.path.join(base_cache, "roformer")
        roformer_tmp = os.path.join(base_cache, "roformer_work", os.path.basename(os.path.normpath(work_dir)))
    elif os.path.isdir("/content") and os.path.abspath(".").startswith("/content/drive"):
        model_dir = "/content/seedvc_checkpoints/roformer"
        roformer_tmp = os.path.join("/content/seedvc_checkpoints/roformer_work", os.path.basename(os.path.normpath(work_dir)))
    else:
        model_dir = "./checkpoints/roformer"
        roformer_tmp = work_dir
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(roformer_tmp, exist_ok=True)

    # Stage inputs under short ASCII names on local disk to prevent UTF-8 >255B filename / Drive FUSE errors
    stage_dir = os.path.join(roformer_tmp, "in")
    os.makedirs(stage_dir, exist_ok=True)
    current_paths = []
    for idx, p in enumerate(input_paths, start=1):
        ext = Path(str(p)).suffix.lower() or ".wav"
        staged = os.path.join(stage_dir, f"src_{idx:03d}{ext}")
        shutil.copy2(str(p), staged)
        current_paths.append(staged)

    try:
        if remove_music:
            sep_dir = os.path.join(roformer_tmp, "vocals")
            os.makedirs(sep_dir, exist_ok=True)
            sep = Separator(model_file_dir=model_dir, output_dir=sep_dir, output_format="WAV")
            sep.load_model("vocals_mel_band_roformer.ckpt")
            next_paths = []
            for p in current_paths:
                outs = sep.separate(p)
                next_paths.append(_pick_stem(outs, sep_dir, ["(vocals)", "vocals"]))
            current_paths = next_paths
            del sep
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if remove_reverb:
            rev_dir = os.path.join(roformer_tmp, "dereverb")
            os.makedirs(rev_dir, exist_ok=True)
            sep = Separator(model_file_dir=model_dir, output_dir=rev_dir, output_format="WAV")
            sep.load_model("dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt")
            next_paths = []
            for p in current_paths:
                outs = sep.separate(p)
                next_paths.append(_pick_stem(outs, rev_dir, ["noreverb", "no reverb", "no_reverb"]))
            current_paths = next_paths
            del sep
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    except Exception:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise

    return current_paths


def split_into_phrases(wave, sr, max_phrase_sec=17.0, top_db=44):
    """Split long vocals at natural quiet pauses so Seed-VC never cuts mid-word."""
    wave = wave.astype(np.float32)
    max_len = int(max_phrase_sec * sr)
    if len(wave) <= max_len:
        return [wave]

    intervals = librosa.effects.split(wave, top_db=top_db, frame_length=2048, hop_length=512)
    if len(intervals) == 0:
        # No speech detected - split into fixed chunks
        print(f"[WARNING] No speech intervals detected (top_db={top_db}), using fixed chunking")
        return [wave[i : i + max_len] for i in range(0, len(wave), max_len)]

    pad = int(0.20 * sr)
    phrases = []
    cur_start = max(0, intervals[0][0] - pad)
    cur_end = min(len(wave), intervals[0][1] + pad)

    for s, e in intervals[1:]:
        s_pad = max(0, s - pad)
        e_pad = min(len(wave), e + pad)
        if (e_pad - cur_start) <= max_len:
            cur_end = e_pad
        else:
            phrases.append(wave[cur_start:cur_end])
            cur_start, cur_end = s_pad, e_pad
    phrases.append(wave[cur_start:cur_end])

    final_phrases = []
    fade = int(0.04 * sr)
    for ph in phrases:
        if len(ph) <= max_len:
            final_phrases.append(ph)
        else:
            step = max_len - fade * 2
            for start in range(0, len(ph), step):
                sub = ph[start : start + max_len]
                if len(sub) >= int(0.8 * sr):
                    final_phrases.append(_apply_edge_fade(sub, fade))
    
    # Filter out phrases that are too short (< 0.3 seconds)
    min_phrase_len = int(0.3 * sr)
    final_phrases = [ph for ph in final_phrases if len(ph) >= min_phrase_len]
    
    if len(final_phrases) == 0:
        print(f"[WARNING] All phrases filtered out (too short). Original phrases: {len(phrases)}")
    
    return final_phrases


def compact_active_vocals(file_path, sr, top_db=46, min_gap_sec=0.45):
    """Gently trim only long dead silences (>1.2s) with smooth fades so phrasing stays intact."""
    clean_vocal_array, _, _, _ = _import_seedvc()
    wave = librosa.load(str(file_path), sr=sr)[0].astype(np.float32)
    wave = clean_vocal_array(wave, sr=sr, highpass_hz=0.0, target_peak=0.85)
    intervals = librosa.effects.split(wave, top_db=top_db, frame_length=2048, hop_length=512)
    if len(intervals) == 0:
        return wave

    merge_gap = int(1.2 * sr)
    merged = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s - merged[-1][1] <= merge_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    pad = int(0.25 * sr)
    fade = int(0.05 * sr)
    gap = np.zeros(int(min_gap_sec * sr), dtype=np.float32)
    pieces = []
    for i, (s, e) in enumerate(merged):
        seg = _apply_edge_fade(wave[max(0, s - pad) : min(len(wave), e + pad)], fade)
        if i > 0:
            pieces.append(gap)
        pieces.append(seg)
    return np.concatenate(pieces).astype(np.float32)


def build_two_pass_arabic_features(
    sample_source_path,
    target_path,
    models_bundle,
    diffusion_steps=45,
    inference_cfg_rate=0.65,
    f0_condition=True,
    auto_f0_adjust=False,
    semi_tone_shift=0,
    blend_target_path=None,
    blend_ratio=0.0,
    anti_leak=False,
    anti_leak_tau=0.30,
):
    """Two-pass refinement: convert a ~9s active Arabic singing anchor first so mel2/F0_ori are 44.1kHz singing."""
    clean_vocal_array, convert_audio, _, prepare_target_features = _import_seedvc()
    base_features = prepare_target_features(
        target_path,
        models_bundle,
        f0_condition=f0_condition,
        blend_target_path=blend_target_path,
        blend_ratio=blend_ratio,
        anti_leak=anti_leak,
    )
    sr = models_bundle[-1]["sampling_rate"]
    anchor_wave = librosa.load(str(sample_source_path), sr=sr)[0].astype(np.float32)
    anchor_wave = clean_vocal_array(anchor_wave, sr=sr, highpass_hz=0.0, target_peak=0.85)
    # Pick the richest 9s singing window by RMS energy instead of quiet intros/breaths
    win_len = int(9.0 * sr)
    if len(anchor_wave) > win_len:
        step = int(1.0 * sr)
        best_start, best_rms = 0, -1.0
        for pos in range(0, len(anchor_wave) - win_len + 1, step):
            rms = float(np.sqrt(np.mean(anchor_wave[pos : pos + win_len] ** 2)))
            if rms > best_rms:
                best_rms = rms
                best_start = pos
        anchor_wave = anchor_wave[best_start : best_start + win_len]

    if len(anchor_wave) < int(2.0 * sr):
        # Silent fallback would leave speech-like TTS prosody in the output;
        # warn loudly so the user knows Two-Pass did not actually apply.
        print(
            f"[Two-Pass] WARNING: source anchor too short ({len(anchor_wave)/sr:.2f}s < 2s) — "
            "Two-Pass SKIPPED, falling back to raw TTS reference features. "
            "Output may sound like speech on the melody. Use a longer singing source (>=5s).",
            flush=True,
        )
        return base_features

    print("[Two-Pass] Generating 44.1kHz Arabic singing anchor reference...")
    sung_ref, _ = convert_audio(
        source_path=str(sample_source_path),
        target_path=target_path,
        models_bundle=models_bundle,
        output_path=None,
        diffusion_steps=diffusion_steps,
        length_adjust=1.0,
        inference_cfg_rate=min(float(inference_cfg_rate), 0.60),
        f0_condition=f0_condition,
        auto_f0_adjust=auto_f0_adjust,
        semi_tone_shift=semi_tone_shift,
        target_features=base_features,
        source_audio_array=anchor_wave,
        anti_leak=anti_leak,
        anti_leak_tau=anti_leak_tau,
        clean_source=False,
    )
    # Use the 44.1kHz Arabic sung audio for mel2/S_ori/F0_ori while keeping original style2 anchored
    return prepare_target_features(
        target_path=target_path,
        models_bundle=models_bundle,
        f0_condition=f0_condition,
        style_override=base_features["style2"],
        target_array=sung_ref,
        anti_leak=anti_leak,
    )


def convert_long_vocal_smoothly(
    source_path,
    target_path,
    models_bundle,
    diffusion_steps=45,
    length_adjust=1.0,
    inference_cfg_rate=0.65,
    f0_condition=True,
    auto_f0_adjust=False,
    semi_tone_shift=0,
    target_features=None,
    pre_trim_silence=False,
    max_seconds=None,
    anti_leak=False,
    anti_leak_tau=0.30,
):
    """Convert a vocal track phrase-by-phrase to eliminate mid-word chopping artifacts."""
    clean_vocal_array, convert_audio, _, _ = _import_seedvc()
    sr = models_bundle[-1]["sampling_rate"]
    if pre_trim_silence:
        wave = compact_active_vocals(source_path, sr=sr)
    else:
        wave = librosa.load(str(source_path), sr=sr)[0].astype(np.float32)
        wave = clean_vocal_array(wave, sr=sr, highpass_hz=0.0, target_peak=0.85)

    if max_seconds is not None and max_seconds > 0:
        wave = wave[: int(max_seconds * sr)]

    # Check if audio is too short (less than 0.5 seconds)
    min_duration_sec = 0.5
    if len(wave) < int(min_duration_sec * sr):
        print(f"[WARNING] Audio too short: {len(wave)/sr:.2f}s (minimum {min_duration_sec}s)")
        return np.zeros(0, dtype=np.float32), sr

    phrases = split_into_phrases(wave, sr=sr, max_phrase_sec=17.0)
    
    # Check if any phrases were generated
    if len(phrases) == 0:
        print(f"[WARNING] No phrases detected in audio (duration: {len(wave)/sr:.2f}s)")
        return np.zeros(0, dtype=np.float32), sr

    fade = int(0.025 * sr)
    gap = np.zeros(int(0.12 * sr), dtype=np.float32)
    converted_parts = []
    out_sr = sr

    for i, ph in enumerate(phrases):
        # Skip phrases that are too short
        if len(ph) < int(0.3 * sr):
            print(f"[WARNING] Skipping phrase {i}: too short ({len(ph)/sr:.2f}s)")
            continue
            
        conv_ph, out_sr = convert_audio(
            source_path=str(source_path),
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
            source_audio_array=ph,
            anti_leak=anti_leak,
            anti_leak_tau=anti_leak_tau,
            clean_source=False,
        )
        conv_ph = _apply_edge_fade(conv_ph, fade)
        if i > 0:
            converted_parts.append(gap)
        converted_parts.append(conv_ph)

    # Check if any parts were converted
    if len(converted_parts) == 0:
        print(f"[WARNING] No phrases were converted (all too short or failed)")
        return np.zeros(0, dtype=np.float32), sr

    return np.concatenate(converted_parts).astype(np.float32), out_sr


def slice_for_rvc(
    wave,
    sr,
    target_sr=48000,
    min_sec=3.5,
    max_sec=9.5,
    top_db=42,
    min_peak=0.015,
    min_rms=0.006,
    target_rms=0.126,
    max_gain=8.0,
):
    """Split converted vocals on silence and normalize RMS consistently for RVC training."""
    if sr != target_sr:
        wave = librosa.resample(wave, orig_sr=sr, target_sr=target_sr)
    wave = wave.astype(np.float32)

    intervals = librosa.effects.split(wave, top_db=top_db, frame_length=2048, hop_length=512)
    min_len = int(min_sec * target_sr)
    max_len = int(max_sec * target_sr)
    pad = int(0.20 * target_sr)
    fade = int(0.015 * target_sr)

    merged = []
    cur_start, cur_end = None, None
    for start, end in intervals:
        s = max(0, start - pad)
        e = min(len(wave), end + pad)
        if cur_start is None:
            cur_start, cur_end = s, e
        elif (e - cur_start) <= max_len:
            cur_end = e
        else:
            merged.append((cur_start, cur_end))
            cur_start, cur_end = s, e
    if cur_start is not None:
        merged.append((cur_start, cur_end))

    chunks = []
    for s, e in merged:
        seg = wave[s:e]
        for offset in range(0, len(seg), max_len):
            sub = seg[offset : offset + max_len]
            if len(sub) < min_len:
                continue
            peak = float(np.max(np.abs(sub)))
            rms = float(np.sqrt(np.mean(sub ** 2)))
            if peak < min_peak or rms < min_rms:
                continue
            # Match perceived vocal loudness (-18 dBFS RMS) while capping peak below clipping
            gain = min(target_rms / rms, 0.90 / peak, max_gain)
            sub = np.clip(sub * gain, -0.95, 0.95)
            chunks.append(_apply_edge_fade(sub, fade))
    return chunks, target_sr


def main():
    parser = argparse.ArgumentParser(
        description="Batch Seed-VC singing conversion & RVC dataset slicer"
    )
    parser.add_argument("--source", type=str, required=True, help="Source file or directory of clean Arabic vocals")
    parser.add_argument("--target", type=str, required=True, help="Reference voice audio (e.g. from Voice Design)")
    parser.add_argument("--blend-target", type=str, default="", help="Optional second voice reference for timbre blending")
    parser.add_argument("--blend-ratio", type=float, default=0.0, help="Weight of blend-target (0.0 to 1.0)")
    parser.add_argument("--two-pass", type=str2bool, default=False, help="Refine reference using 44.1kHz Arabic singing anchor")
    parser.add_argument("--anti-leak", type=str2bool, default=False, help="Experimental OpenVoice pre-pass before Whisper (default False for realistic Seed-VC)")
    parser.add_argument("--anti-leak-tau", type=float, default=0.30, help="OpenVoice timbre shift strength when --anti-leak True (default 0.30)")
    parser.add_argument("--output-dir", type=str, default="./converted_vocals", help="Directory for full converted tracks")
    parser.add_argument("--rvc-dataset-dir", type=str, default="./rvc_dataset", help="Directory for sliced RVC WAV chunks (empty string to skip)")
    parser.add_argument("--rvc-sr", type=int, default=48000, choices=[40000, 48000], help="Target sample rate for RVC dataset")
    parser.add_argument("--min-sec", type=float, default=3.5, help="Minimum RVC chunk length in seconds")
    parser.add_argument("--max-sec", type=float, default=9.5, help="Maximum RVC chunk length in seconds")
    parser.add_argument("--top-db", type=int, default=42, help="Silence threshold in dB for slicing")
    parser.add_argument("--pre-trim-silence", type=str2bool, default=False, help="Gently strip long >1.2s silences before Seed-VC")
    parser.add_argument("--separate-vocals", type=str2bool, default=False, help="Isolate vocals with Mel-Band RoFormer before conversion")
    parser.add_argument("--dereverb", type=str2bool, default=False, help="Strip reverb/echo with Mel-Band RoFormer before conversion")
    parser.add_argument("--zip-path", type=str, default="", help="Optional path to save zipped RVC dataset")
    parser.add_argument("--diffusion-steps", type=int, default=45)
    parser.add_argument("--length-adjust", type=float, default=1.0)
    parser.add_argument("--inference-cfg-rate", type=float, default=0.65)
    parser.add_argument("--f0-condition", type=str2bool, default=True)
    parser.add_argument("--auto-f0-adjust", type=str2bool, default=False)
    parser.add_argument("--semi-tone-shift", type=int, default=0)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--fp16", type=str2bool, default=True)
    args = parser.parse_args()

    files = collect_audio_files(args.source)
    if not files:
        raise ValueError(f"No audio files found in {args.source}")

    if args.separate_vocals or args.dereverb:
        print(f"Cleaning {len(files)} file(s) with Mel-Band RoFormer...")
        cleaned_paths = clean_with_roformer(
            files,
            work_dir=os.path.join(args.output_dir, "_roformer_tmp"),
            remove_music=args.separate_vocals,
            remove_reverb=args.dereverb,
        )
        files = [Path(p) for p in cleaned_paths]

    print(f"Found {len(files)} source file(s). Loading Seed-VC models...")

    # Use new model loader with caching
    if _HAS_MODEL_LOADER:
        model_loader = get_model_loader()
        models_bundle = model_loader.load_models(args)
    else:
        _, _, load_models, prepare_target_features = _import_seedvc()
        models_bundle = load_models(args)
    
    blend_path = args.blend_target.strip() or None
    
    # Prepare target features with caching (avoids recomputation for each file)
    if args.two_pass and args.f0_condition:
        # Two-pass still needs to compute fresh features
        from batch_svc_rvc import build_two_pass_arabic_features
        target_features = build_two_pass_arabic_features(
            sample_source_path=files[0],
            target_path=args.target,
            models_bundle=models_bundle,
            diffusion_steps=args.diffusion_steps,
            inference_cfg_rate=args.inference_cfg_rate,
            f0_condition=args.f0_condition,
            auto_f0_adjust=args.auto_f0_adjust,
            semi_tone_shift=args.semi_tone_shift,
            blend_target_path=blend_path,
            blend_ratio=args.blend_ratio,
            anti_leak=args.anti_leak,
            anti_leak_tau=args.anti_leak_tau,
        )
    else:
        if _HAS_MODEL_LOADER:
            target_features = prepare_target_features_cached(
                target_path=args.target,
                models_bundle=models_bundle,
                f0_condition=args.f0_condition,
                blend_target_path=blend_path,
                blend_ratio=args.blend_ratio,
                anti_leak=args.anti_leak,
            )
        else:
            _, _, _, prepare_target_features = _import_seedvc()
            target_features = prepare_target_features(
                args.target,
                models_bundle,
                args.f0_condition,
                blend_target_path=blend_path,
                blend_ratio=args.blend_ratio,
                anti_leak=args.anti_leak,
            )

    os.makedirs(args.output_dir, exist_ok=True)
    if args.rvc_dataset_dir:
        os.makedirs(args.rvc_dataset_dir, exist_ok=True)

    # Use batch parallel processing for better GPU utilization
    if _HAS_MODEL_LOADER and len(files) > 1:
        print(f"[Batch] Using parallel batch processing for {len(files)} files...")
        source_paths = [str(f) for f in files]
        batch_results = convert_batch_parallel(
            source_paths=source_paths,
            target_path=args.target,
            models_bundle=models_bundle,
            diffusion_steps=args.diffusion_steps,
            length_adjust=args.length_adjust,
            inference_cfg_rate=args.inference_cfg_rate,
            f0_condition=args.f0_condition,
            auto_f0_adjust=args.auto_f0_adjust,
            semi_tone_shift=args.semi_tone_shift,
            anti_leak=args.anti_leak,
            anti_leak_tau=args.anti_leak_tau,
            batch_size=4,  # Process 4 files at a time
        )
        
        chunk_idx = 1
        total_samples = 0
        for idx, (src_path, wave_np, out_sr) in enumerate(batch_results, start=1):
            src = Path(src_path)
            print(f"[{idx}/{len(files)}] Saving: {src.name}")
            safe_stem = src.stem[:60] or f"track_{idx}"
            out_wav = os.path.join(args.output_dir, f"{safe_stem}_converted.wav")
            
            if wave_np is None or len(wave_np) == 0:
                print(f"Skipping {src.name}: conversion failed or too short.")
                continue
            sf.write(out_wav, wave_np, out_sr, subtype="PCM_16")

            if args.rvc_dataset_dir:
                chunks, rvc_sr = slice_for_rvc(
                    wave_np,
                    out_sr,
                    target_sr=args.rvc_sr,
                    min_sec=args.min_sec,
                    max_sec=args.max_sec,
                    top_db=args.top_db,
                )
                for chunk in chunks:
                    chunk_path = os.path.join(args.rvc_dataset_dir, f"rvc_{chunk_idx:04d}.wav")
                    sf.write(chunk_path, chunk, rvc_sr, subtype="PCM_16")
                    total_samples += len(chunk)
                    chunk_idx += 1
    else:
        # Fallback to sequential processing
        chunk_idx = 1
        total_samples = 0
        for idx, src in enumerate(files, start=1):
            print(f"[{idx}/{len(files)}] Converting: {src.name}")
            safe_stem = src.stem[:60] or f"track_{idx}"
            out_wav = os.path.join(args.output_dir, f"{safe_stem}_converted.wav")
            wave_np, out_sr = convert_long_vocal_smoothly(
                source_path=str(src),
                target_path=args.target,
                models_bundle=models_bundle,
                diffusion_steps=args.diffusion_steps,
                length_adjust=args.length_adjust,
                inference_cfg_rate=args.inference_cfg_rate,
                f0_condition=args.f0_condition,
                auto_f0_adjust=args.auto_f0_adjust,
                semi_tone_shift=args.semi_tone_shift,
                target_features=target_features,
                pre_trim_silence=args.pre_trim_silence,
                anti_leak=args.anti_leak,
                anti_leak_tau=args.anti_leak_tau,
            )
            if len(wave_np) == 0:
                print(f"Skipping {src.name}: too short.")
                continue
            sf.write(out_wav, wave_np, out_sr, subtype="PCM_16")

            if args.rvc_dataset_dir:
                chunks, rvc_sr = slice_for_rvc(
                    wave_np,
                    out_sr,
                    target_sr=args.rvc_sr,
                    min_sec=args.min_sec,
                    max_sec=args.max_sec,
                    top_db=args.top_db,
                )
                for chunk in chunks:
                    chunk_path = os.path.join(args.rvc_dataset_dir, f"rvc_{chunk_idx:04d}.wav")
                    sf.write(chunk_path, chunk, rvc_sr, subtype="PCM_16")
                    total_samples += len(chunk)
                    chunk_idx += 1

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if args.rvc_dataset_dir:
        total_mins = total_samples / args.rvc_sr / 60.0
        print(f"RVC dataset ready: {chunk_idx - 1} clips ({total_mins:.2f} minutes) at {args.rvc_dataset_dir}")

        if args.zip_path:
            os.makedirs(os.path.dirname(args.zip_path) or ".", exist_ok=True)
            with zipfile.ZipFile(args.zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for fname in sorted(os.listdir(args.rvc_dataset_dir)):
                    if fname.endswith(".wav"):
                        zf.write(os.path.join(args.rvc_dataset_dir, fname), arcname=fname)
            print(f"Zipped RVC dataset saved to: {args.zip_path}")


if __name__ == "__main__":
    main()
