import argparse
import gc
import os
import random
import re
import sys
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch


def _str2bool(v):
    if isinstance(v, bool):
        return v
    if str(v).lower() in ("yes", "true", "t", "y", "1"):
        return True
    if str(v).lower() in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def _safe_stem(path_str, idx):
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", Path(path_str).stem).strip("_")[:60]
    return cleaned or f"track_{idx}"


def _prepare_wav(src_path, dst_path, max_sec=None, sr=44100):
    wave, _ = librosa.load(str(src_path), sr=sr, mono=True)
    wave = wave.astype(np.float32)
    if max_sec is not None and max_sec > 0:
        wave = wave[: int(max_sec * sr)]
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_path), wave, sr, subtype="PCM_16")
    return wave


def _compute_safe_pitch_shift(pt_f0_path, gt_f0_path, auto_shift, manual_shift):
    if int(manual_shift) != 0:
        return int(manual_shift)
    if not auto_shift:
        return 0
    pt_f0 = np.load(str(pt_f0_path))
    gt_f0 = np.load(str(gt_f0_path))
    pt_voiced = pt_f0[pt_f0 > 1.0]
    gt_voiced = gt_f0[gt_f0 > 1.0]
    if pt_voiced.size == 0 or gt_voiced.size == 0:
        return 0
    raw_semi = float(np.round(np.log2(np.median(pt_voiced) / np.median(gt_voiced)) * 12.0))
    clamped = int(max(-12, min(12, raw_semi)))
    print(f"[SoulX-SVC] Auto pitch shift: {clamped:+d} semitones (raw {raw_semi:+.1f})", flush=True)
    return clamped


def main():
    parser = argparse.ArgumentParser(description="Headless batch worker for SoulX-Singer-SVC")
    parser.add_argument("--soulx-dir", type=str, default="/content/SoulX-Singer")
    parser.add_argument("--prompt", type=str, required=True, help="Target voice reference WAV (e.g. from Voice Design)")
    parser.add_argument("--sources", type=str, nargs="+", required=True, help="Source Arabic vocal WAV/MP3 paths")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--prompt-sep", type=_str2bool, default=False)
    parser.add_argument("--target-sep", type=_str2bool, default=False)
    parser.add_argument("--auto-shift", type=_str2bool, default=True)
    parser.add_argument("--pitch-shift", type=int, default=0)
    parser.add_argument("--n-steps", type=int, default=32)
    parser.add_argument("--cfg", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seconds", type=float, default=0.0)
    parser.add_argument("--fp16", type=_str2bool, default=True)
    args = parser.parse_args()

    soulx_dir = Path(args.soulx_dir).resolve()
    if not soulx_dir.is_dir():
        raise FileNotFoundError(f"SoulX-Singer directory not found: {soulx_dir}")

    # Resolve output_dir BEFORE chdir so relative paths are anchored to the caller's cwd,
    # not to soulx_dir. Without this, files land in soulx_dir/soulx_previews/... and the UI finds nothing.
    out_dir_resolved = Path(args.output_dir).resolve()

    sys.path.insert(0, str(soulx_dir))
    os.chdir(str(soulx_dir))

    from cli.inference_svc import build_model as build_svc_model, process as svc_process
    from preprocess.pipeline import PreprocessPipeline
    from soulxsinger.utils.file_utils import load_config

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    use_fp16 = bool(args.fp16 and device.startswith("cuda"))

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    random.seed(int(args.seed))

    out_dir = out_dir_resolved
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[SoulX-SVC] Output dir: {out_dir}", flush=True)

    with tempfile.TemporaryDirectory(prefix="soulx_work_") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        prep_dir = tmp_root / "prep"

        need_sep = bool(args.prompt_sep or args.target_sep)
        pipeline = PreprocessPipeline(
            device=device,
            language="Mandarin",
            save_dir=str(prep_dir / "prompt"),
            vocal_sep=need_sep,
            max_merge_duration=60000,
            midi_transcribe=False,
        )

        # Preprocess prompt voice once (max 25s)
        prompt_raw = tmp_root / "prompt_in.wav"
        _prepare_wav(args.prompt, prompt_raw, max_sec=25.0)
        pipeline.save_dir = str(prep_dir / "prompt")
        pipeline.run(
            audio_path=str(prompt_raw),
            vocal_sep=bool(args.prompt_sep),
            max_merge_duration=60000,
            language="Mandarin",
        )
        prompt_wav = prep_dir / "prompt" / "vocal.wav"
        prompt_f0 = prep_dir / "prompt" / "vocal_f0.npy"
        if not prompt_wav.exists() or not prompt_f0.exists():
            raise RuntimeError(f"Prompt preprocess failed: missing {prompt_wav} or {prompt_f0}")

        # Build SVC model once
        svc_config = load_config("soulxsinger/config/soulxsinger.yaml")
        svc_model = build_svc_model(
            model_path="pretrained_models/SoulX-Singer/model-svc.pt",
            config=svc_config,
            device=device,
            use_fp16=use_fp16,
        )

        for idx, src_path in enumerate(args.sources, start=1):
            stem = _safe_stem(src_path, idx)
            src_raw = tmp_root / f"src_{idx:03d}.wav"
            max_s = float(args.max_seconds) if float(args.max_seconds) > 0 else 600.0
            wave = _prepare_wav(src_path, src_raw, max_sec=max_s)
            dur_sec = len(wave) / 44100.0
            peak = float(np.max(np.abs(wave))) if len(wave) else 0.0
            print(f"[SoulX-SVC] Source {Path(src_path).name}: {dur_sec:.2f}s, peak={peak:.4f}", flush=True)
            if len(wave) < 44100:
                print(f"[SoulX-SVC] WARNING Skipping {src_path}: audio shorter than 1s ({dur_sec:.2f}s)", flush=True)
                continue
            if peak < 1e-4:
                print(f"[SoulX-SVC] WARNING Skipping {src_path}: audio is silent (peak={peak:.6f})", flush=True)
                continue

            tgt_prep_dir = prep_dir / f"target_{idx:03d}"
            pipeline.save_dir = str(tgt_prep_dir)
            pipeline.run(
                audio_path=str(src_raw),
                vocal_sep=bool(args.target_sep),
                max_merge_duration=60000,
                language="Mandarin",
            )
            target_wav = tgt_prep_dir / "vocal.wav"
            target_f0 = tgt_prep_dir / "vocal_f0.npy"
            if not target_wav.exists() or not target_f0.exists():
                raise RuntimeError(f"Target preprocess failed for {src_path}")

            shift = _compute_safe_pitch_shift(prompt_f0, target_f0, args.auto_shift, args.pitch_shift)
            run_save = tmp_root / f"gen_{idx:03d}"

            class _SvcArgs:
                pass

            svc_args = _SvcArgs()
            svc_args.device = device
            svc_args.prompt_wav_path = str(prompt_wav)
            svc_args.target_wav_path = str(target_wav)
            svc_args.prompt_f0_path = str(prompt_f0)
            svc_args.target_f0_path = str(target_f0)
            svc_args.save_dir = str(run_save)
            svc_args.auto_shift = False
            svc_args.pitch_shift = shift
            svc_args.n_steps = int(args.n_steps)
            svc_args.cfg = float(args.cfg)
            svc_args.use_fp16 = use_fp16

            print(f"[SoulX-SVC] ({idx}/{len(args.sources)}) Converting {Path(src_path).name}...", flush=True)
            svc_process(svc_args, svc_config, svc_model)
            gen_wav = run_save / "generated.wav"
            if not gen_wav.exists():
                raise RuntimeError(f"SoulX-SVC did not produce {gen_wav}")

            out_wav = out_dir / f"{stem}_soulx.wav"
            audio_out, out_sr = sf.read(str(gen_wav), dtype="float32")
            sf.write(str(out_wav), audio_out, out_sr, subtype="PCM_16")
            print(f"[SoulX-SVC] Saved: {out_wav}", flush=True)

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
