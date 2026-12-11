import argparse
import os
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import gradio as gr
import soundfile as sf

import easy_ui
from batch_svc_rvc import slice_for_rvc
str2bool = easy_ui.str2bool

SOULX_DIR = os.environ.get("SOULX_SINGER_DIR", "/content/SoulX-Singer")
SOULX_PYTHON = os.environ.get("SOULX_PYTHON", "/content/soulx_env/bin/python")
WORKER_SCRIPT = os.path.join(_HERE, "soulx_svc_worker.py")


def _run_soulx_worker(
    source_paths,
    ref_path,
    output_dir,
    prompt_sep,
    target_sep,
    auto_shift,
    pitch_shift,
    n_steps,
    cfg,
    max_seconds=0.0,
):
    if not os.path.isfile(SOULX_PYTHON):
        raise FileNotFoundError(
            f"بيئة SoulX غير موجودة في {SOULX_PYTHON}. شغّل الخلية 1 من نوتبوك SoulX أولاً."
        )
    if not os.path.isdir(SOULX_DIR):
        raise FileNotFoundError(
            f"مجلد SoulX-Singer غير موجود في {SOULX_DIR}. شغّل الخلية 1 من نوتبوك SoulX أولاً."
        )

    # Free Qwen3-TTS / Seed-VC from GPU before launching SoulX subprocess
    easy_ui._unload_tts()
    easy_ui._unload_svc()

    # Resolve ALL paths to absolute before handing to the worker.
    # The worker does os.chdir(soulx_dir), so any relative path would be
    # re-anchored there and output files would land in the wrong place.
    output_dir_abs = Path(output_dir).resolve()
    output_dir_abs.mkdir(parents=True, exist_ok=True)
    ref_abs = str(Path(ref_path).resolve())
    sources_abs = [str(Path(p).resolve()) for p in source_paths]

    cmd = [
        SOULX_PYTHON,
        WORKER_SCRIPT,
        "--soulx-dir", SOULX_DIR,
        "--prompt", ref_abs,
        "--sources", *sources_abs,
        "--output-dir", str(output_dir_abs),
        "--prompt-sep", str(bool(prompt_sep)),
        "--target-sep", str(bool(target_sep)),
        "--auto-shift", str(bool(auto_shift)),
        "--pitch-shift", str(int(pitch_shift)),
        "--n-steps", str(int(n_steps)),
        "--cfg", str(float(cfg)),
        "--max-seconds", str(float(max_seconds)),
        "--fp16", "True",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-2500:]
        raise RuntimeError(f"فشل تشغيل SoulX-SVC (كود {proc.returncode}):\n{err_tail}")
    outs = sorted(output_dir_abs.glob("*.wav"))
    if not outs:
        # Worker exited 0 but produced nothing (e.g. audio <1s or silent and skipped).
        # Surface its stdout so the user sees WHY instead of a generic message.
        tail = (proc.stdout or "").strip()[-2000:]
        raise RuntimeError(
            "⚠️ لم ينتج SoulX أي ملف معاينة.\n"
            "أسباب محتملة: الملف أقصر من ثانية واحدة، أو الصوت صامت تماماً، "
            "أو لم يتم العثور على غناء واضح في الملف.\n"
            "جرب ملف غناء أطول (أكثر من 3 ثوانٍ) وبصوت واضح.\n"
            f"--- مخرجات SoulX ---\n{tail}"
        )
    return outs


def soulx_quick_preview(
    source_files,
    ref_audio_path,
    prompt_sep,
    target_sep,
    auto_shift,
    pitch_shift,
    n_steps,
    cfg,
):
    """Convert the first ~15 seconds using SoulX-Singer-SVC for fast evaluation."""
    try:
        if not source_files:
            return "⚠️ ارفع ملف غناء عربي أولاً عشان تسمع تجربة سريعة.", None, None
        ref_path = easy_ui._resolve_ref_path(ref_audio_path)
        if not ref_path:
            return "⚠️ صمّم خامة صوت في التبويب الأول أو ارفع عينة صوت مرجعية.", None, None

        first_file = source_files[0]
        fpath = first_file if isinstance(first_file, str) else first_file.name

        # Fail fast with a clear message if the source is too short / silent,
        # instead of launching the heavy SoulX worker only to get no output.
        try:
            import librosa as _librosa
            _wave, _sr = _librosa.load(str(fpath), sr=44100, mono=True)
            _dur = len(_wave) / 44100.0
            _peak = float(abs(_wave).max()) if len(_wave) else 0.0
            if _dur < 1.0:
                return (f"⚠️ الملف قصير جداً ({_dur:.2f} ثانية). "
                        "SoulX يحتاج غناءً أطول من ثانية واحدة على الأقل — "
                        "يفضل 5 ثوانٍ أو أكثر بصوت واضح."), None, None
            if _peak < 1e-4:
                return ("⚠️ الملف صامت تماماً (لا يوجد أي صوت). "
                        "ارفع ملف غناء حقيقي بصوت واضح."), None, None
        except Exception:
            pass  # let the worker surface any real load error

        prev_dir = Path("soulx_previews") / f"prev_{int(time.time())}"
        prev_dir.mkdir(parents=True, exist_ok=True)

        outs = _run_soulx_worker(
            source_paths=[fpath],
            ref_path=ref_path,
            output_dir=prev_dir,
            prompt_sep=prompt_sep,
            target_sep=target_sep,
            auto_shift=auto_shift,
            pitch_shift=pitch_shift,
            n_steps=n_steps,
            cfg=cfg,
            max_seconds=15.0,
        )
        if not outs:
            return ("⚠️ لم ينتج SoulX أي ملف معاينة. "
                    "أسباب محتملة: الملف أقصر من ثانية، أو صامت، أو لا يحتوي غناءً واضحاً. "
                    "جرب ملف غناء أطول من 5 ثوانٍ بصوت واضح."), None, None
        return "✅ تجربة الـ 15 ثانية جاهزة بـ SoulX-Singer-SVC! لو الغناء ممتاز دوس تحويل الكل.", str(outs[0].resolve()), None
    except Exception:
        return f"❌ حصل خطأ أثناء تجربة SoulX:\n{traceback.format_exc()}", None, None


def soulx_convert_batch(
    source_files,
    ref_audio_path,
    prompt_sep,
    target_sep,
    auto_shift,
    pitch_shift,
    n_steps,
    cfg,
    rvc_sr,
):
    """Convert all uploaded Arabic singing files via SoulX-Singer-SVC and package RVC dataset."""
    try:
        if not source_files:
            return "⚠️ ارفع ملف غناء عربي واحد على الأقل.", None, None
        ref_path = easy_ui._resolve_ref_path(ref_audio_path)
        if not ref_path:
            return "⚠️ صمّم خامة صوت في التبويب الأول أو ارفع عينة صوت مرجعية.", None, None

        raw_paths = [f if isinstance(f, str) else f.name for f in source_files]
        out_dir = Path("soulx_converted_vocals") / f"batch_{int(time.time())}"
        out_dir.mkdir(parents=True, exist_ok=True)

        outs = _run_soulx_worker(
            source_paths=raw_paths,
            ref_path=ref_path,
            output_dir=out_dir,
            prompt_sep=prompt_sep,
            target_sep=target_sep,
            auto_shift=auto_shift,
            pitch_shift=pitch_shift,
            n_steps=n_steps,
            cfg=cfg,
            max_seconds=0.0,
        )
        if not outs:
            return ("⚠️ لم ينتج SoulX أي ملفات محوّلة. "
                    "تأكد أن الملفات أطول من ثانية واحدة وليست صامتة، "
                    "وتحتوي غناءً واضحاً (يفضل أكثر من 5 ثوانٍ)."), None, None

        rvc_dir = Path("rvc_dataset_soulx")
        rvc_dir.mkdir(parents=True, exist_ok=True)
        for old in rvc_dir.glob("*.wav"):
            old.unlink()

        chunk_idx = 1
        total_samples = 0
        for wav_path in outs:
            wave_np, sr = sf.read(str(wav_path), dtype="float32")
            chunks, target_rvc_sr = slice_for_rvc(wave_np, sr, target_sr=int(rvc_sr))
            for c in chunks:
                sf.write(str(rvc_dir / f"rvc_{chunk_idx:04d}.wav"), c, target_rvc_sr, subtype="PCM_16")
                total_samples += len(c)
                chunk_idx += 1

        if chunk_idx == 1:
            return "⚠️ المقاطع المحوّلة كانت قصيرة جداً أو صامتة بعد التقطيع.", str(outs[0].resolve()), None

        zip_path = os.path.abspath("rvc_dataset_soulx.zip")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for wav_file in sorted(rvc_dir.glob("*.wav")):
                zf.write(wav_file, arcname=wav_file.name)

        mins = total_samples / int(rvc_sr) / 60.0
        msg = f"✅ تم التحويل بـ SoulX-Singer وتجهيز {chunk_idx - 1} مقطع ({mins:.2f} دقيقة) داخل rvc_dataset_soulx.zip!"
        return msg, str(outs[0].resolve()), zip_path
    except Exception:
        return f"❌ حصل خطأ أثناء التحويل بـ SoulX:\n{traceback.format_exc()}", None, None


def main():
    parser = argparse.ArgumentParser(description="Unified Qwen3-TTS Voice Design + SoulX-Singer-SVC -> RVC UI")
    parser.add_argument("--share", type=str2bool, nargs="?", const=True, default=True)
    args = parser.parse_args()

    first_preset = list(easy_ui.PRESETS.keys())[0]
    with gr.Blocks(title="Voice Design + SoulX-Singer-SVC -> RVC") as demo:
        gr.Markdown("## 🎤 استوديو الغناء العربي الموحّد: تصميم الخامة (Qwen3-TTS) + غناء فعلي (SoulX-Singer-SVC) → RVC")
        with gr.Tabs():
            with gr.Tab("1️⃣ تصميم الخامة (Qwen3-TTS Voice Design)"):
                prompt_tb = gr.Textbox(
                    value=easy_ui.PRESETS[first_preset],
                    lines=3,
                    label="✍️ اوصف الخامة اللي في دماغك (بالعربي أو الإنجليزي)",
                    placeholder="مثال: صوت راجل كبير مرعب غامض فيه بحة خشنة وهمس — أو اكتب بالإنجليزي مباشرة",
                )
                with gr.Accordion("📚 قوالب جاهزة ومُنشئ مواصفات سريع (اختياري)", open=False):
                    preset_dd = gr.Dropdown(
                        choices=list(easy_ui.PRESETS.keys()),
                        value=first_preset,
                        label="اختيار سريع لقالب جاهز (يملى الصندوق فوق)",
                    )
                    with gr.Row():
                        ga_dd = gr.Dropdown(choices=list(easy_ui.GENDER_AGE_MAP.keys()), value=list(easy_ui.GENDER_AGE_MAP.keys())[0], label="الجنس والسن")
                        reg_dd = gr.Dropdown(choices=list(easy_ui.REGISTER_MAP.keys()), value=list(easy_ui.REGISTER_MAP.keys())[0], label="الطبقة")
                    with gr.Row():
                        tex_dd = gr.Dropdown(choices=list(easy_ui.TEXTURE_MAP.keys()), value=list(easy_ui.TEXTURE_MAP.keys())[1], label="قوام الصوت")
                        res_dd = gr.Dropdown(choices=list(easy_ui.RESONANCE_MAP.keys()), value=list(easy_ui.RESONANCE_MAP.keys())[0], label="الرنين")
                    extra_tb = gr.Textbox(label="إضافات إضافية (عربي أو إنجليزي)", placeholder="مثال: رعب خفيف ورعشة")
                    build_btn = gr.Button("🔧 انقل المواصفات لصندوق الوصف فوق")

                with gr.Accordion("🔍 استخراج وصف خامة من مقطع صوت جاهز مثل Suno (اختياري)", open=False):
                    analyze_audio_in = gr.Audio(
                        label="ارفع مقطع صولو قصير (5-20 ثانية بدون موسيقى)",
                        type="filepath",
                    )
                    analyze_btn = gr.Button("🔍 حلّل الصوت واكتب وصف خامته في الصندوق فوق")

                with gr.Accordion("⚙️ خيارات متقدمة للتوليد (Seed / Temperature / النص)", open=False):
                    with gr.Row():
                        mood_dd = gr.Dropdown(
                            choices=list(easy_ui.MOOD_SCRIPTS.keys()),
                            value=list(easy_ui.MOOD_SCRIPTS.keys())[0],
                            label="مثال لنص التجربة",
                        )
                        singing_tts_cb = gr.Checkbox(
                            value=True,
                            label="🎶 وضع الغناء الممدود (Ballad + Vibrato)",
                        )
                        seed_num = gr.Number(value=-1, precision=0, label="Seed (-1 = عشوائي)")
                        temp_sl = gr.Slider(0.55, 1.05, value=0.9, step=0.05, label="Temperature")
                        num_cand_sl = gr.Slider(1, 3, value=3, step=1, label="عدد الخامات المطلوب توليدها (1 أو 2 أو 3)")
                    script_tb = gr.Textbox(
                        value=list(easy_ui.MOOD_SCRIPTS.values())[0],
                        lines=2,
                        label="الجملة الإنجليزية اللي بتقرأها العينة",
                    )

                gen_btn = gr.Button("🎲 توليد الخامات (حسب العدد المختار فوق)", variant="primary")
                with gr.Row():
                    with gr.Column():
                        cand_a = gr.Audio(label="المرشح A", type="filepath")
                        use_a1 = gr.Button("اعتمد A في تبويب SoulX")
                    with gr.Column():
                        cand_b = gr.Audio(label="المرشح B", type="filepath")
                        use_b1 = gr.Button("اعتمد B في تبويب SoulX")
                    with gr.Column():
                        cand_c = gr.Audio(label="المرشح C", type="filepath")
                        use_c1 = gr.Button("اعتمد C في تبويب SoulX")
                design_status = gr.Textbox(label="الحالة", lines=2, interactive=False)

            with gr.Tab("2️⃣ تحويل الغناء الحقيقي بـ SoulX-Singer-SVC → RVC"):
                gr.Markdown(
                    "🎯 **هذا هو المسار المثالي للغناء الحقيقي من خامة TTS:** SoulX-Singer-SVC مدرّب على أكثر من 42,000 ساعة غناء فعلي، "
                    "فيأخذ *خامة* الصوت فقط من المرجع المصمم بالـ TTS، بينما طبقات الصوت (F0) والإيقاع الغنائي والفيبراتو تأتي من غنائك أنت — "
                    "فلا يخرج الصوت كأنه كلام على اللحن كما يحدث مع Seed-VC العادي. "
                    "ارفع غناءك كمصدر، وستُستخدم الخامة المصممة في الخطوة 1 كمرجع تلقائياً."
                )
                src_files = gr.File(
                    file_count="multiple",
                    file_types=["audio"],
                    label="1. ارفع ملفات الغناء العربي (أكابيلا أو أغنية — لو فيها موسيقى فعّل فصل الموسيقى تحت)",
                )
                ref_audio = gr.Audio(
                    label="2. الخامة المصممة (بتتملي تلقائياً من الخطوة 1 أو ارفع عينة 3-25 ثانية)",
                    type="filepath",
                )
                with gr.Row():
                    steps_sl = gr.Slider(16, 64, value=32, step=4, label="Sampling Steps (32 قياسي للغناء)")
                    cfg_sl = gr.Slider(0.5, 3.5, value=1.5, step=0.1, label="CFG Scale (1.0 - 2.5 التزام أقوى بالخامة)")
                    pitch_sl = gr.Slider(-12, 12, value=0, step=1, label="تغيير الطبقة (Semitones)")
                    sr_rd = gr.Radio([48000, 40000], value=48000, label="RVC Sample Rate")
                auto_shift_cb = gr.Checkbox(
                    value=True,
                    label="Auto Pitch Shift (يظبط فرق الطبقة تلقائياً بأمان لحد ±12 نص تون — ممتاز لبنت ← راجل)",
                )
                with gr.Accordion("🧹 عزل الموسيقى والصدى جوه SoulX (Mel-Band RoFormer)", open=False):
                    with gr.Row():
                        target_sep_cb = gr.Checkbox(
                            value=False,
                            label="فصل الموسيقى وإزالة الصدى من الأغنية العربية (فعّله لو الملف مش أكابيلا صافية)",
                        )
                        prompt_sep_cb = gr.Checkbox(
                            value=False,
                            label="تنظيف الخامة المرجعية من الموسيقى والصدى أيضاً",
                        )

                with gr.Row():
                    preview_btn = gr.Button("⚡ تجربة سريعة (أول 15 ثانية)", variant="secondary")
                    conv_btn = gr.Button("🚀 حوّل الكل بـ SoulX وجهّز داتاسيت RVC", variant="primary")
                conv_status = gr.Textbox(label="الحالة", lines=3, interactive=False)
                with gr.Row():
                    preview_audio = gr.Audio(label="معاينة الغناء المحوّل بـ SoulX", type="filepath")
                    rvc_zip_out = gr.File(label="تحميل ملف rvc_dataset_soulx.zip")
                gr.Markdown(
                    "🏆 **لأفضل جودة غناء على الإطلاق لهذه الخامة:** درّب نموذج **RVC** على ملف `rvc_dataset_soulx.zip` الناتج "
                    "(باستخدام Applio أو RVC WebUI). لأن RVC سيتعلم الخامة من بيانات **غنائية** محوّلة بـ SoulX أصلاً، "
                    "فلن يرث كلامية الـ TTS أبداً وسيغني بطبقات صحيحة مع فيبراتو طبيعي. "
                    "تحويل SoulX الفوري ممتاز للتجربة والمعاينة، أما RVC المدرّب فهو الخيار النهائي للاستخدام الاحترافي."
                )

        preset_dd.change(easy_ui.on_preset_change, inputs=[preset_dd], outputs=[prompt_tb])
        analyze_btn.click(
            easy_ui.analyze_reference_audio_to_prompt,
            inputs=[analyze_audio_in],
            outputs=[prompt_tb, design_status],
        )
        mood_dd.change(easy_ui.on_mood_change, inputs=[mood_dd], outputs=[script_tb])
        build_btn.click(
            easy_ui.build_trait_prompt,
            inputs=[ga_dd, reg_dd, tex_dd, res_dd, extra_tb],
            outputs=[prompt_tb],
        )
        gen_btn.click(
            easy_ui.generate_three_candidates,
            inputs=[prompt_tb, script_tb, singing_tts_cb, seed_num, temp_sl, num_cand_sl],
            outputs=[cand_a, cand_b, cand_c, ref_audio, design_status],
        )
        use_a1.click(easy_ui._pick_as_primary, inputs=[cand_a], outputs=[ref_audio, design_status])
        use_b1.click(easy_ui._pick_as_primary, inputs=[cand_b], outputs=[ref_audio, design_status])
        use_c1.click(easy_ui._pick_as_primary, inputs=[cand_c], outputs=[ref_audio, design_status])

        preview_btn.click(
            soulx_quick_preview,
            inputs=[src_files, ref_audio, prompt_sep_cb, target_sep_cb, auto_shift_cb, pitch_sl, steps_sl, cfg_sl],
            outputs=[conv_status, preview_audio, rvc_zip_out],
        )
        conv_btn.click(
            soulx_convert_batch,
            inputs=[src_files, ref_audio, prompt_sep_cb, target_sep_cb, auto_shift_cb, pitch_sl, steps_sl, cfg_sl, sr_rd],
            outputs=[conv_status, preview_audio, rvc_zip_out],
        )

    demo.queue().launch(share=args.share, show_error=True)


if __name__ == "__main__":
    main()
