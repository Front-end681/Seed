import argparse
import gc
import inspect
import os
import random
import re
import subprocess
import sys
import time
import traceback
import types
import zipfile
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# Keep Hugging Face model caches on Colab's fast local SSD instead of Google Drive FUSE
if os.path.isdir("/content") and os.path.abspath(".").startswith("/content/drive"):
    os.environ.setdefault("SEEDVC_CHECKPOINTS_DIR", "/content/seedvc_checkpoints")
    os.environ.setdefault("HF_HUB_CACHE", "/content/seedvc_checkpoints/hf_cache")

# Fallback stub if descript-audio-codec is not installed and Drive still has unpatched length_regulator.py
try:
    import dac.nn.quantize  # noqa: F401
except ImportError:
    _dac = types.ModuleType("dac")
    _dac_nn = types.ModuleType("dac.nn")
    _dac_q = types.ModuleType("dac.nn.quantize")

    def _missing_vq(*args, **kwargs):
        raise ImportError("descript-audio-codec is required when vector_quantize=True")

    _dac_q.VectorQuantize = _missing_vq
    _dac_nn.quantize = _dac_q
    _dac.nn = _dac_nn
    sys.modules.setdefault("dac", _dac)
    sys.modules.setdefault("dac.nn", _dac_nn)
    sys.modules.setdefault("dac.nn.quantize", _dac_q)

import gradio as gr
import soundfile as sf
import torch

# Patch torch.load for PyTorch 2.6+ compatibility even if Drive files weren't all overwritten
_orig_torch_load = torch.load
if "weights_only" in inspect.signature(_orig_torch_load).parameters:
    def _safe_torch_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_torch_load(*args, **kwargs)
    torch.load = _safe_torch_load

if __name__ == "__main__" and not os.path.isfile(os.path.join(_HERE, "modules", "commons.py")):
    found = sorted(os.listdir(_HERE))
    raise FileNotFoundError(
        f"مجلد modules غير موجود أو غير مكتمل داخل {_HERE}.\n"
        f"المحتويات الموجودة حالياً هي: {found}\n"
        "تأكد أن مجلد modules موجود مباشرة داخل seed-vc-main (وليس modules/modules)، ثم اعمل Runtime -> Restart session."
    )

try:
    import inference as svc_inf
    from modules.commons import str2bool
except ImportError:
    svc_inf = None

    def str2bool(v):
        if isinstance(v, bool):
            return v
        if str(v).lower() in ("yes", "true", "t", "y", "1"):
            return True
        if str(v).lower() in ("no", "false", "f", "n", "0"):
            return False
        raise argparse.ArgumentTypeError("Boolean value expected.")

from batch_svc_rvc import (
    build_two_pass_arabic_features,
    clean_with_roformer,
    convert_long_vocal_smoothly,
    slice_for_rvc,
)

# Try to import translation for Arabic voice design
try:
    from deep_translator import GoogleTranslator
    _HAS_TRANSLATOR = True
except ImportError:
    _HAS_TRANSLATOR = False
    GoogleTranslator = None

PRESETS = {
    "شاب دافي وعميق مع بحّة خفيفة (28 سنة)": (
        "A 28-year-old male vocalist with a warm, deep baritone voice, subtle smoky rasp, "
        "rich chest resonance, calm and emotional delivery, recorded cleanly in a dry studio."
    ),
    "بحّة خشنة مكسورة عميقة (Vocal Fry / Gravelly)": (
        "A 34-year-old male vocalist with a dry, gravelly, cracked voice full of heavy vocal fry "
        "and rough textured rasp, low steady pitch, close-mic dry studio recording, zero reverb."
    ),
    "صوت رعب عميق ومخيف (Dark Eerie / Haunting)": (
        "An ominous, eerie, low-pitched mature male voice with a dark hollow chest resonance, "
        "cold menacing calm, slight creepy vocal tremble and shadowy raspy undertone, dry close-mic studio."
    ),
    "صوت شبح همسي مرعب (Sinister Whisper-Edge)": (
        "A chilling, dark whisper-edged voice with eerie breathy rasp, slow haunting cadence, "
        "cold unsettling presence and raspy vocal cord friction, crisp dry studio microphone."
    ),
    "بنت صوتها ناعم ودافي مع بحّة حزينة": (
        "A 26-year-old female singer with a warm, silky, airy breathy mid-range voice, "
        "soft emotional rasp and intimate delivery, clean studio recording with no echo."
    ),
    "سيدة صوتها قوي وغامض (Dark Dramatic Alto)": (
        "A 32-year-old female vocalist with a rich, dark resonant alto voice, gritty emotional edge, "
        "strong vocal presence and dramatic tension, dry studio quality."
    ),
}

GENDER_AGE_MAP = {
    "شاب (25 سنة)": "A 25-year-old male vocalist",
    "رجل ناضج (35 سنة)": "A 35-year-old male vocalist",
    "رجل كبير عميق (48 سنة)": "A 48-year-old mature male vocalist",
    "شابة (24 سنة)": "A 24-year-old female vocalist",
    "سيدة ناضجة (34 سنة)": "A 34-year-old female vocalist",
}

REGISTER_MAP = {
    "قرار عميق جداً (Sub-Bass / Dark Low)": "with a very deep, dark, low-pitched chest register",
    "قرار دافي (Deep Baritone / Alto)": "with a deep, grounded baritone register",
    "متوسط متوازن (Warm Mid-Range)": "with a balanced, warm mid-range register",
    "حاد / عالي ناصع (Bright Tenor / Soprano)": "with a bright, clear upper-mid register",
}

TEXTURE_MAP = {
    "صافي وناعم (Clean & Silky)": "silky smooth and crystal-clear vocal tone, zero harshness",
    "بحّة هوائية حزينة (Breathy Airy Rasp)": "airy breathy vocal folds with soft smoky rasp and whispery edges",
    "بحّة خشنة مكسورة (Heavy Gravelly / Vocal Fry)": "heavy gravelly vocal fry, dry cracked raspy vocal cords",
    "بحّة حادة مشحونة (Raw Gritty Edge)": "tense gritty pharyngeal texture, raw edgy vocal friction",
    "رعب غامض ومخيف (Eerie Haunting Tremble)": "eerie unsettling vocal tremble, cold ominous raspy undertone",
    "همس مرعب بارد (Sinister Whisper-Rasp)": "cold sinister breathy whisper-rasp with sharp consonant presence",
}

RESONANCE_MAP = {
    "رنين صدري دافي ومليان (Warm Chest)": "rich warm chest resonance, thick body",
    "رنين مظلم ومجوف (Dark Hollow)": "dark hollow cavernous chest resonance, shadowy tone",
    "أمامي واضح ومحدد (Crisp Forward)": "crisp forward projection, sharp clear articulation",
    "متوازن استوديو (Balanced Studio)": "balanced full-bodied timbre with smooth harmonics",
}

MOOD_SCRIPTS = {
    "غنائي درامي هادي (أفضل للغناء)": (
        "Ooooh... tonight, the quiet streets remember every melody we sang under the open sky. "
        "Hold on to that warm feeling, let your voice rise gently, and never fade away..."
    ),
    "رعب / غامض / مظلم (Dark & Eerie)": (
        "Ooooh... listen closely in the dark... The shadows remember your name, "
        "and the cold wind carries a quiet warning through the silent halls where no one dares to breathe..."
    ),
    "حزين / مكسور / دافي (Melancholic & Raw)": (
        "Aaaah... every word feels heavy tonight, broken at the edge of silence... "
        "Even when the fire fades to ash, the echo inside my chest refuses to sleep..."
    ),
}

# Maps free-written Arabic voice traits (Egyptian + MSA) to precise Qwen3-TTS English descriptors
ARABIC_TRAIT_RULES = [
    # Gender & age
    (r"(بنت|ست|امرأة|أنثى|سيدة|فتاة|مغنية|حريمي)", "female vocalist"),
    (r"(راجل|رجل|شاب|ولد|ذكر|مغني|رجالي)", "male vocalist"),
    (r"(كبير|عجوز|شيخ|شايب|ناضج|كهول|مسن)", "mature older age in their late 40s to 50s"),
    (r"(شاب|صغير|عشرينات)", "young adult in their mid 20s"),
    (r"(طفل|طفلة)", "child-like youthful tone"),
    # Pitch & register
    (r"(قرار|تخين|غليظ|ضخم|عميق جدا|عميق أوي|بيز)", "very deep low-pitched bass-baritone register"),
    (r"(عميق|تقيل|ثقيل|رزين)", "deep low-pitched chest register"),
    (r"(حاد|رفيع|عالي|سوبرانو|تينور)", "high bright upper register"),
    (r"(متوسط|وسط)", "balanced mid-range register"),
    # Rasp / texture variants
    (r"(بحة خشنة|بحه خشنة|مكسور|مجروح|زلط|حشرجة|خشن جدا)", "heavy gravelly vocal fry, dry cracked raspy vocal cords"),
    (r"(بحة هوا|بحة ناعمة|بحه ناعمه|هوائي|نفس)", "airy breathy vocal folds with soft smoky rasp"),
    (r"(بحة|بحه|مبحوح|خشونة|خشن|شروخ)", "distinct natural smoky rasp and textured vocal cords"),
    (r"(ناعم|صافي|حرير|نقي|رقيق)", "silky smooth and crystal-clear tone"),
    (r"(همس|هامس|مهموس|بيهمس)", "soft eerie whisper-edged delivery with breathy friction"),
    # Horror / eerie / mood
    (r"(رعب|مرعب|مخيف|يخوف|شبح|عفريت|جن|كابوس|دموي|شيطاني)", "ominous eerie horror tone, cold sinister haunting presence, dark unsettling undertone"),
    (r"(غامض|مظلم|ضلمة|قاتم|ظلام|كئيب)", "dark mysterious shadowy atmosphere, hollow resonance"),
    (r"(قشعريرة|بارد|تهديد|شرير)", "chilling cold menacing calm"),
    (r"(رعشة|بيرتعش|مهزوز|مرتجف)", "subtle unsettling vocal tremble"),
    (r"(حزين|حزن|باكي|موجوع|ألم|شجن|درامي)", "deeply melancholic, sorrowful and emotional delivery"),
    (r"(غاضب|عصبي|ثائر|صرخة|صاخب|عنيف|قوي جدا)", "intense gritty powerful projection with raw emotional force"),
    (r"(دافي|دافئ|حنين|رومانسي)", "warm intimate rich chest resonance"),
    (r"(قوي|فخم|مهيب|جهوري)", "powerful authoritative full-bodied projection"),
    (r"(هادي|هادئ|رايق|مريح)", "calm relaxed gentle delivery"),
    # Pacing & resonance
    (r"(بطيء|بالراحة|تقيل في الكلام|ممتد)", "slow deliberate haunting cadence"),
    (r"(سريع|متوتر|مضغوط)", "fast urgent tense pacing"),
    (r"(أنفي|مناخير|خنف|خنان)", "distinct nasal forward resonance"),
    (r"(مجوف|كهف|مكتوم)", "hollow cavernous muffled chest resonance"),
]


def parse_free_voice_prompt(raw_text):
    """Convert Arabic or mixed Arabic/English user description into a studio-ready English instruct."""
    text = (raw_text or "").strip()
    if not text:
        return list(PRESETS.values())[0], False

    has_arabic = bool(re.search(r"[\u0600-\u06FF]", text))
    if not has_arabic:
        return text, False

    matched = []
    for pattern, eng_desc in ARABIC_TRAIT_RULES:
        if re.search(pattern, text):
            matched.append(eng_desc)

    # Preserve any English phrases the user mixed into the Arabic text (e.g. "vocal fry", "baritone")
    english_tokens = re.findall(r"[A-Za-z][A-Za-z0-9\s,\-\.']+", text)
    english_extras = [tok.strip(" ,.") for tok in english_tokens if len(tok.strip()) > 1]

    if not matched and not english_extras:
        # Fallback: try Google Translator for better Arabic support
        if _HAS_TRANSLATOR and GoogleTranslator is not None:
            try:
                translated = GoogleTranslator(source='ar', target='en').translate(text)
                if translated and translated.strip():
                    return f"{translated}, close-mic dry studio recording, zero reverb, no background noise.", False
            except Exception:
                pass
        # Final fallback if translation fails or no matches
        return (
            "Expressive character vocalist with distinct textured vocal cords, "
            "close-mic dry studio recording, zero reverb."
        ), True

    parts = matched + english_extras + [
        "close-mic dry studio recording, zero reverb, no background noise."
    ]
    return ", ".join(dict.fromkeys(parts)), False

_tts_model = None
_svc_bundle = None
_latest_designed_wav = None


def _unload_tts():
    global _tts_model
    if _tts_model is not None:
        del _tts_model
        _tts_model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _unload_svc():
    global _svc_bundle
    changed = False
    if _svc_bundle is not None:
        del _svc_bundle
        _svc_bundle = None
        changed = True
    if getattr(svc_inf, "_TONE_COLOR_CONVERTER", None) is not None:
        svc_inf._TONE_COLOR_CONVERTER = None
        changed = True
    if changed:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def analyze_reference_audio_to_prompt(audio_path):
    """Analyze a solo voice/singing clip with 4-bit Qwen2-Audio to extract a Voice Design prompt."""
    if not audio_path:
        return gr.update(), "⚠️ ارفع مقطع صوت صولو الأول (مثلاً من Suno بدون موسيقى)."

    model = None
    processor = None
    try:
        import librosa
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes>=0.43.0"])
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2AudioForConditionalGeneration

        _unload_tts()
        _unload_svc()

        model_id = "Qwen/Qwen2-Audio-7B-Instruct"
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        qconfig = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
        model = Qwen2AudioForConditionalGeneration.from_pretrained(
            model_id,
            quantization_config=qconfig,
            device_map="auto",
            trust_remote_code=True,
        )

        target_sr = processor.feature_extractor.sampling_rate
        audio_arr, _ = librosa.load(audio_path, sr=target_sr)
        audio_arr = audio_arr[: int(target_sr * 20)]

        analysis_prompt = (
            "Listen carefully to the vocalist in this audio. Describe ONLY their vocal timbre and singing style "
            "as a single comma-separated English prompt for a Voice Design TTS model. Include: "
            "gender, approximate age, pitch register (bass/baritone/tenor/alto/soprano), vocal fold texture "
            "(such as smooth, breathy, smoky rasp, gravelly vocal fry, gritty, or trembling), resonance "
            "(chest/nasal/bright/hollow), and emotional mood. Do not mention lyrics or instruments. "
            "End with: close-mic dry studio recording, zero reverb."
        )
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio_url": "local"},
                    {"type": "text", "text": analysis_prompt},
                ],
            }
        ]
        text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        try:
            inputs = processor(text=text, audio=[audio_arr], sampling_rate=target_sr, return_tensors="pt", padding=True)
        except TypeError:
            inputs = processor(text=text, audios=[audio_arr], sampling_rate=target_sr, return_tensors="pt", padding=True)
        inputs = inputs.to(model.device)

        with torch.inference_mode():
            gen_ids = model.generate(**inputs, max_new_tokens=160)
        gen_ids = gen_ids[:, inputs.input_ids.size(1) :]
        description = processor.batch_decode(gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()

        return description, "✅ تم تحليل الصوت واستخراج الوصف! تقدر تعدّل عليه وتدوس 'توليد الخامات' (واختار العدد 1 أو 2 أو 3 من السلايدر)."
    except Exception:
        return gr.update(), f"❌ حصل خطأ أثناء تحليل الصوت (تأكد من تثبيت bitsandbytes من الخلية 1):\n{traceback.format_exc()}"
    finally:
        if model is not None:
            del model
        if processor is not None:
            del processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _ensure_tts_loaded():
    global _tts_model
    _unload_svc()
    from qwen_tts import Qwen3TTSModel

    if _tts_model is None:
        _tts_model = Qwen3TTSModel.from_pretrained(
            "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
            device_map="cuda:0" if torch.cuda.is_available() else "cpu",
            dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
    return _tts_model


def _ensure_svc_loaded():
    global _svc_bundle
    if svc_inf is None:
        raise ImportError("مكتبات Seed-VC غير مثبتة (ثبّت requirements-colab.txt أولاً).")
    _unload_tts()
    if _svc_bundle is None:
        args = argparse.Namespace(checkpoint=None, config=None, f0_condition=True, fp16=True)
        _svc_bundle = svc_inf.load_models(args)
    return _svc_bundle


def _resolve_ref_path(ref_audio_path):
    return ref_audio_path or _latest_designed_wav or (
        os.path.abspath("designed_voice.wav") if os.path.exists("designed_voice.wav") else None
    )


def on_preset_change(preset_choice):
    """Sync the editable prompt textbox whenever the user selects a preset."""
    return PRESETS.get(preset_choice, "")


def on_mood_change(mood_choice):
    """Sync the editable sample script textbox when mood changes."""
    return MOOD_SCRIPTS.get(mood_choice, list(MOOD_SCRIPTS.values())[0])


def build_trait_prompt(gender_age, register, texture, resonance, extra_notes):
    """Build a structured studio-clean Voice Design prompt enforcing required traits."""
    parts = [
        GENDER_AGE_MAP[gender_age],
        REGISTER_MAP[register],
        TEXTURE_MAP[texture],
        RESONANCE_MAP[resonance],
        "steady sustained vocal tone, close-mic dry studio recording, zero reverb, no background noise.",
    ]
    if extra_notes and extra_notes.strip():
        extra_eng, _ = parse_free_voice_prompt(extra_notes)
        parts.append(extra_eng)
    return ", ".join(parts)


def generate_three_candidates(prompt_text, custom_script_text, singing_mode, seed_val, temperature, num_candidates=3):
    """Generate the user-chosen number (1-3) of Voice Design candidates (A, B, C).

    Always returns 5 values (A, B, C, primary, status) so Gradio wiring stays
    stable; slots beyond num_candidates are None.
    """
    global _latest_designed_wav
    try:
        # User picks 1, 2 or 3 candidates (slider may deliver float like 2.0)
        try:
            n_cand = int(num_candidates)
        except (TypeError, ValueError):
            n_cand = 3
        n_cand = max(1, min(3, n_cand))

        tts_model = _ensure_tts_loaded()
        instruct, used_fallback = parse_free_voice_prompt(prompt_text)
        if singing_mode and "ballad" not in instruct.lower() and "singing a" not in instruct.lower():
            instruct = (
                f"{instruct}, singing a slow soulful ballad melody a cappella with expressive singing voice, "
                "sustained resonant musical notes, rich natural vibrato and lyrical phrasing"
            )
        base_seed = int(seed_val)
        if base_seed < 0:
            seeds = [random.randint(1, 999999) for _ in range(n_cand)]
        else:
            seeds = [base_seed + 101 * i for i in range(n_cand)]
        base_temp = float(temperature)
        if n_cand == 1:
            temps = [round(base_temp, 2)]
        elif n_cand == 2:
            temps = [
                max(0.55, round(base_temp - 0.04, 2)),
                min(1.05, round(base_temp + 0.04, 2)),
            ]
        else:
            temps = [
                max(0.55, round(base_temp - 0.08, 2)),
                round(base_temp, 2),
                min(1.05, round(base_temp + 0.08, 2)),
            ]
        labels = ["A", "B", "C"][:n_cand]

        script = (custom_script_text or "").strip() or list(MOOD_SCRIPTS.values())[0]
        voices_dir = Path("designed_voices")
        voices_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time())
        paths = []

        for label, used_seed, cand_temp in zip(labels, seeds, temps):
            torch.manual_seed(used_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(used_seed)
            wavs, tts_sr = tts_model.generate_voice_design(
                text=script,
                language="English",
                instruct=instruct,
                do_sample=True,
                temperature=cand_temp,
            )
            out_wav = str((voices_dir / f"voice_{ts}_{label}_{used_seed}.wav").resolve())
            sf.write(out_wav, wavs[0], tts_sr, subtype="PCM_16")
            paths.append(out_wav)

        wav0, sr0 = sf.read(paths[0])
        sf.write(os.path.abspath("designed_voice.wav"), wav0, sr0, subtype="PCM_16")
        _latest_designed_wav = paths[0]
        warn = "\n⚠️ لم أتعرف على كلمات صفات واضحة بالعربي، استخدمت وصفاً عاماً — أضف كلمات مثل (بحة / رعب / عميق / ناعم / همس)." if used_fallback else ""
        detail = "، ".join(f"{lab} (Temp={t}, Seed={s})" for lab, t, s in zip(labels, temps, seeds))
        status = (
            f"✅ تم توليد {n_cand} خامة ({detail}){warn}\n"
            f"الوصف الفعلي اللي اتبعت للموديل: {instruct}"
        )
        # Pad unused slots with None so the 3 audio outputs always receive a value
        padded = paths + [None] * (3 - len(paths))
        return padded[0], padded[1], padded[2], paths[0], status
    except Exception:
        return None, None, None, None, f"❌ خطأ أثناء توليد الخامات:\n{traceback.format_exc()}"


def _pick_as_primary(wav_path):
    if not wav_path:
        return None, "⚠️ ولّد الخامات أولاً."
    return wav_path, f"✅ تم اختيار الخامة كمرجع أساسي في التبويب الثاني:\n{os.path.basename(wav_path)}"


def _pick_as_blend(wav_path):
    if not wav_path:
        return None, "⚠️ ولّد الخامات أولاً."
    return wav_path, f"✅ تم اختيار الخامة كخامة ثانية للدمج في التبويب الثاني:\n{os.path.basename(wav_path)}"


def _get_target_features(
    sample_source_path,
    ref_path,
    blend_ref_path,
    blend_ratio,
    bundle,
    two_pass,
    diffusion_steps,
    cfg_rate,
    auto_f0_adjust,
    semi_tone_shift,
):
    blend_path = blend_ref_path if (blend_ref_path and float(blend_ratio) > 0.0) else None
    if two_pass:
        return build_two_pass_arabic_features(
            sample_source_path=sample_source_path,
            target_path=ref_path,
            models_bundle=bundle,
            diffusion_steps=int(diffusion_steps),
            inference_cfg_rate=float(cfg_rate),
            f0_condition=True,
            auto_f0_adjust=bool(auto_f0_adjust),
            semi_tone_shift=int(semi_tone_shift),
            blend_target_path=blend_path,
            blend_ratio=float(blend_ratio),
            anti_leak=False,
        )
    return svc_inf.prepare_target_features(
        ref_path,
        bundle,
        f0_condition=True,
        blend_target_path=blend_path,
        blend_ratio=float(blend_ratio),
        anti_leak=False,
    )


def _maybe_clean_audio_list(paths, remove_music, remove_reverb, tag):
    """Run Mel-Band RoFormer separation/dereverb after freeing GPU models."""
    if not remove_music and not remove_reverb:
        return [str(p) for p in paths]
    _unload_tts()
    _unload_svc()
    return clean_with_roformer(
        paths,
        work_dir=os.path.join("roformer_cleaned", tag),
        remove_music=bool(remove_music),
        remove_reverb=bool(remove_reverb),
    )


def quick_preview(
    source_files,
    ref_audio_path,
    blend_audio_path,
    blend_ratio,
    two_pass,
    diffusion_steps,
    cfg_rate,
    semi_tone_shift,
    auto_f0_adjust,
    pre_trim_silence,
    clean_music,
    clean_reverb,
    clean_ref,
):
    """Convert only the first ~15 seconds of the first file for fast parameter tuning."""
    try:
        if not source_files:
            return "⚠️ ارفع ملف غناء عربي أولاً عشان تسمع تجربة سريعة.", None, None
        ref_path = _resolve_ref_path(ref_audio_path)
        if not ref_path:
            return "⚠️ صمّم خامة صوت في التبويب الأول أو ارفع عينة صوت مرجعية.", None, None

        first_file = source_files[0]
        fpath = first_file if isinstance(first_file, str) else first_file.name
        ts_tag = f"prev_{int(time.time())}"
        fpath = _maybe_clean_audio_list([fpath], clean_music, clean_reverb, ts_tag)[0]
        if clean_ref:
            ref_path = _maybe_clean_audio_list([ref_path], clean_music, clean_reverb, f"{ts_tag}_ref")[0]

        bundle = _ensure_svc_loaded()

        target_features = _get_target_features(
            sample_source_path=fpath,
            ref_path=ref_path,
            blend_ref_path=blend_audio_path,
            blend_ratio=blend_ratio,
            bundle=bundle,
            two_pass=two_pass,
            diffusion_steps=diffusion_steps,
            cfg_rate=cfg_rate,
            auto_f0_adjust=auto_f0_adjust,
            semi_tone_shift=semi_tone_shift,
        )

        wave_np, out_sr = convert_long_vocal_smoothly(
            source_path=fpath,
            target_path=ref_path,
            models_bundle=bundle,
            diffusion_steps=int(diffusion_steps),
            length_adjust=1.0,
            inference_cfg_rate=float(cfg_rate),
            f0_condition=True,
            auto_f0_adjust=bool(auto_f0_adjust),
            semi_tone_shift=int(semi_tone_shift),
            target_features=target_features,
            pre_trim_silence=bool(pre_trim_silence),
            max_seconds=15.0,
            anti_leak=False,
        )
        if len(wave_np) == 0:
            return ("⚠️ المقطع قصير جداً أو صامت. "
                    "أسباب محتملة: الملف أقل من 0.5 ثانية، "
                    "أو الصوت كله سكون/صامت، "
                    "أو لم يتم اكتشاف أي مقاطع صوتية واضحة. "
                    "جرب ملف أطول أو أوضح."), None, None

        prev_dir = Path("previews")
        prev_dir.mkdir(parents=True, exist_ok=True)
        prev_path = str((prev_dir / f"preview_{int(time.time())}.wav").resolve())
        sf.write(prev_path, wave_np, out_sr, subtype="PCM_16")
        return "✅ تجربة الـ 15 ثانية جاهزة! لو النتيجة ممتازة دوس تحويل الكل.", prev_path, None
    except Exception:
        return f"❌ حصل خطأ أثناء التجربة:\n{traceback.format_exc()}", None, None


def convert_batch(
    source_files,
    ref_audio_path,
    blend_audio_path,
    blend_ratio,
    two_pass,
    diffusion_steps,
    cfg_rate,
    rvc_sr,
    semi_tone_shift,
    auto_f0_adjust,
    pre_trim_silence,
    clean_music,
    clean_reverb,
    clean_ref,
):
    """Convert all uploaded Arabic vocals smoothly (phrase-by-phrase) and package RVC dataset."""
    try:
        if not source_files:
            return "⚠️ ارفع ملف غناء عربي واحد على الأقل.", None, None

        ref_path = _resolve_ref_path(ref_audio_path)
        if not ref_path:
            return "⚠️ صمّم خامة صوت في التبويب الأول أو ارفع عينة صوت مرجعية.", None, None

        raw_paths = [f if isinstance(f, str) else f.name for f in source_files]
        ts_tag = f"batch_{int(time.time())}"
        cleaned_paths = _maybe_clean_audio_list(raw_paths, clean_music, clean_reverb, ts_tag)
        if clean_ref:
            ref_path = _maybe_clean_audio_list([ref_path], clean_music, clean_reverb, f"{ts_tag}_ref")[0]

        bundle = _ensure_svc_loaded()
        target_features = _get_target_features(
            sample_source_path=cleaned_paths[0],
            ref_path=ref_path,
            blend_ref_path=blend_audio_path,
            blend_ratio=blend_ratio,
            bundle=bundle,
            two_pass=two_pass,
            diffusion_steps=diffusion_steps,
            cfg_rate=cfg_rate,
            auto_f0_adjust=auto_f0_adjust,
            semi_tone_shift=semi_tone_shift,
        )

        full_dir = Path("converted_vocals")
        rvc_dir = Path("rvc_dataset")
        full_dir.mkdir(parents=True, exist_ok=True)
        rvc_dir.mkdir(parents=True, exist_ok=True)
        for old in rvc_dir.glob("*.wav"):
            old.unlink()

        chunk_idx = 1
        total_samples = 0
        preview_path = None

        for idx, (orig_path, fpath) in enumerate(zip(raw_paths, cleaned_paths), start=1):
            stem = re.sub(r'[\\/:*?"<>|\s]+', "_", Path(orig_path).stem).strip("_")[:60] or f"track_{idx}"

            wave_np, out_sr = convert_long_vocal_smoothly(
                source_path=fpath,
                target_path=ref_path,
                models_bundle=bundle,
                diffusion_steps=int(diffusion_steps),
                length_adjust=1.0,
                inference_cfg_rate=float(cfg_rate),
                f0_condition=True,
                auto_f0_adjust=bool(auto_f0_adjust),
                semi_tone_shift=int(semi_tone_shift),
                target_features=target_features,
                pre_trim_silence=bool(pre_trim_silence),
                anti_leak=False,
            )
            if len(wave_np) == 0:
                continue

            out_full = str((full_dir / f"{stem}_converted_{int(time.time())}.wav").resolve())
            sf.write(out_full, wave_np, out_sr, subtype="PCM_16")
            if preview_path is None:
                preview_path = out_full

            chunks, target_rvc_sr = slice_for_rvc(wave_np, out_sr, target_sr=int(rvc_sr))
            for c in chunks:
                sf.write(str(rvc_dir / f"rvc_{chunk_idx:04d}.wav"), c, target_rvc_sr, subtype="PCM_16")
                total_samples += len(c)
                chunk_idx += 1

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if chunk_idx == 1:
            return ("⚠️ لم ينتج أي مقاطع صالحة. "
                    "أسباب محتملة: الملفات قصيرة جداً (< 0.5 ثانية)، "
                    "أو الصوت صامت/منخفض جداً، "
                    "أو لم يتم اكتشاف مقاطع صوتية واضحة. "
                    "جرب ملفات أطول وأكثر وضوحاً."), preview_path, None

        zip_path = os.path.abspath("rvc_dataset.zip")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for wav_file in sorted(rvc_dir.glob("*.wav")):
                zf.write(wav_file, arcname=wav_file.name)

        mins = total_samples / int(rvc_sr) / 60.0
        msg = f"✅ تم تجهيز {chunk_idx - 1} مقطع ({mins:.2f} دقيقة) موحّد المستوى بدون تقطيع وحفظ rvc_dataset.zip!"
        return msg, preview_path, zip_path
    except Exception:
        return f"❌ حصل خطأ أثناء التحويل:\n{traceback.format_exc()}", None, None


def main():
    parser = argparse.ArgumentParser(description="Easy Gradio UI for Arabic Voice Design + Seed-VC + RVC")
    parser.add_argument("--share", type=str2bool, nargs="?", const=True, default=True)
    args = parser.parse_args()

    first_preset = list(PRESETS.keys())[0]
    with gr.Blocks(title="Arabic Voice Design + Seed-VC -> RVC") as demo:
        gr.Markdown("## 🎙️ تصميم خامة صوت + تحويل الغناء العربي + تجهيز داتاسيت RVC")
        with gr.Tabs():
            with gr.Tab("1️⃣ تصميم الخامة (Voice Design)"):
                prompt_tb = gr.Textbox(
                    value=PRESETS[first_preset],
                    lines=3,
                    label="✍️ اوصف الخامة اللي في دماغك (بالعربي أو الإنجليزي)",
                    placeholder="مثال: صوت راجل كبير مرعب غامض فيه بحة خشنة وهمس — أو اكتب بالإنجليزي مباشرة",
                )
                with gr.Accordion("📚 قوالب جاهزة ومُنشئ مواصفات سريع (اختياري)", open=False):
                    preset_dd = gr.Dropdown(
                        choices=list(PRESETS.keys()),
                        value=first_preset,
                        label="اختيار سريع لقالب جاهز (يملى الصندوق فوق)",
                    )
                    with gr.Row():
                        ga_dd = gr.Dropdown(choices=list(GENDER_AGE_MAP.keys()), value=list(GENDER_AGE_MAP.keys())[0], label="الجنس والسن")
                        reg_dd = gr.Dropdown(choices=list(REGISTER_MAP.keys()), value=list(REGISTER_MAP.keys())[0], label="الطبقة")
                    with gr.Row():
                        tex_dd = gr.Dropdown(choices=list(TEXTURE_MAP.keys()), value=list(TEXTURE_MAP.keys())[1], label="قوام الصوت")
                        res_dd = gr.Dropdown(choices=list(RESONANCE_MAP.keys()), value=list(RESONANCE_MAP.keys())[0], label="الرنين")
                    extra_tb = gr.Textbox(label="إضافات إضافية (عربي أو إنجليزي)", placeholder="مثال: رعب خفيف ورعشة")
                    build_btn = gr.Button("🔧 انقل المواصفات لصندوق الوصف فوق")

                with gr.Accordion("🔍 استخراج وصف خامة من مقطع صوت جاهز مثل Suno (اختياري)", open=False):
                    analyze_audio_in = gr.Audio(
                        label="ارفع مقطع صولو قصير (5-20 ثانية بدون موسيقى)",
                        type="filepath",
                    )
                    analyze_btn = gr.Button("🔍 حلّل الصوت واكتب وصف خامته في الصندوق فوق")

                with gr.Accordion("⚙️ خيارات متقدمة للتوليد (Seed / Temperature / النص التجريبي)", open=False):
                    with gr.Row():
                        mood_dd = gr.Dropdown(
                            choices=list(MOOD_SCRIPTS.keys()),
                            value=list(MOOD_SCRIPTS.keys())[0],
                            label="مثال لنص التجربة",
                        )
                        singing_tts_cb = gr.Checkbox(
                            value=True,
                            label="🎶 وضع الغناء الممدود (Legato + Vibrato)",
                        )
                        seed_num = gr.Number(value=-1, precision=0, label="Seed (-1 = عشوائي)")
                        temp_sl = gr.Slider(0.55, 1.05, value=0.9, step=0.05, label="Temperature")
                        num_cand_sl = gr.Slider(1, 3, value=3, step=1, label="عدد الخامات المطلوب توليدها (1 أو 2 أو 3)")
                    script_tb = gr.Textbox(
                        value=list(MOOD_SCRIPTS.values())[0],
                        lines=2,
                        label="الجملة الإنجليزية اللي بتقرأها العينة",
                    )

                gen_btn = gr.Button("🎲 توليد الخامات (حسب العدد المختار فوق)", variant="primary")

                with gr.Row():
                    with gr.Column():
                        cand_a = gr.Audio(label="المرشح A", type="filepath")
                        use_a1 = gr.Button("اعتمد A كأساسي")
                        use_a2 = gr.Button("استخدم A للدمج (ثانوي)")
                    with gr.Column():
                        cand_b = gr.Audio(label="المرشح B", type="filepath")
                        use_b1 = gr.Button("اعتمد B كأساسي")
                        use_b2 = gr.Button("استخدم B للدمج (ثانوي)")
                    with gr.Column():
                        cand_c = gr.Audio(label="المرشح C", type="filepath")
                        use_c1 = gr.Button("اعتمد C كأساسي")
                        use_c2 = gr.Button("استخدم C للدمج (ثانوي)")

                design_status = gr.Textbox(label="الحالة", lines=2, interactive=False)

            with gr.Tab("2️⃣ تحويل الغناء العربي وتجهيز RVC"):
                gr.Markdown(
                    "💡 **ملحوظة مهمة عن خامات الـ TTS:** الخامة المصممة في الخطوة 1 مولّدة كـ *كلام* لا غناء، "
                    "فلو استُخدمت مباشرة كمرجع سيخرج الصوت كأنه شخص يقرأ الكلمات على اللحن بطبقات كلامية. "
                    "لذلك **Two-Pass مفعّل افتراضياً**: يحوّل الخامة إلى غناء أولاً باستخدام غنائك أنت كمصدر، ثم يستخدم النسخة المغناة كمرجع. "
                    "ولأفضل نتيجة غناء حقيقي (فيبراتو ونغمات ممدودة) جرّب أيضاً تبويب **SoulX-Singer-SVC** في الواجهة الموحدة `soulx_unified_ui.py` لأنه مدرّب على غناء فعلي."
                )
                src_files = gr.File(
                    file_count="multiple",
                    file_types=["audio"],
                    label="ارفع ملفات الغناء العربي (أكابيلا بدون موسيقى وبدون صدى)",
                )
                ref_audio = gr.Audio(
                    label="الخامة الأساسية (تُملأ تلقائياً من الخطوة 1 أو ارفع صوت من جهازك)",
                    type="filepath",
                )
                with gr.Row():
                    steps_sl = gr.Slider(20, 70, value=45, step=5, label="Diffusion Steps (40-50 للغناء)")
                    cfg_sl = gr.Slider(0.3, 1.0, value=0.65, step=0.05, label="CFG Rate (0.60-0.65 طبيعي لـ TTS | 0.70 لغناء جاهز)")
                    pitch_sl = gr.Slider(-12, 12, value=0, step=1, label="تغيير الطبقة (Semitones)")
                    sr_rd = gr.Radio([48000, 40000], value=48000, label="RVC Sample Rate")
                with gr.Row():
                    auto_f0_cb = gr.Checkbox(
                        value=False,
                        label="Auto F0 Adjust (فعّله لو طبقة المغني مختلفة أوي مثل بنت ← ولد)",
                    )
                    two_pass_cb = gr.Checkbox(
                        value=True,
                        label="🎶 تحويل مرجع الـ TTS لغناء أولاً (Two-Pass — مفعّل افتراضياً لأنه ضروري مع خامات TTS حتى لا يخرج الصوت كأنه كلام على اللحن؛ عطّله فقط لو المرجع غناء حقيقي مسجل)",
                    )

                with gr.Accordion("🎚️ دمج خامتين مع بعض (اختياري)", open=False):
                    blend_audio = gr.Audio(
                        label="خامة ثانية للدمج لتركيب صفات إضافية",
                        type="filepath",
                    )
                    blend_sl = gr.Slider(
                        0.0, 1.0, value=0.0, step=0.05,
                        label="نسبة الدمج من الخامة الثانية (0 = أساسية فقط، 0.35 = 65% أساسي + 35% تانية)",
                    )

                with gr.Accordion("🧹 تنظيف الصوت من الموسيقى والصدى تلقائياً (Mel-Band RoFormer)", open=False):
                    with gr.Row():
                        clean_music_cb = gr.Checkbox(
                            value=False,
                            label="فصل الموسيقى تلقائياً (Mel-Band RoFormer — فعّله لو الملف فيه موسيقى)",
                        )
                        clean_reverb_cb = gr.Checkbox(
                            value=False,
                            label="إزالة الصدى والـ Echo (De-Reverb RoFormer — مهم جداً لـ RVC)",
                        )
                        clean_ref_cb = gr.Checkbox(
                            value=False,
                            label="تنظيف الخامة المرجعية (مثل Suno) من الموسيقى والصدى أيضاً",
                        )

                with gr.Accordion("⚙️ إعدادات متقدمة إضافية (اتركها مقفولة في الوضع الطبيعي)", open=False):
                    trim_cb = gr.Checkbox(
                        value=False,
                        label="قص السكون الطويل قبل التحويل (>1.2 ثانية)",
                    )

                with gr.Row():
                    preview_btn = gr.Button("⚡ تجربة سريعة (أول 15 ثانية)", variant="secondary")
                    conv_btn = gr.Button("🚀 حوّل الكل وجهّز داتاسيت RVC", variant="primary")
                conv_status = gr.Textbox(label="الحالة", lines=2, interactive=False)
                with gr.Row():
                    preview_audio = gr.Audio(label="معاينة الصوت المحوّل", type="filepath")
                    rvc_zip_out = gr.File(label="تحميل ملف rvc_dataset.zip")
                gr.Markdown(
                    "🏆 **لأفضل جودة غناء على الإطلاق لهذه الخامة:** درّب نموذج **RVC** على ملف `rvc_dataset.zip` الناتج "
                    "(باستخدام Applio أو RVC WebUI). لأن RVC سيتعلم الخامة من بيانات **غنائية** محوّلة أصلاً، "
                    "فلن يرث كلامية الـ TTS أبداً وسيغني بطبقات صحيحة مع فيبراتو طبيعي. "
                    "التحويل الفوري (Seed-VC/SoulX) ممتاز للتجربة والمعاينة، أما RVC المدرّب فهو الخيار النهائي للاستخدام الاحترافي."
                )

        preset_dd.change(on_preset_change, inputs=[preset_dd], outputs=[prompt_tb])
        analyze_btn.click(
            analyze_reference_audio_to_prompt,
            inputs=[analyze_audio_in],
            outputs=[prompt_tb, design_status],
        )
        mood_dd.change(on_mood_change, inputs=[mood_dd], outputs=[script_tb])
        build_btn.click(
            build_trait_prompt,
            inputs=[ga_dd, reg_dd, tex_dd, res_dd, extra_tb],
            outputs=[prompt_tb],
        )
        gen_btn.click(
            generate_three_candidates,
            inputs=[prompt_tb, script_tb, singing_tts_cb, seed_num, temp_sl, num_cand_sl],
            outputs=[cand_a, cand_b, cand_c, ref_audio, design_status],
        )
        use_a1.click(_pick_as_primary, inputs=[cand_a], outputs=[ref_audio, design_status])
        use_b1.click(_pick_as_primary, inputs=[cand_b], outputs=[ref_audio, design_status])
        use_c1.click(_pick_as_primary, inputs=[cand_c], outputs=[ref_audio, design_status])
        use_a2.click(_pick_as_blend, inputs=[cand_a], outputs=[blend_audio, design_status])
        use_b2.click(_pick_as_blend, inputs=[cand_b], outputs=[blend_audio, design_status])
        use_c2.click(_pick_as_blend, inputs=[cand_c], outputs=[blend_audio, design_status])

        preview_btn.click(
            quick_preview,
            inputs=[src_files, ref_audio, blend_audio, blend_sl, two_pass_cb, steps_sl, cfg_sl, pitch_sl, auto_f0_cb, trim_cb, clean_music_cb, clean_reverb_cb, clean_ref_cb],
            outputs=[conv_status, preview_audio, rvc_zip_out],
        )
        conv_btn.click(
            convert_batch,
            inputs=[src_files, ref_audio, blend_audio, blend_sl, two_pass_cb, steps_sl, cfg_sl, sr_rd, pitch_sl, auto_f0_cb, trim_cb, clean_music_cb, clean_reverb_cb, clean_ref_cb],
            outputs=[conv_status, preview_audio, rvc_zip_out],
        )

    demo.queue().launch(share=args.share, show_error=True)


if __name__ == "__main__":
    main()
