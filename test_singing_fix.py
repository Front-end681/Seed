"""Validate the TTS->singing fix:
1. Two-Pass defaults ON in easy_ui (TTS references are speech, not singing).
2. UI explains the TTS limitation + points to SoulX as ideal path.
3. build_two_pass_arabic_features warns loudly on short-anchor fallback.
4. SoulX tab notes it as the ideal real-singing path.
5. All touched files parse.
"""
import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
failures = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" - {detail}" if detail and not cond else ""))
    if not cond:
        failures.append(name)


def read(path):
    with open(os.path.join(HERE, path), encoding="utf-8") as f:
        return f.read()


def parse(path):
    return ast.parse(read(path))


easy_src = read("easy_ui.py")
batch_src = read("batch_svc_rvc.py")
soulx_src = read("soulx_unified_ui.py")

# --- 1. Two-Pass default ON ---
check("two_pass_cb defaults to True", "two_pass_cb = gr.Checkbox(\n                        value=True," in easy_src)
check("two_pass label explains TTS necessity", "ضروري مع خامات TTS" in easy_src)
check("old default-off label gone", "فعّله لو الصوت طالع كأنه كلام" not in easy_src)

# --- 2. Guidance markdown in Seed-VC tab ---
check("Seed-VC tab explains TTS speech limitation", "مولّدة كـ *كلام* لا غناء" in easy_src)
check("Seed-VC tab points to SoulX unified UI", "soulx_unified_ui.py" in easy_src)

# --- 3. Two-pass fallback warning ---
check("short-anchor fallback warns loudly", "Two-Pass SKIPPED" in batch_src)
check("fallback warning mentions speech-on-melody risk",
      "sound like speech on the melody" in batch_src)

# --- 4. SoulX tab guidance ---
check("SoulX tab marked as ideal path for TTS->singing",
      "المسار المثالي للغناء الحقيقي من خامة TTS" in soulx_src)
check("SoulX tab explains F0 comes from user singing", "طبقات الصوت (F0)" in soulx_src)

# --- 5. Wiring intact: two_pass still passed to preview/batch ---
check("quick_preview still receives two_pass", "two_pass_cb, steps_sl" in easy_src)
check("convert_batch still receives two_pass", "two_pass_cb, steps_sl, cfg_sl, sr_rd" in easy_src)

# --- 6. Syntax valid ---
for fname in ("easy_ui.py", "batch_svc_rvc.py", "soulx_unified_ui.py"):
    try:
        parse(fname)
        check(f"{fname} parses", True)
    except SyntaxError as e:
        check(f"{fname} parses", False, str(e))

print()
if failures:
    print(f"FAILED: {len(failures)} check(s): {failures}")
    sys.exit(1)
print("All singing-fix checks passed.")
