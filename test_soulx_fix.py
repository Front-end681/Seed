"""Validate the SoulX preview fix:
1. Worker resolves output_dir BEFORE os.chdir (path bug).
2. UI passes absolute paths to the worker.
3. UI surfaces worker stdout when no files are produced.
4. UI fails fast on too-short / silent source audio.
5. Worker logs duration/peak and skips silent audio explicitly.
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


# --- 1. Worker: output_dir resolved before chdir ---
worker_src = read("soulx_svc_worker.py")
worker_tree = parse("soulx_svc_worker.py")

resolve_pos = worker_src.find("out_dir_resolved = Path(args.output_dir).resolve()")
chdir_pos = worker_src.find("os.chdir(str(soulx_dir))")
check("worker resolves output_dir before chdir",
      resolve_pos != -1 and chdir_pos != -1 and resolve_pos < chdir_pos,
      f"resolve@{resolve_pos} chdir@{chdir_pos}")

check("worker uses pre-resolved out_dir",
      "out_dir = out_dir_resolved" in worker_src)

# --- 2. Worker: silent/short audio diagnostics ---
check("worker logs source duration+peak",
      "peak=" in worker_src and "dur_sec" in worker_src)
check("worker skips silent audio explicitly",
      "audio is silent" in worker_src)

# --- 3. UI: absolute paths passed to worker ---
ui_src = read("soulx_unified_ui.py")
check("UI resolves output_dir to absolute",
      "output_dir_abs = Path(output_dir).resolve()" in ui_src)
check("UI resolves ref/source paths to absolute",
      "ref_abs = str(Path(ref_path).resolve())" in ui_src
      and "sources_abs" in ui_src)
check("UI passes absolute output-dir to worker",
      '"--output-dir", str(output_dir_abs)' in ui_src)

# --- 4. UI: surfaces worker stdout when no output ---
check("UI raises with worker stdout tail on empty output",
      "مخرجات SoulX" in ui_src and "proc.stdout" in ui_src)

# --- 5. UI: fail-fast validation in preview ---
check("preview validates duration before launching worker",
      "_dur < 1.0" in ui_src)
check("preview validates silence before launching worker",
      "_peak < 1e-4" in ui_src)

# --- 6. Old generic message replaced ---
check("old generic preview message gone",
      "لم ينتج ملف معاينة، تأكد من وضوح الصوت" not in ui_src)

# --- 7. Syntax valid ---
for fname in ("soulx_svc_worker.py", "soulx_unified_ui.py"):
    try:
        parse(fname)
        check(f"{fname} parses", True)
    except SyntaxError as e:
        check(f"{fname} parses", False, str(e))

print()
if failures:
    print(f"FAILED: {len(failures)} check(s): {failures}")
    sys.exit(1)
print("All SoulX fix checks passed.")
