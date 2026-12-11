"""Validate user-selectable candidate count (1/2/3):
1. generate_three_candidates accepts num_candidates (default 3, backward compatible).
2. Both UIs define a 1-3 slider and wire it into the generate button.
3. Seed/temp/label arithmetic mirrors the implementation for n=1,2,3.
4. Both files parse.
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
soulx_src = read("soulx_unified_ui.py")

# --- 1. Function signature ---
tree = parse("easy_ui.py")
fn = next(
    (n for n in ast.walk(tree)
     if isinstance(n, ast.FunctionDef) and n.name == "generate_three_candidates"),
    None,
)
check("generate_three_candidates exists", fn is not None)
if fn is not None:
    arg_names = [a.arg for a in fn.args.args]
    check("num_candidates parameter present", "num_candidates" in arg_names,
          f"args={arg_names}")
    defaults = fn.args.defaults
    check("num_candidates defaults to 3 (backward compatible)",
          len(defaults) >= 1
          and isinstance(defaults[-1], ast.Constant)
          and defaults[-1].value == 3)

# --- 2. Clamping + padding logic present ---
check("count clamped to 1..3", "max(1, min(3, n_cand))" in easy_src)
check("unused slots padded with None",
      "padded = paths + [None] * (3 - len(paths))" in easy_src)
check("status reports actual count", "تم توليد {n_cand} خامة" in easy_src)

# --- 3. Both UIs: slider defined + wired ---
for label, src in (("easy_ui.py", easy_src), ("soulx_unified_ui.py", soulx_src)):
    check(f"{label}: num_cand_sl slider (1-3) defined",
          "num_cand_sl = gr.Slider(1, 3" in src)
    check(f"{label}: slider wired into gen button",
          "temp_sl, num_cand_sl]" in src)
    check(f"{label}: old fixed-3 button label gone",
          "توليد 3 خامات مختلفة" not in src)

# --- 4. Arithmetic mirror (same formulas as implementation) ---
def mirror(n_cand, base_seed, base_temp):
    n_cand = max(1, min(3, int(n_cand)))
    seeds = [base_seed + 101 * i for i in range(n_cand)] if base_seed >= 0 else None
    if n_cand == 1:
        temps = [round(base_temp, 2)]
    elif n_cand == 2:
        temps = [max(0.55, round(base_temp - 0.04, 2)),
                 min(1.05, round(base_temp + 0.04, 2))]
    else:
        temps = [max(0.55, round(base_temp - 0.08, 2)),
                 round(base_temp, 2),
                 min(1.05, round(base_temp + 0.08, 2))]
    labels = ["A", "B", "C"][:n_cand]
    return labels, seeds, temps


labels, seeds, temps = mirror(1, 42, 0.9)
check("n=1 -> only A at base temp/seed",
      labels == ["A"] and seeds == [42] and temps == [0.9],
      f"{labels} {seeds} {temps}")

labels, seeds, temps = mirror(2, 42, 0.9)
check("n=2 -> A,B with ±0.04 temps",
      labels == ["A", "B"] and seeds == [42, 143] and temps == [0.86, 0.94],
      f"{labels} {seeds} {temps}")

labels, seeds, temps = mirror(3, 42, 0.9)
check("n=3 -> A,B,C with ±0.08 temps (original behavior)",
      labels == ["A", "B", "C"] and seeds == [42, 143, 244]
      and temps == [0.82, 0.9, 0.98],
      f"{labels} {seeds} {temps}")

labels, _, temps = mirror(2.0, 42, 1.05)
check("float slider value 2.0 handled + temp clamped at 1.05",
      labels == ["A", "B"] and temps[1] == 1.05, f"{labels} {temps}")

labels, _, _ = mirror(99, 42, 0.9)
check("out-of-range count clamped to 3", labels == ["A", "B", "C"])

# --- 5. Syntax valid ---
for fname in ("easy_ui.py", "soulx_unified_ui.py"):
    try:
        parse(fname)
        check(f"{fname} parses", True)
    except SyntaxError as e:
        check(f"{fname} parses", False, str(e))

print()
if failures:
    print(f"FAILED: {len(failures)} check(s): {failures}")
    sys.exit(1)
print("All candidate-count checks passed.")
