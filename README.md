# Voice Dataset Factory

Voice Dataset Factory creates a clean 10–15 minute sung dataset in one
consistent target timbre. It is a Colab-first toolkit for the data stage only:
it does **not** train RVC or automate Applio.

The product is:

- a locked anchor timbre;
- 10–15 minutes of accepted sung WAV clips;
- a 40 kHz mono dataset;
- `manifest.csv`;
- `report.md`;
- Applio-ready manual training instructions.

## Safety and runtime constraints

- The local PC is CPU-only and may have no AVX. Never run model inference on
  it. CPU unit tests use mocked model adapters.
- Colab T4 is the intended runtime. The notebook has five cells.
- All run state is stored in `MyDrive/VoiceFactory/`.
- Every stage is resumable and idempotent. Completed files are checkpointed.
- No generated clip is ever used as a reference. Every Seed-VC conversion uses
  the original anchor.
- No API keys or absolute paths are hard-coded.

## Verified upstream facts

Checked 2026-12-10:

- Seed-VC's upstream repository is archived/read-only. The 44.1 kHz
  `seed-uvit-whisper-base` singing model uses F0 conditioning and BigVGAN.
  Seed-VC is GPL-3.0.
- VoxCPM2 is Apache-2.0 and its current card documents 2B parameters,
  48 kHz output, voice design, and approximately 8 GB VRAM.
- python-audio-separator is MIT licensed and supports BS-RoFormer,
  Mel-Band-RoFormer and Demucs model selections.
- Demucs is MIT licensed but archived/read-only.
- YingMusic-SVC is MIT licensed as stated by its README, but its checkpoint
  is CC-BY-NC-4.0 on Hugging Face. The checkpoint license, exact API, output
  rate and T4 VRAM require a Colab smoke test. It is optional and disabled
  unless the license is accepted.
- UTMOS22 is MIT licensed. DNSMOS requires a separate Colab smoke test.
- ECAPA-TDNN and WavLM speaker embedding cards were checked. Exact licenses
  and revisions must be recorded during the Colab smoke test.

The `openbmb/VoxCPM2-Arabic-Teacher-v3` page returned 401 in this
environment. It is not enabled by default. Its license/API/VRAM are unknown
and are listed in `PLAN.md`.

## Install

Local CPU-only unit tests:

```bash
python -m pip install -e ".[test]"
python -m pytest
```

Do not run model inference locally.

## Colab

Open `VoiceFactory.ipynb`. It has three cells:

1. mount Google Drive;
2. locate the uploaded private project folder, install, create the Python
   3.12 environment, and download required model/code files to Drive;
3. launch the Gradio UI.

For temporary public-repository testing, use
`VoiceFactory_Public.ipynb`. It clones the public `Front-End` branch into
`MyDrive/VoiceFactory/repos/Seed_Public`, and does not require a private
repository token.

The public notebook has exactly three cells:

1. mount Google Drive;
2. clone/install/download every required model into the permanent Drive
   cache;
3. launch the Gradio UI and print a public share link.

The notebook defaults to:

```text
/content/drive/MyDrive/VoiceFactory/
```

`VoiceFactory_Public.ipynb` clones the public `Front-End` branch into
`MyDrive/VoiceFactory/repos/Seed_Public` and stores model files in:

```text
/content/drive/MyDrive/VoiceFactory/models/
```

The download command reuses complete cached files and resumes partial
downloads. The manifest is written as `download_manifest.json` inside the
same Drive cache.

The CLI prints a status line before every model:

```text
Checking cache for seed-vc...
seed-vc: complete files found in Drive cache; skipping download.
```

or:

```text
seed-vc: downloading or resuming 0.76 GiB...
seed-vc: ready (2 file(s)).
```

A large download can take several minutes and may appear quiet while
Hugging Face writes the file. Do not stop the cell; rerun it to resume
from the Drive cache.

The package itself accepts `--root` or `VOICE_FACTORY_ROOT`; it does not
assume a path.

### Private repository / Drive upload

The notebook does not clone the project repository. If the repository is
private, upload the project folder to Drive first. Cell 1 searches these
locations:

```text
MyDrive/VoiceFactory/
MyDrive/VoiceFactory/Seed/
MyDrive/Seed/
MyDrive/VoiceFactory/repo/
```

If the folder is elsewhere, set `REPO_DIR` in Cell 2 to its exact
`/content/drive/MyDrive/...` path.

Run the three cells in order or use **Runtime -> Run all**. Cell 3 launches
the Gradio UI with a share link. The UI provides target-anchor locking,
voice design, singing generation, human audition and export.

You can also launch the UI outside the notebook:

```bash
python app.py
```

Set `VOICE_FACTORY_ROOT`, `VOICE_FACTORY_CONFIG`,
`VOICE_FACTORY_SEED_VC_REPO`, `VOICE_FACTORY_MODEL_ROOT`, and
`VOICE_FACTORY_SVC_PYTHON` before launching.

## Colab compatibility

The current Colab runtime uses Python 3.13 and PyTorch 2.11. Seed-VC and
YingMusic-SVC upstream requirements use Python 3.12 and PyTorch 2.4.
The notebook creates a separate Python 3.12 venv on
`MyDrive/VoiceFactory/envs/` and runs those models through that venv.

The main Python 3.13 kernel uses:

- VoxCPM2 package `2.0.3`, installed with `--no-deps` to avoid downgrading
  Colab's `datasets`;
- audio-separator `0.49.1`;
- ECAPA-TDNN and WavLM through the current kernel;
- DNSMOS ONNX through the current kernel.

UTMOS22 is not enabled by default. Its upstream environment requires Python
3.8 and PyTorch 1.11, which conflicts with the current Colab kernel.
DNSMOS is the default quality backend.

The notebook performs a Python/Torch smoke check before Seed-VC inference:

```text
python == 3.12
torch == 2.4.x
```

If the check fails, the notebook stops before running model inference.

The notebook automatically selects `cuda` when a GPU is available and
`cpu` otherwise. CPU mode is supported for smoke tests and small files, but
will be substantially slower and may exceed Colab session time. Seed-VC,
VoxCPM2 and ECAPA receive the selected device through the UI/CLI.

## CLI

```bash
voice-factory anchor --root "$ROOT" --config config.yaml \
  --metrics-json anchor_metrics.json

voice-factory design --root "$ROOT" --config config.yaml \
  --spec voice_spec.yaml

voice-factory select-design --root "$ROOT" \
  --candidate "$ROOT/voice_design/candidates/candidate_00.wav"

voice-factory generate --root "$ROOT" --config config.yaml \
  --guide-dir "$ROOT/inputs/guides" \
  --anchor "$ROOT/anchor/anchor.wav" \
  --seed-vc-repo /content/seed-vc

voice-factory filter --root "$ROOT" --config config.yaml \
  --metrics-csv candidate_metrics.csv

voice-factory export --root "$ROOT" --config config.yaml \
  --accepted-csv "$ROOT/filter/accepted.csv"

voice-factory status --root "$ROOT"
```

The default workflow is:

```text
user_singing guide
        +
designed target anchor
        ↓
Seed-VC
        ↓
singing dataset in the designed timbre
```

`select-design` locks the chosen candidate to `anchor/anchor.wav`. The
candidate is a speech anchor and is acceptable as the Seed-VC reference.
The candidate is not used as a guide.

The guide must be real singing recorded by the user, not a generated clip.
The guide preserves words, melody, timing and pitch contour. The target
anchor preserves the designed timbre.

## Download models to local PC or Drive

The local PC may have no AVX. This command only downloads files; it never
loads or runs a model. Model files can be copied to
`MyDrive/VoiceFactory/models/`.

```bash
python -m pip install -e ".[download]"
voice-factory download \
  --destination ./VoiceFactory/models \
  --models "seed-vc,ecapa,wavlm,separator,dnsmos"
```

Optional:

```bash
voice-factory download \
  --destination ./VoiceFactory/models \
  --models "voxcpm2,yingmusic"
```

The downloader writes `download_manifest.json` with repository revision,
license, file paths and size. The `yingmusic` entry is CC-BY-NC-4.0.
Upload the destination folder to Drive using your normal Drive desktop client
or `rclone`; no API key is stored in the package.

Current verified file sizes:

| Model | Approximate size |
|---|---|
| VoxCPM2 model + AudioVAE | 4.96 GB |
| Seed-VC singing checkpoint + config | 821 MB |
| YingMusic-SVC full checkpoint + BS-RoFormer | 2.03 GB |
| ECAPA-TDNN repository | 177 MB |
| WavLM Base Plus SV repository | 809 MB |
| BS-RoFormer separation checkpoint + config | 639 MB |
| DNSMOS ONNX primary + P808 models | 967 KB |

UTMOS checkpoint/API size is not verified because the current model page
returned 401 in this environment. It is not used by default.

`filter` expects precomputed metrics columns:

```text
path,duration_seconds,similarity,pitch_drift_semitones,mos,
clipping_ratio,silence_ratio,breath_only_ratio,embedding,
register,vowel_consonant_score
```

The embedding column is pipe-separated. Stage C can use `metrics.py` to
generate these values in Colab.

## Stage A

Existing voice:

1. Separate with python-audio-separator using a pinned BS-RoFormer or
   Mel-Band-RoFormer model.
2. Use Demucs `htdemucs_ft` only as a fallback.
3. Run optional de-reverb/denoise adapters.
4. VAD-segment and score SNR, bleed, speaker consistency and pitch stability.
5. Select 5–30 seconds. Multi-reference clips are supported.

Designed voice:

1. Write `VoiceSpec` YAML with gender, age, F0 median/range, brightness,
   warmth, breathiness, rate, texture and dialect.
2. Generate 16 VoxCPM2 candidates with fixed Python/PyTorch seeds.
3. Measure F0, formants, HNR, spectral tilt and speaking rate.
4. Rank, audition and select one speech anchor.

`VoxCPM2-Arabic-Teacher-v3` is benchmark-only and disabled until access,
license, API and revision are verified.

## Stage B

Seed-VC is the primary SVC adapter:

- 44.1 kHz;
- F0 conditioned;
- BigVGAN;
- configurable semitone shifts;
- original anchor reference on every conversion.

The stage is guarded by `workflow.reference_policy =
"original_anchor_only"`:

- every conversion uses the locked `anchor/anchor.wav`;
- a generated clip can never become the next reference;
- state records the anchor SHA-256 hash;
- changing the anchor invalidates prior outputs and forces regeneration.

For short guide recordings, `prepare_guide_clips()`:

- applies VAD;
- splits into 3–10 second clips;
- uses overlap to preserve phonetic and melodic context;
- rejects low-SNR and long-silence clips;
- writes source timestamps into the manifest.

`generation_loop()` then uses semitone shifts and generation passes until
the configured generation budget is reached. It writes a checkpoint after
each file and resumes from Drive.

YingMusic-SVC is optional. The adapter is implemented, but its checkpoint is
CC-BY-NC-4.0 and the Colab smoke test must confirm API, output rate and T4
VRAM before enabling it. It supports automatic F0 adaptation but not explicit
semitone shifts through the upstream CLI.

The benchmark runs Seed-VC and optional YingMusic-SVC with the same guide,
anchor and fixed seed. It ranks objective similarity, naturalness, pitch and
artifact scores, then creates a human audition manifest. The human audition
gate remains mandatory; metrics do not prove human-quality output.

## Stage C

The filter rejects:

- speaker similarity below threshold;
- excessive pitch drift;
- MOS below threshold;
- clipping;
- long silence;
- breath-only audio;
- files outside 3–10 seconds;
- near duplicates.

Additional quality gates:

- pitch contour P95 drift;
- pitch jump ratio;
- octave-error ratio;
- artifact score;
- audio fingerprint dedupe;
- human audition score and selection.

The human audition gate is mandatory by default. A candidate is accepted only
when the user marks it selected and gives it a score at or above
`filter.min_human_score`.

The filter balances low/mid/high register and vowel/consonant diversity.
The run stops at target minutes or at the configured generation budget.

`balance_candidates()` prioritizes underrepresented registers and
vowel/consonant diversity before it fills the target duration. The current
vowel/consonant score is a spectral heuristic; a true phoneme/ASR model is
not claimed.

Similarity is measured, not guaranteed.

The default quality backend is DNSMOS, which uses current Colab-compatible
ONNX Runtime and current `librosa.resample(orig_sr=..., target_sr=...)`.
UTMOS remains optional for an explicitly provisioned legacy Python 3.8
environment.

## Egyptian Arabic design

Use `examples/egyptian_voice_spec.yaml` with `voice-factory design`.
The example specifies an Egyptian Arabic target, but it does not add a
language-specific model or an Arabic-specific LoRA. The default design model
is VoxCPM2.

The guide singing still determines the words and melody. A LoRA is not
required for Seed-VC conversion; it is only useful if you want to improve
VoxCPM2's Egyptian Arabic speech-design behavior.

## Stage D and Applio

The export is mono 40 kHz WAV, `manifest.csv`, and `report.md`.

The report includes:

- kept minutes and files;
- minutes per register;
- similarity mean/min/P95;
- pitch drift mean/P95;
- MOS mean/min/P95;
- rejection reason counts;
- human audition limitation;
- anchor hash and model revisions.

Manual Applio workflow:

1. Open Applio and create a new RVC project.
2. Upload `export/dataset/` as the training dataset.
3. Use `export/manifest.csv` to inspect source, register and metrics.
4. Train in Applio manually using the project's normal RVC settings.
5. Evaluate the result with your own listening test.
6. Do not use this package to train RVC or to automate Applio.

## Resume and OOM

- Re-run the same CLI command or notebook cell.
- Existing outputs with unchanged input hashes are reused.
- A cut session leaves completed files and JSON state on Drive.
- If T4 OOM occurs, reduce `diffusion_steps`, process fewer guides, or
  restart the stage. The run resumes from the first missing file.
- Peak VRAM is measured in the Colab smoke test. The exact Seed-VC T4 VRAM
  requirement was not verified upstream.

## Licenses

The repository's package code is provided for this task. External model/code
licenses are not changed:

- Seed-VC: GPL-3.0;
- VoxCPM2: Apache-2.0;
- VoxCPM2 Python package: 2.0.3, installed without dependency resolution;
- python-audio-separator: MIT;
- Demucs: MIT;
- YingMusic-SVC code: MIT as stated upstream; checkpoint: CC-BY-NC-4.0;
- UTMOS22: MIT.
- DNSMOS code: MIT.

Model weights can have separate terms. The Colab smoke test must record the
selected model revision and license before production use. See `PLAN.md`.