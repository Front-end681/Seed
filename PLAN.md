# Voice Dataset Factory — Architecture Plan

## Goal

Build a Colab-first Python package and a notebook with at most five cells. The
only deliverable is a clean sung dataset (10–15 minutes) in one consistent
timbre, ready for manual RVC training in Applio. The package must be resumable,
idempotent, and store all run state under `MyDrive/VoiceFactory/`.

The local PC is CPU-only, has no AVX, and must never run model inference.
Unit tests run on CPU with mocked model adapters.

## Verified model facts (checked 2026-12-10)

The following facts were checked against current upstream pages. Versions and
model APIs can change, so the Colab notebook pins Git commits and model
revisions where possible.

| Component | Current verified fact | License / API consequence |
|---|---|---|
| Seed-VC | Upstream repository is archived/read-only as of 2025-11-21. It exposes a 44.1 kHz singing model, `seed-uvit-whisper-base`, with Whisper-base content encoder, BigVGAN vocoder, F0 conditioning, and semitone shift. Its CLI is `inference.py`; F0 conditioning is enabled with `--f0-condition True` and semitone shifts use `--semi-tone-shift`. | Repository is GPL-3.0. The package must preserve attribution and GPL obligations; do not vendor or re-license Seed-VC code. |
| VoxCPM2 | Current model card describes a 2B parameter, 30-language TTS model, 48 kHz output, voice-design from a natural-language description, and approximately 8 GB VRAM. It documents `VoxCPM.from_pretrained("openbmb/VoxCPM2")` and `model.generate(...)`, with voice design in a parenthesized description prefix. | Apache-2.0. The model card lists a 2026 citation and a 2026 model card. |
| VoxCPM2-Arabic-Teacher-v3 | The Hugging Face model page returned 401 to this environment. No license, API, exact revision, VRAM, or supported prompt format was verified. | **Not used by default.** It remains an optional benchmark only when a user with access confirms the model card and license. |
| python-audio-separator | Current upstream is MIT licensed. It provides an audio-separator Python package and supports multiple UVR models, including source separation via model selection. | MIT. Model weights have their own licenses; the package must record the exact selected model/revision before use. |
| Demucs | The Facebook repository is archived/read-only since 2025-01-01 and is MIT licensed. `htdemucs_ft` is available as a fallback. | MIT. Prefer the maintained audio-separator adapter; use Demucs only as a fallback and record the selected checkpoint. |
| YingMusic-SVC | Current official repository is `GiantAILab/YingMusic-SVC`; its README says the code is MIT licensed and the project is built on Seed-VC. It presents a 2025 release with a singing-specific SVC model and a Band RoFormer separator. | Repository code is MIT as stated upstream. The Hugging Face checkpoint card is CC-BY-NC-4.0. It is optional and requires a separate smoke test for API, output rate and VRAM. |
| UTMOS22 | Current official repository is `sarulab-speech/UTMOS22`, MIT licensed. It uses a pretrained strong learner and exposes file/directory prediction CLI workflows. | MIT. Its model checkpoint and exact download/API details must be pinned by a Colab smoke test. |
| DNSMOS | Microsoft DNS-Challenge exposes DNSMOS code and ONNX models. The current adapter uses `sig_bak_ovr.onnx` plus `model_v8.onnx`, and current librosa's keyword resample API. | MIT for code; exact model terms are recorded by the pinned revision. |
| ECAPA-TDNN | `speechbrain/spkrec-ecapa-voxceleb` is a pretrained ECAPA-TDNN speaker embedding model, trained on VoxCeleb 1+2. It expects 16 kHz mono input and exposes `EncoderClassifier.encode_batch`. | The model card does not state a single license in the checked page. Record the exact upstream license in the smoke-test report before production use. |
| WavLM | `microsoft/wavlm-base-plus-sv` is a 16 kHz speaker-verification model with an X-vector head. Its card documents `Wav2Vec2FeatureExtractor` and `WavLMForXVector`, and uses cosine similarity. | The card links to the official UniSpeech license. Exact license text must be checked during the Colab smoke test. |

## Unverified / intentionally unresolved

The following items are not guessed:

1. The exact Seed-VC T4 VRAM requirement. The repository does not state a
   reliable VRAM number for the 44.1 kHz SVC model. The notebook will measure
   peak VRAM and fail with an explicit OOM message if it does not fit.
2. The exact checkpoint revision, license, and API of
   `openbmb/VoxCPM2-Arabic-Teacher-v3`; the page returned 401.
3. The exact model-weight licenses for audio-separator model files, including
   BS-RoFormer/Mel-Band-RoFormer variants.
4. The exact YingMusic-SVC checkpoint license, VRAM, output sample rate, and
   Python API. It is disabled until a dedicated Colab smoke test verifies all
   four items.
5. The exact current DNSMOS checkpoint/API and license.
6. Stable thresholds for speaker similarity, MOS, pitch drift, and
   bleed/harmony. The config will contain explicit initial values, but the
   report will label them as tunable and will not claim universality.
7. The current UTMOS demo/model page returned 401. Its exact checkpoint,
   API, license and size are not bundled.
8. The current Colab runtime uses Python 3.13/PyTorch 2.11. Seed-VC and
   YingMusic upstream requirements use Python 3.12/PyTorch 2.4. Their
   Colab environment is isolated in a Python 3.12 venv.

## Verified file sizes and revisions (checked 2026-12-10)

| Asset | Verified size / revision |
|---|---|
| VoxCPM2 model.safetensors + audiovae.pth | 4.957 GB; HF revision `7936080b...` |
| Seed-VC singing checkpoint + config | 821 MB; HF revision `257283f9...` |
| YingMusic-SVC full checkpoint + BS-RoFormer | 2.027 GB; HF revision `da6b7393...` |
| ECAPA-TDNN repository | 177 MB; HF revision `0f99f2d0...` |
| WavLM Base Plus SV repository | 809 MB; HF revision `feb593a6...` |
| BS-RoFormer checkpoint + config | 639 MB; SHA-256 verified |
| DNSMOS primary + P808 ONNX | 967 KB; pinned commit `785ab122...` |

The exact code commits are pinned in `config.yaml`: Seed-VC
`51383efd...`, YingMusic-SVC `4974a80...`, VoxCPM code `300e426...`,
and python-audio-separator `3f93d6c...`.

## Colab compatibility implementation

- `colab/seed-vc-compat.txt` pins Python 3.12-compatible Seed-VC dependencies,
  including PyTorch 2.4.0.
- `colab/yingmusic-compat.txt` extends the Seed-VC environment with
  YingMusic-specific dependencies.
- `voice_dataset_factory.compat.build_python312_venv()` creates the venv on
  Drive and runs a Python/Torch smoke check before inference.
- `voxcpm==2.0.3` is installed in the main Python 3.13 kernel with
  `--no-deps`, avoiding a `datasets<4` downgrade.
- DNSMOS is the default quality backend in the current kernel.
- UTMOS is optional and requires a separate legacy Python 3.8 environment.

YingMusic-SVC's checkpoint is CC-BY-NC-4.0 on Hugging Face, while the
repository README says the code is MIT. The package treats the checkpoint
license as CC-BY-NC-4.0 and keeps YingMusic optional.

## Package layout

```text
voice_dataset_factory/
  __init__.py
  cli.py
  config.py
  state.py
  io.py
  logging.py
  adapters/
    base.py
    separator.py
    seed_vc.py
    voxcpm.py
    yingmusic.py
    speaker.py
    quality.py
  stages/
    anchor.py
    voice_design.py
    generate.py
    filter.py
    export.py
  pipeline.py
tests/
  test_config.py
  test_state.py
  test_anchor.py
  test_generate.py
  test_filter.py
  test_export.py
config.yaml
pyproject.toml
README.md
PLAN.md
VoiceFactory.ipynb
```

The implementation uses protocol-based model adapters. A stage depends on
interfaces, not concrete model libraries. This keeps CPU unit tests fast and
allows Colab to inject GPU adapters.

## State and resumability

All state lives beneath `MyDrive/VoiceFactory/`. The default root is
`/content/drive/MyDrive/VoiceFactory`, but the CLI accepts `--root` and
`--config`; no path or API key is hard-coded.

```text
MyDrive/VoiceFactory/
  config.yaml
  inputs/
  anchor/
    source_clips/
    candidates/
    anchor.wav
    anchor_embedding.npy
    metadata.json
  voice_design/
    candidates/
    candidate_metrics.csv
    selected.wav
  generation/
    guides/
    candidates/
    checkpoints/
  filter/
    accepted/
    rejected/
    manifest.csv
  export/
    dataset/
    manifest.csv
    report.md
  state/
    stage_state.json
    completed_files.json
  logs/
```

Every file operation uses an atomic write: write a temporary file, `fsync`,
rename, then update a completed-file record. A stage only processes an input
whose output is absent or whose input hash changed. The original anchor
audio/embedding is always loaded for generation and filtering. Generated
clips are never used as reference clips.

## Stage A — Anchor

### A1: Existing voice

1. Isolate vocals with python-audio-separator using a pinned model revision.
   A Mel-Band/BS-RoFormer model is preferred; Demucs `htdemucs_ft` is a
   fallback.
2. Run de-reverb and denoise through explicit optional adapters. If an adapter
   is unavailable, the stage records `skipped_unavailable` rather than silently
   changing behavior.
3. Run VAD and create 5–30 second candidate segments.
4. Score each segment:
   - SNR
   - harmony/bleed score
   - speaker-embedding consistency
   - stable pitch
   - clipping and silence
5. Select the highest-ranked 5–30 second segment or combine several clips from
   the same voice as a multi-reference anchor. The final anchor is written as
   mono WAV plus embedding and metadata.

### A2: Designed voice

1. Parse `VoiceSpec` YAML.
2. Convert the spec to a concise description prompt with gender, age, F0
   median/range, brightness, warmth, breathiness, rate, texture, and dialect.
3. Generate 16 candidates with fixed seed and pinned VoxCPM2 revision.
4. Measure Parselmouth F0/formants/HNR, librosa spectral tilt, and speaking
   rate.
5. Rank candidates using explicit config weights.
6. Present a candidate table and audition links; the user selects one. The
   selected speech anchor is acceptable for Stage B.

The `VoxCPM2-Arabic-Teacher-v3` model is a benchmark-only optional adapter.
It is not enabled until its card, license, API, and exact revision are verified.

## Stage B — Singing dataset

Input is dry guide vocals, optionally isolated vocals from another song.

1. Split guides into 3–10 second clips and preserve source timestamps.
2. Convert each guide using Seed-VC 44.1 kHz SVC, F0 conditioning enabled,
   BigVGAN, and the original anchor reference.
3. Generate several semitone shifts (configurable, default -4, 0, +4).
4. For each candidate, checkpoint immediately after the file is written.
5. If YingMusic-SVC is enabled, run it only after its dedicated smoke test.
   It is not a fallback for Seed-VC unless the test confirms compatible API,
   output rate, checkpoint license, and VRAM.

No generated clip is ever passed back as a reference. The original anchor
reference is mandatory for every conversion.

The benchmark stage executes Seed-VC and optional YingMusic-SVC on the same
guide and original anchor. It writes a checkpoint after every file. The
YingMusic adapter supports automatic F0 adaptation only; its upstream CLI
does not expose explicit semitone shifts.

## Stage C — Filter and balance

For each generated clip:

- speaker similarity to the original anchor (ECAPA-TDNN / WavLM) must meet a
  configurable threshold;
- pitch-tracking sanity is measured against the guide;
- UTMOS/DNSMOS must meet a configurable threshold;
- clipping, long silence, breath-only, and artifact checks reject bad files;
- accepted length is 3–10 seconds;
- near-duplicate candidates are removed using a configurable hash/similarity
  threshold;
- register and vowel/consonant diversity are tracked so the dataset is
  balanced rather than merely long.
- pitch contour P95 drift, pitch jumps and octave errors are measured;
- spectral artifact score and audio fingerprint dedupe are enforced;
- human audition score and selection are required by default.

The vowel/consonant score is a spectral heuristic, not an ASR phoneme
transcription. `balance_candidates()` prioritizes underrepresented
low/mid/high registers and higher heuristic diversity.

The stage loops until at least 10 minutes is kept, target 15 minutes, or the
generation budget is exhausted. A budget exhaustion is a valid, explicit
result; it does not fabricate success.

## Stage D — Export

1. Write mono WAV slices at 40 kHz.
2. Write `manifest.csv` with input, output, anchor hash, model revision,
   semitone shift, metrics, register, and rejection reason.
3. Write `report.md` with kept minutes per register, rejection reasons,
   similarity statistics, known limitations, and model/license versions.
4. State clearly that speaker similarity is measured, not guaranteed.
5. Write README instructions for moving the dataset into Applio and training
   manually. No RVC training automation is included.

## Config

`config.yaml` contains all thresholds and budgets:

- target/maximum kept minutes
- generation budget
- clip length
- semitone shifts
- anchor selection weights
- speaker similarity threshold and backend
- pitch drift threshold
- MOS threshold
- silence/clipping thresholds
- dedupe threshold
- register bins
- seed and model revisions

Model downloads are separate from model inference. `voice-factory download`
can copy pinned files to a local CPU-only PC, and the directory can then be
uploaded to `MyDrive/VoiceFactory/models/`. No model is loaded by the
download command.

The config is schema-validated. CLI overrides are explicit and logged.

## Colab notebook

The notebook has no more than five cells:

1. Mount Drive, install the package, pin upstream commits/revisions, and
   validate the runtime.
2. Configure paths/spec and run `voice-factory anchor`.
3. Run `voice-factory design` or `voice-factory generate`.
4. Run `voice-factory filter` and inspect progress.
5. Run `voice-factory export`, show the report, and print Applio instructions.

The notebook is resumable: rerunning a cell recomputes only missing outputs.
If a cell is interrupted, the next run uses completed-file state.

## Smoke tests

Every stage has a CPU-only smoke test with mocked models:

- `test_config`: schema validation and seed/config loading.
- `test_state`: atomic writes, hashes, idempotency, and resume.
- `test_anchor`: segment selection and multi-reference metadata.
- `test_generate`: original-anchor reference invariant and semitone schedule.
- `test_filter`: threshold/rejection behavior and diversity/balance.
- `test_export`: 40 kHz mono WAV, manifest schema, and report fields.

Colab stage smoke tests are separate:

- A0 runtime: CUDA/T4 detection, 16 GB VRAM, write access to Drive.
- A1 separator: one tiny clip, exact model revision, output shape.
- A2 VoxCPM2: one 16-candidate dry run or a bounded 1-candidate API check,
  then 16 candidates once API is confirmed.
- B Seed-VC: one 3-second guide, 44.1 kHz output, F0-conditioned, and peak
  VRAM measurement.
- C ECAPA/WavLM and UTMOS/DNSMOS: one tiny file, output shape and threshold
  scale.
- D export: one tiny accepted file, mono 40 kHz output and report.

No model is run on the local PC.

## First implementation sequence

1. Create package skeleton, config schema, CLI, state manager, atomic IO, and
   CPU unit tests.
2. Implement Stage A anchor selection and voice-design adapters behind
   protocols.
3. Implement Seed-VC generation with original-anchor invariant.
4. Implement filter metrics and balancing.
5. Implement export/report/README and the five-cell notebook.
6. Run CPU tests and static checks. Run Colab smoke tests only in a T4 session.

## Implemented quality extensions

- Guide preprocessing: VAD, overlap clipping, SNR/silence rejection.
- Generation loop: passes, per-pass output dirs, budget stop, checkpoint.
- Pitch contour: P95 drift, pitch jumps, octave errors.
- Artifact/phonetic heuristics: spectral flatness/high-frequency artifact
  score and vowel/consonant spectral score.
- Human audition gate: score and selection required.
- Diversity: low/mid/high register balancing.
- Report: objective statistics and rejection reason counts.

