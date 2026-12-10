from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


ModelName = Literal[
    "voxcpm2",
    "seed-vc",
    "yingmusic",
    "ecapa",
    "wavlm",
    "separator",
    "dnsmos",
]


@dataclass(frozen=True)
class ModelAsset:
    name: ModelName
    repository: str
    revision: str
    license: str
    size_bytes: int
    files: tuple[str, ...]
    source: Literal["huggingface", "github-release", "github"]
    sha256: str | None = None
    config_sha256: str | None = None


MODEL_CATALOG: dict[ModelName, ModelAsset] = {
    "voxcpm2": ModelAsset(
        name="voxcpm2",
        repository="openbmb/VoxCPM2",
        revision="7936080b41163874f38610f46f438e2c0757f9fd",
        license="Apache-2.0",
        size_bytes=4_957_031_714,
        files=(
            "model.safetensors",
            "audiovae.pth",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "tokenization_voxcpm2.py",
        ),
        source="huggingface",
    ),
    "seed-vc": ModelAsset(
        name="seed-vc",
        repository="Plachta/Seed-VC",
        revision="257283f9f41585055e8f858fba4fd044e5caed6e",
        license="GPL-3.0",
        size_bytes=820_864_573,
        files=(
            "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth",
            "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml",
        ),
        source="huggingface",
    ),
    "yingmusic": ModelAsset(
        name="yingmusic",
        repository="GiantAILab/YingMusic-SVC",
        revision="da6b73938afeb7ede4c8d93ef007af2abb04ef49",
        license="CC-BY-NC-4.0",
        size_bytes=2_026_758_194,
        files=("YingMusic-SVC-full.pt", "bs_roformer.ckpt"),
        source="huggingface",
    ),
    "ecapa": ModelAsset(
        name="ecapa",
        repository="speechbrain/spkrec-ecapa-voxceleb",
        revision="0f99f2d0ebe89ac095bcc5903c4dd8f72b367286",
        license="Apache-2.0",
        size_bytes=177_636_063,
        files=(
            "embedding_model.ckpt",
            "classifier.ckpt",
            "hyperparams.yaml",
            "config.json",
            "mean_var_norm_emb.ckpt",
            "label_encoder.txt",
        ),
        source="huggingface",
    ),
    "wavlm": ModelAsset(
        name="wavlm",
        repository="microsoft/wavlm-base-plus-sv",
        revision="feb593a6c23c1cc3d9510425c29b0a14d2b07b1e",
        license="Official UniSpeech license",
        size_bytes=809_026_961,
        files=(
            "pytorch_model.bin",
            "config.json",
            "preprocessor_config.json",
        ),
        source="huggingface",
    ),
    "separator": ModelAsset(
        name="separator",
        repository="nomadkaraoke/python-audio-separator",
        revision="model-configs",
        license="MIT",
        size_bytes=639_331_213,
        files=(
            "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
            "model_bs_roformer_ep_317_sdr_12.9755.yaml",
        ),
        source="github-release",
        sha256="5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa",
        config_sha256="2bfdd16c656bd9519aba757cc4f8834b7ede675eb1e00ec4772d74ae1c41af7f",
    ),
    "dnsmos": ModelAsset(
        name="dnsmos",
        repository="microsoft/DNS-Challenge",
        revision="785ab12275d5cf9341c5e946b0eee9f8825ece3b",
        license="MIT",
        size_bytes=967_063,
        files=("model_v8.onnx", "sig_bak_ovr.onnx"),
        source="github",
        sha256="9246480c58567bc6affd4200938e77eef49468c8bc7ed3776d109c07456f6e91",
        config_sha256="269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd",
    ),
}


def model_size_gib(size_bytes: int) -> float:
    return size_bytes / (1024 ** 3)

