import os
from huggingface_hub import hf_hub_download


def _default_cache_dir():
    if "SEEDVC_CHECKPOINTS_DIR" in os.environ:
        return os.environ["SEEDVC_CHECKPOINTS_DIR"]
    if os.path.isdir("/content") and os.path.abspath(".").startswith("/content/drive"):
        return "/content/seedvc_checkpoints"
    return "./checkpoints"


def load_custom_model_from_hf(repo_id, model_filename="pytorch_model.bin", config_filename=None):
    cache_dir = _default_cache_dir()
    os.makedirs(cache_dir, exist_ok=True)
    model_path = hf_hub_download(repo_id=repo_id, filename=model_filename, cache_dir=cache_dir)
    if config_filename is None:
        return model_path
    config_path = hf_hub_download(repo_id=repo_id, filename=config_filename, cache_dir=cache_dir)

    return model_path, config_path