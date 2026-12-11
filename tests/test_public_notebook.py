import json
from pathlib import Path


def test_public_notebook_has_three_ordered_cells() -> None:
    notebook = json.loads(
        (Path(__file__).parents[1] / "VoiceFactory_Public.ipynb").read_text(
            encoding="utf-8"
        )
    )
    assert len(notebook["cells"]) == 3
    first = "".join(notebook["cells"][0]["source"])
    second = "".join(notebook["cells"][1]["source"])
    third = "".join(notebook["cells"][2]["source"])
    assert "drive.mount" in first
    assert "PUBLIC_REPO_URL" in second
    assert "ROOT / 'repos' / 'Seed_Public'" in second
    assert "ROOT / 'repos' / 'seed-vc'" in second
    assert "subprocess.run(download_command" in second
    assert "Starting model cache setup" in second
    assert "Installing {package}..." in second
    assert "Completed {package}." in second
    assert "voxcpm2" in second
    assert "gradio_app import launch" in third
    assert "share=True" in third
