import json
from pathlib import Path


def test_drive_notebook_has_three_cells_and_no_repo_clone() -> None:
    notebook = json.loads(
        (Path(__file__).parents[1] / "VoiceFactory.ipynb").read_text(
            encoding="utf-8"
        )
    )
    assert len(notebook["cells"]) == 3
    first = "".join(notebook["cells"][0]["source"])
    second = "".join(notebook["cells"][1]["source"])
    third = "".join(notebook["cells"][2]["source"])
    assert "drive.mount" in first
    assert "repo_candidates" in second
    assert "https://github.com/Front-end681/Seed.git" not in second
    assert "subprocess.run(download_command" in second
    assert "Starting model cache setup" in second
    assert "Installing {package}..." in second
    assert "Completed {package}." in second
    assert "ROOT / 'repos' / 'seed-vc'" in second
    assert "gradio_app import launch" in third
