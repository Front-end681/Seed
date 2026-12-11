import subprocess
from pathlib import Path

from voice_dataset_factory.compat import build_python312_venv


def test_build_python312_venv_uses_separate_environment(tmp_path: Path) -> None:
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("torch==2.4.0\n", encoding="utf-8")
    commands: list[list[str]] = []

    def runner(
        command: list[str],
        check: bool,
        capture_output: bool,
        text: bool,
    ) -> object:
        assert check is True
        assert capture_output is False
        assert text is True
        commands.append(command)
        return object()

    python = build_python312_venv(
        tmp_path / "venv",
        requirements,
        runner=runner,
    )
    assert python == tmp_path / "venv" / "bin" / "python"
    assert commands[0] == ["uv", "python", "install", "3.12"]
    assert commands[1] == [
        "uv",
        "venv",
        "--python",
        "3.12",
        "--clear",
        str(tmp_path / "venv"),
    ]
    assert commands[2][0:5] == [
        "uv",
        "pip",
        "install",
        "--python",
        str(python),
    ]


def test_build_python312_venv_reports_live_steps(tmp_path: Path) -> None:
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("torch==2.4.0\n", encoding="utf-8")
    messages: list[str] = []

    def runner(
        command: list[str],
        check: bool,
        capture_output: bool,
        text: bool,
    ) -> object:
        return object()

    build_python312_venv(
        tmp_path / "venv",
        requirements,
        runner=runner,
        progress=messages.append,
    )
    assert any("Installing managed Python 3.12" in message for message in messages)
    assert any("Creating Python 3.12 venv" in message for message in messages)
    assert any("Installing Seed-VC requirements" in message for message in messages)


def test_build_python312_venv_reports_uv_stderr(tmp_path: Path) -> None:
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("torch==2.4.0\n", encoding="utf-8")

    def runner(
        command: list[str],
        check: bool,
        capture_output: bool,
        text: bool,
    ) -> object:
        raise subprocess.CalledProcessError(
            2,
            command,
            output=b"stdout detail",
            stderr=b"stderr detail",
        )

    try:
        build_python312_venv(
            tmp_path / "venv",
            requirements,
            runner=runner,
        )
    except RuntimeError as exc:
        assert "stderr detail" in str(exc)
    else:
        raise AssertionError("uv failure did not surface")
