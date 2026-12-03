"""Tests for the one-shot bundle runner that runs without an Agent Server.

The runner is the core the governed job adapter calls inside a fresh sandbox:
stage, run setup, run the entrypoint, and report a truthful status. These
tests drive it through its public function with synthetic bundles.
"""

import base64
import io
import json
import shlex
import subprocess
import sys
import tarfile
import time

import pytest

from openhands.agent_server.automation_runner import (
    AutomationRunStatus,
    run_automation_bundle,
)
from openhands.sdk.conversation.request import AutomationBundle


Member = tuple[tarfile.TarInfo, bytes]
PYTHON = shlex.quote(sys.executable)


def test_runner_import_leaves_the_agent_sdk_unloaded():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import openhands.agent_server.automation_runner; "
            "assert 'openhands.sdk' not in sys.modules",
        ],
        check=True,
        timeout=30,
    )


def _file(name: str, content: bytes) -> Member:
    member = tarfile.TarInfo(name)
    member.size = len(content)
    member.mode = 0o644
    return member, content


def _archive(members: list[Member]) -> str:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for member, content in members:
            tar.addfile(member, io.BytesIO(content))
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _bundle(
    members: list[Member] | None = None,
    *,
    entrypoint: str = "true",
    setup_script_path: str | None = None,
    config: dict | None = None,
) -> AutomationBundle:
    return AutomationBundle(
        entrypoint=entrypoint,
        setup_script_path=setup_script_path,
        config=config if config is not None else {},
        tarball_b64=_archive(members or []),
    )


def _run(
    bundle: AutomationBundle,
    workspace_root,
    *,
    timeout_seconds: float = 30,
    env: dict[str, str] | None = None,
    max_output_bytes: int = 1024 * 1024,
):
    return run_automation_bundle(
        bundle,
        workspace_root,
        timeout_seconds=timeout_seconds,
        env=env,
        max_output_bytes=max_output_bytes,
    )


def test_setup_then_entrypoint_run_in_the_extracted_root_and_report_streams(
    tmp_path,
):
    root = tmp_path / "jobs"
    bundle = _bundle(
        [
            _file("setup.sh", b'echo "setup" > setup-ran.txt\necho from-setup\n'),
            _file(
                "main.py",
                b"import sys\n"
                b"from pathlib import Path\n"
                b'print("saw " + Path("setup-ran.txt").read_text().strip())\n'
                b'sys.stderr.write("to-stderr\\n")\n',
            ),
        ],
        entrypoint=f"{PYTHON} main.py",
        setup_script_path="setup.sh",
    )

    result = _run(bundle, root)

    assert result.status is AutomationRunStatus.EXITED
    assert result.exit_code == 0
    assert result.stdout == "from-setup\nsaw setup\n"
    assert result.stderr == "to-stderr\n"
    assert result.stdout_truncated is False
    assert result.stderr_truncated is False
    assert result.error is None
    assert result.workspace.parent == root
    assert (result.workspace / "config.json").exists()


def test_a_nonzero_exit_is_reported_with_its_code(tmp_path):
    result = _run(_bundle(entrypoint="exit 7"), tmp_path / "jobs")

    assert result.status is AutomationRunStatus.EXITED
    assert result.exit_code == 7
    assert result.stdout == ""
    assert result.stderr == ""


def test_a_command_bash_cannot_find_is_a_truthful_exit(tmp_path):
    result = _run(
        _bundle(entrypoint="definitely-not-an-installed-command"), tmp_path / "jobs"
    )

    assert result.status is AutomationRunStatus.EXITED
    assert result.exit_code == 127
    assert "not found" in result.stderr


def test_a_broken_bundle_fails_before_its_entrypoint_runs(tmp_path):
    root = tmp_path / "jobs"
    bundle = AutomationBundle(
        entrypoint="touch ran.txt",
        config={},
        tarball_b64="not base64!",
    )

    result = _run(bundle, root)

    assert result.status is AutomationRunStatus.PREPARATION_FAILED
    assert result.exit_code is None
    assert result.stdout == ""
    assert result.stderr == ""
    assert result.error is not None and "base64" in result.error
    assert result.workspace.parent == root
    assert not (result.workspace / "ran.txt").exists()


def test_an_unsafe_archive_member_fails_preparation_and_escapes_nothing(tmp_path):
    root = tmp_path / "jobs"
    bundle = _bundle(
        [_file("../escaped.txt", b"owned\n")],
        entrypoint="touch ran.txt",
    )

    result = _run(bundle, root)

    assert result.status is AutomationRunStatus.PREPARATION_FAILED
    assert result.error is not None and "unsafe path" in result.error
    assert not (result.workspace / "ran.txt").exists()
    assert not (root / "escaped.txt").exists()
    assert not (tmp_path / "escaped.txt").exists()


def test_a_setup_script_outside_the_archive_fails_preparation(tmp_path):
    result = _run(_bundle(setup_script_path="../outside.sh"), tmp_path / "jobs")

    assert result.status is AutomationRunStatus.PREPARATION_FAILED
    assert result.error is not None and "setup script path" in result.error


def test_the_deadline_stops_the_entrypoint_and_its_children(tmp_path):
    root = tmp_path / "jobs"
    bundle = _bundle(
        [
            _file(
                "child.py",
                b"import time\n"
                b"while True:\n"
                b'    with open("alive.txt", "a") as f:\n'
                b'        f.write("x")\n'
                b"    time.sleep(0.05)\n",
            ),
            _file(
                "main.py",
                b"import subprocess\n"
                b"import sys\n"
                b"import time\n"
                b"from pathlib import Path\n"
                b'child = subprocess.Popen([sys.executable, "child.py"])\n'
                b'while not Path("alive.txt").exists():\n'
                b"    time.sleep(0.01)\n"
                b'print("started", flush=True)\n'
                b"time.sleep(60)\n",
            ),
        ],
        entrypoint=f"{PYTHON} main.py",
    )

    result = _run(bundle, root, timeout_seconds=2)

    assert result.status is AutomationRunStatus.TIMED_OUT
    assert result.exit_code is None
    assert result.stdout == "started\n"
    alive = result.workspace / "alive.txt"
    written = alive.stat().st_size
    assert written > 0
    time.sleep(0.5)
    assert alive.stat().st_size == written


def test_each_stream_keeps_its_first_bytes_and_flags_the_overflow(tmp_path):
    bundle = _bundle(
        [
            _file(
                "main.py",
                b"import sys\n"
                b'sys.stdout.write("a" * 4_000_000)\n'
                b'sys.stderr.write("b" * 4_000_000)\n',
            )
        ],
        entrypoint=f"{PYTHON} main.py",
    )

    result = _run(bundle, tmp_path / "jobs", max_output_bytes=100)

    assert result.status is AutomationRunStatus.EXITED
    assert result.exit_code == 0
    assert result.stdout == "a" * 100
    assert result.stderr == "b" * 100
    assert result.stdout_truncated is True
    assert result.stderr_truncated is True


def test_output_that_is_not_utf8_does_not_fail_the_run(tmp_path):
    bundle = _bundle(
        [
            _file(
                "main.py", b'import sys\nsys.stdout.buffer.write(b"\\xff\\xfe hello")\n'
            )
        ],
        entrypoint=f"{PYTHON} main.py",
    )

    result = _run(bundle, tmp_path / "jobs")

    assert result.status is AutomationRunStatus.EXITED
    assert result.exit_code == 0
    assert result.stdout == "\ufffd\ufffd hello"


def test_two_jobs_get_separate_workspaces_and_files_survive_the_run(tmp_path):
    root = tmp_path / "jobs"
    writer = _bundle(
        [
            _file(
                "main.py",
                b'from pathlib import Path\nPath("secret.txt").write_text("job one")\n',
            )
        ],
        entrypoint=f"{PYTHON} main.py",
    )
    reader = _bundle(
        [_file("main.py", b'import os\nprint(sorted(os.listdir(".")))\n')],
        entrypoint=f"{PYTHON} main.py",
    )

    first = _run(writer, root)
    second = _run(reader, root)

    assert first.workspace != second.workspace
    assert (first.workspace / "secret.txt").read_text() == "job one"
    assert "secret.txt" not in second.stdout


def test_the_caller_env_reaches_the_entrypoint_without_server_credentials(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("SESSION_API_KEY", "server-key")
    bundle = _bundle(
        [
            _file(
                "main.py",
                b"import os\n"
                b'print(os.environ.get("AUTOMATION_EVENT"))\n'
                b'print("leaked" if "SESSION_API_KEY" in os.environ else "clean")\n',
            )
        ],
        entrypoint=f"{PYTHON} main.py",
    )

    result = _run(bundle, tmp_path / "jobs", env={"AUTOMATION_EVENT": "cron"})

    assert result.status is AutomationRunStatus.EXITED
    assert result.stdout == "cron\nclean\n"


def test_openshell_trust_reaches_setup_and_entrypoint(tmp_path, monkeypatch):
    monkeypatch.setenv("SSL_CERT_FILE", "/etc/openshell-tls/ca-bundle.pem")
    bundle = _bundle(
        [_file("setup.sh", b'printf "%s" "$SSL_CERT_FILE" > ca-from-setup\n')],
        setup_script_path="setup.sh",
        entrypoint=(
            'test "$SSL_CERT_FILE" = "$(cat ca-from-setup)" && echo "$SSL_CERT_FILE"'
        ),
    )

    result = _run(bundle, tmp_path / "jobs", env={"SSL_CERT_FILE": "/caller.pem"})

    assert result.exit_code == 0
    assert result.stdout == "/etc/openshell-tls/ca-bundle.pem\n"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout_seconds": 0},
        {"timeout_seconds": -1},
        {"timeout_seconds": 10, "max_output_bytes": 0},
    ],
    ids=["zero-deadline", "negative-deadline", "zero-output-cap"],
)
def test_a_run_without_a_deadline_or_output_room_is_refused(tmp_path, kwargs):
    with pytest.raises(ValueError):
        run_automation_bundle(_bundle(), tmp_path / "jobs", **kwargs)


def test_staged_runner_reports_result_and_does_not_run_twice(tmp_path):
    (tmp_path / "bundle.json").write_text(
        _bundle(entrypoint="echo out; echo err >&2; exit 23").model_dump_json()
    )
    (tmp_path / "ready").touch()
    command = [
        sys.executable,
        "-m",
        "openhands.agent_server.automation_runner",
        "--root",
        str(tmp_path),
        "--timeout",
        "15",
    ]

    first = subprocess.run(command, check=False, capture_output=True, timeout=20)
    output = tmp_path / "result.json"
    original = output.read_bytes()
    result = json.loads(original)

    assert first.returncode == 23
    assert result["status"] == "exited"
    assert result["exit_code"] == 23
    assert result["stdout"] == "out\n"
    assert result["stderr"] == "err\n"

    (tmp_path / "bundle.json").write_text(
        _bundle(entrypoint="exit 1").model_dump_json()
    )
    repeated = subprocess.run(command, check=False, capture_output=True, timeout=20)

    assert repeated.returncode == 125
    assert output.read_bytes() == original
