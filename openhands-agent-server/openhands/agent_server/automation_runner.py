"""Run an automation bundle once, with no Agent Server and no conversation.

The governed runner image gets one job at a time and a hard deadline. This
module stages the bundle into a fresh private directory, runs its setup script
and then its entrypoint there, and returns a typed result. It never starts a
conversation, listens on a socket, or resolves a secret: the caller supplies
the environment, and the caller persists what it needs from the workspace
before deleting it.

"""

from __future__ import annotations

import argparse
import json
import math
import os
import selectors
import signal
import subprocess
import tempfile
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final

from openhands._internal.automation_bundle import (
    AUTOMATION_BUNDLE_MAX_ARCHIVE_BYTES,
    AutomationBundle,
)
from openhands._internal.files import atomic_write_text
from openhands._internal.launch_error import AgentLaunchError
from openhands.agent_server.automation_bundle import (
    automation_bundle_command,
    prepare_automation_bundle,
)


DEFAULT_MAX_OUTPUT_BYTES: Final[int] = 1024 * 1024
_READ_CHUNK_BYTES: Final[int] = 64 * 1024
_JOB_DIRECTORY_PREFIX: Final[str] = "automation-run-"
_INPUT_LIMIT: Final[int] = (AUTOMATION_BUNDLE_MAX_ARCHIVE_BYTES * 4 // 3) + 1024**2
_OPENSHELL_TRUST_ENV: Final[tuple[str, ...]] = (
    "CURL_CA_BUNDLE",
    "DENO_CERT",
    "GIT_SSL_CAINFO",
    "NODE_EXTRA_CA_CERTS",
    "REQUESTS_CA_BUNDLE",
    "SSL_CERT_FILE",
)


class AutomationRunStatus(StrEnum):
    """How a run ended.

    ``PREPARATION_FAILED``: the bundle never reached its entrypoint.
    ``EXITED``: the setup-then-entrypoint command finished; ``exit_code`` says
    how. ``TIMED_OUT``: the deadline killed the process group.
    """

    PREPARATION_FAILED = "preparation_failed"
    EXITED = "exited"
    TIMED_OUT = "timed_out"


@dataclass(frozen=True)
class AutomationRunResult:
    """What one bundle run produced.

    ``workspace`` is the private directory the bundle was extracted into. It
    outlives the run so the caller can persist files from it, then delete it.

    ``stdout`` and ``stderr`` keep at most ``max_output_bytes`` each, decoded
    as UTF-8 with replacement. A stream that wrote more keeps its first bytes
    and sets its ``*_truncated`` flag. ``error`` is set only when the bundle
    could not be prepared; it never names an archive member.
    """

    status: AutomationRunStatus
    workspace: Path
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    error: str | None = None


@dataclass
class _CapturedOutput:
    stdout: bytes
    stderr: bytes
    stdout_truncated: bool
    stderr_truncated: bool


def run_automation_bundle(
    bundle: AutomationBundle,
    workspace_root: str | Path,
    *,
    timeout_seconds: float,
    env: Mapping[str, str] | None = None,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    redact_values: tuple[str, ...] = (),
) -> AutomationRunResult:
    """Stage ``bundle`` under ``workspace_root`` and run it once.

    The directory name is generated here, so a bundle can neither choose it
    nor reuse another job's. The setup script and the entrypoint both run with
    that directory as their working directory. Only the runner's standard
    environment and the supplied ``env`` reach the child.

    Blocks until the run ends, so a caller on an event loop runs it in a
    worker thread. Raises ``ValueError`` for a non-positive deadline or output
    cap; every other bundle problem comes back as a ``PREPARATION_FAILED``
    result.
    """
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be finite and greater than zero")
    if max_output_bytes <= 0:
        raise ValueError("max_output_bytes must be greater than zero")

    root = Path(workspace_root)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix=_JOB_DIRECTORY_PREFIX, dir=root))
    try:
        prepare_automation_bundle(bundle, workspace)
        command = automation_bundle_command(bundle)
    except AgentLaunchError as error:
        return AutomationRunResult(
            status=AutomationRunStatus.PREPARATION_FAILED,
            workspace=workspace,
            error=str(error),
        )

    try:
        process = _start(command, workspace, env)
    except (OSError, ValueError):
        return AutomationRunResult(
            status=AutomationRunStatus.PREPARATION_FAILED,
            workspace=workspace,
            error="Could not start the automation entrypoint",
        )
    try:
        output, timed_out = _read_until_exit_or_deadline(
            process,
            timeout_seconds=timeout_seconds,
            max_output_bytes=max_output_bytes,
        )
        exit_code = process.returncode
    except BaseException:
        _kill_process_group(process)
        raise
    finally:
        assert process.stdout is not None and process.stderr is not None
        process.stdout.close()
        process.stderr.close()

    return AutomationRunResult(
        status=(
            AutomationRunStatus.TIMED_OUT if timed_out else AutomationRunStatus.EXITED
        ),
        workspace=workspace,
        exit_code=None if timed_out else exit_code,
        stdout=_output_text(output.stdout, redact_values),
        stderr=_output_text(output.stderr, redact_values),
        stdout_truncated=output.stdout_truncated,
        stderr_truncated=output.stderr_truncated,
    )


def _output_text(output: bytes, secrets: tuple[str, ...]) -> str:
    for secret in secrets:
        value = secret.encode()
        if not value:
            continue
        output = output.replace(value, b"[redacted]")
    return output[:DEFAULT_MAX_OUTPUT_BYTES].decode("utf-8", errors="replace")


def _start(
    command: str,
    workspace: Path,
    env: Mapping[str, str] | None,
) -> subprocess.Popen[bytes]:
    """Start the setup-then-entrypoint command in its own process group."""
    trust_env = {
        name: os.environ[name] for name in _OPENSHELL_TRUST_ENV if name in os.environ
    }
    process_env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        **(env or {}),
        # OpenShell injects per-sandbox trust for its mediated HTTPS routes.
        **trust_env,
        "HOME": str(workspace),
        "TMPDIR": str(workspace),
        "WORKSPACE_BASE": str(workspace),
    }
    return subprocess.Popen(
        ["/bin/bash", "-c", command],
        cwd=workspace,
        env=process_env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )


def _read_until_exit_or_deadline(
    process: subprocess.Popen[bytes],
    *,
    timeout_seconds: float,
    max_output_bytes: int,
) -> tuple[_CapturedOutput, bool]:
    """Read both pipes until EOF or the deadline, killing the group on it."""
    assert process.stdout is not None and process.stderr is not None
    stdout_fd = process.stdout.fileno()
    stderr_fd = process.stderr.fileno()
    fds = (stdout_fd, stderr_fd)
    buffers = {fd: bytearray() for fd in fds}
    over_cap = {fd: False for fd in fds}
    at_eof: set[int] = set()
    deadline = time.monotonic() + timeout_seconds
    timed_out = False

    selector = selectors.DefaultSelector()
    for fd in fds:
        selector.register(fd, selectors.EVENT_READ)
    try:
        while len(at_eof) < len(fds):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            events = selector.select(timeout=remaining)
            if not events:
                timed_out = True
                break
            for key, _ in events:
                fd = key.fd
                chunk = os.read(fd, _READ_CHUNK_BYTES)
                if not chunk:
                    at_eof.add(fd)
                    selector.unregister(fd)
                    continue
                _keep(buffers[fd], over_cap, fd, chunk, max_output_bytes)
    finally:
        selector.close()

    if not timed_out:
        try:
            process.wait(timeout=max(deadline - time.monotonic(), 0))
        except subprocess.TimeoutExpired:
            timed_out = True
    if timed_out:
        _kill_process_group(process)
        # Do not wait for EOF here. A descendant can retain the pipe after
        # leaving the process group.
        for fd in fds:
            if fd not in at_eof:
                _drain_stopped(fd, buffers, over_cap, max_output_bytes)

    return (
        _CapturedOutput(
            stdout=bytes(buffers[stdout_fd]),
            stderr=bytes(buffers[stderr_fd]),
            stdout_truncated=over_cap[stdout_fd],
            stderr_truncated=over_cap[stderr_fd],
        ),
        timed_out,
    )


def _keep(
    buffer: bytearray,
    over_cap: dict[int, bool],
    fd: int,
    chunk: bytes,
    max_output_bytes: int,
) -> None:
    """Append the chunk's first bytes that still fit and record any overflow."""
    room = max(max_output_bytes - len(buffer), 0)
    buffer += chunk[:room]
    if len(chunk) > room:
        over_cap[fd] = True


def _drain_stopped(
    fd: int,
    buffers: dict[int, bytearray],
    over_cap: dict[int, bool],
    max_output_bytes: int,
) -> None:
    os.set_blocking(fd, False)
    for _ in range(16):
        try:
            chunk = os.read(fd, _READ_CHUNK_BYTES)
        except BlockingIOError:
            return
        if not chunk:
            return
        _keep(buffers[fd], over_cap, fd, chunk, max_output_bytes)


def _kill_process_group(process: subprocess.Popen[bytes]) -> None:
    """Kill the process group, then reap the direct child."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one staged automation bundle.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--timeout", type=float, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and greater than zero")

    deadline = time.monotonic() + args.timeout
    staged = args.root / "bundle.json"
    ready = args.root / "ready"
    started = args.root / "started"
    output = args.root / "result.json"
    while not ready.is_file():
        if time.monotonic() >= deadline:
            return _write_result(output, AutomationRunStatus.TIMED_OUT)
        time.sleep(0.1)

    try:
        started.touch(mode=0o600, exist_ok=False)
    except FileExistsError:
        return 125

    try:
        with staged.open("rb") as source:
            raw = source.read(_INPUT_LIMIT + 1)
        if len(raw) > _INPUT_LIMIT:
            raise ValueError
        envelope = json.loads(raw)
        bundle = AutomationBundle.model_validate(envelope)
        secret_names = envelope.get("job_secret_names", [])
        if (
            bundle.secret_env
            or not isinstance(secret_names, list)
            or any(
                not isinstance(name, str) or name not in bundle.env
                for name in secret_names
            )
        ):
            raise ValueError
        staged.unlink()
    except (OSError, ValueError):
        return _write_result(output, AutomationRunStatus.PREPARATION_FAILED)

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return _write_result(output, AutomationRunStatus.TIMED_OUT)
    result = run_automation_bundle(
        bundle,
        args.root,
        timeout_seconds=remaining,
        env=bundle.env,
        redact_values=tuple(bundle.env[name] for name in secret_names),
    )
    payload = asdict(result)
    del payload["workspace"]
    atomic_write_text(output, json.dumps(payload))
    if result.exit_code is not None:
        return result.exit_code if result.exit_code >= 0 else 128 - result.exit_code
    return 124 if result.status == AutomationRunStatus.TIMED_OUT else 125


def _write_result(output: Path, status: AutomationRunStatus) -> int:
    atomic_write_text(output, json.dumps({"status": status, "exit_code": None}))
    return 124 if status == AutomationRunStatus.TIMED_OUT else 125


if __name__ == "__main__":
    raise SystemExit(main())
