from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

import grpc
from fastapi import APIRouter, Depends, Header, HTTPException, Response
from openshell import SandboxRef
from openshell._proto import openshell_pb2 as pb
from pydantic import BaseModel, Field, SecretStr

from openhands.agent_server.automation_runner import DEFAULT_MAX_OUTPUT_BYTES
from openhands.agent_server.config import Config
from openhands.agent_server.docker_runtime.openshell.client import (
    OpenShellGateway,
    load_sandbox_policy,
)
from openhands.sdk.conversation.request import AutomationBundle
from openhands.sdk.logger import get_logger
from openhands.sdk.utils.files import atomic_write_text


JOB_CAPABILITY = "governed_automation_job_v1"
_OWNER = "openhands.ai/automation-run"
_RESULT_LIMIT = 12 * DEFAULT_MAX_OUTPUT_BYTES + 4096
_EXPIRED_OUTPUT_SECONDS = 24 * 60 * 60
_RECONCILE_INTERVAL = 2
_RECOVERY_GRACE_SECONDS = 60
_MAX_ACTIVE_JOBS = 8
_STAGING_DIR = Path("/dev/shm")
logger = get_logger(__name__)
_FILE_LIMIT_COMMAND = (
    "import os, resource, sys; "
    "n = int(sys.argv[1]); resource.setrlimit(resource.RLIMIT_FSIZE, (n, n)); "
    "os.execv(sys.argv[2], sys.argv[2:])"
)


class JobConflict(Exception):
    pass


class JobUnavailable(Exception):
    pass


class JobRequest(BaseModel):
    bundle: AutomationBundle
    timeout_seconds: int = Field(gt=0, le=86400)


class JobResult(BaseModel):
    state: Literal[
        "running",
        "exited",
        "preparation_failed",
        "timed_out",
        "cancelled",
        "result_unavailable",
    ] = "running"
    exit_code: int | None = Field(default=None, ge=0, le=255)
    stdout: str | None = Field(default=None, max_length=DEFAULT_MAX_OUTPUT_BYTES)
    stderr: str | None = Field(default=None, max_length=DEFAULT_MAX_OUTPUT_BYTES)
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    cleanup_pending: bool = False


class JobRecord(BaseModel):
    fingerprint: str | None = None
    deadline: float = 0
    result: JobResult = Field(default_factory=JobResult)
    finished_at: float | None = None
    launch_requested: bool = False
    sandbox_seen: bool = False
    exit_seen_at: float | None = None


class OpenShellJobs:
    def __init__(
        self,
        config: Config,
        gateway: OpenShellGateway,
        get_secret: Callable[[str], str | None],
    ):
        image, policy, state, cluster = (
            config.openshell_job_image,
            config.openshell_job_policy,
            config.openshell_job_state_dir,
            config.openshell_cluster,
        )
        cli = shutil.which("openshell")
        if (
            image is None
            or not re.fullmatch(r"[^@\s]+@sha256:[a-f0-9]{64}", image)
            or policy is None
            or state is None
            or cluster is None
            or cli is None
            or shutil.which("ssh") is None
            or not _STAGING_DIR.is_dir()
        ):
            raise ValueError(
                "OpenShell jobs need a pinned image, policy, store, CLI, and ssh"
            )
        self.gateway = gateway
        self.image = image
        self.policy = load_sandbox_policy(policy)
        self.cpu = config.openshell_sandbox_cpu
        self.memory = config.openshell_sandbox_memory
        self.root = state
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.cli = [cli, "--gateway", cluster, "--workspace", gateway.workspace]
        self.grants = {
            str(UUID(automation_id)): tuple(names.split())
            for automation_id, names in config.openshell_job_secret_grants.items()
        }
        if any(
            not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name)
            for names in self.grants.values()
            for name in names
        ):
            raise ValueError(
                "An automation job secret grant is not an environment name"
            )
        self.get_secret = get_secret
        self._pending: set[UUID] = set()
        self._active: set[UUID] = set()
        self._admission = threading.Lock()
        self._output_expiry: dict[UUID, float] = {}
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._restore_pending()

    def start_recovery(self) -> None:
        self._stop.clear()
        self._task = asyncio.create_task(self._reconcile())

    async def stop_recovery(self) -> None:
        if self._task is not None:
            self._stop.set()
            await self._task

    def _restore_pending(self) -> None:
        for path in self.root.glob("*.json"):
            try:
                run_id = UUID(hex=path.stem)
                record = self._read(run_id)
                if record is not None and (
                    record.result.state == "running" or record.result.cleanup_pending
                ):
                    self._pending.add(run_id)
                if record is not None:
                    if record.result.state == "running":
                        self._active.add(run_id)
                    self._schedule_output_expiry(run_id, record)
            except (OSError, ValueError):
                logger.warning("Could not read a stored OpenShell automation job")

    async def _reconcile(self) -> None:
        while not self._stop.is_set():
            due = self._pending.copy()
            due.update(
                run_id
                for run_id, expires_at in self._output_expiry.copy().items()
                if expires_at <= time.time()
            )
            for run_id in due:
                if self._stop.is_set():
                    return
                try:
                    await asyncio.to_thread(self.inspect, run_id)
                except (grpc.RpcError, OSError, ValueError, JobConflict):
                    logger.warning(
                        "Could not reconcile OpenShell automation job %s", run_id
                    )
            try:
                await asyncio.wait_for(self._stop.wait(), _RECONCILE_INTERVAL)
            except TimeoutError:
                pass

    @contextmanager
    def _lock(self, run_id: UUID):
        import fcntl

        # Fixed lock stripes bound disk use. A process exit releases its lock.
        with (self.root / f"lock-{run_id.bytes[0]:02x}").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def _read(self, run_id: UUID) -> JobRecord | None:
        try:
            return JobRecord.model_validate_json(self._path(run_id).read_bytes())
        except FileNotFoundError:
            return None

    def _write(self, run_id: UUID, record: JobRecord) -> None:
        atomic_write_text(self._path(run_id), record.model_dump_json())

    def _path(self, run_id: UUID) -> Path:
        return self.root / f"{run_id.hex}.json"

    @staticmethod
    def _name(run_id: UUID) -> str:
        return f"oj-{run_id.hex[:16]}"

    def _sandbox(self, run_id: UUID) -> SandboxRef | None:
        sandbox = self.gateway.get(self._name(run_id))
        if sandbox is not None and sandbox.labels.get(_OWNER) != str(run_id):
            raise JobConflict
        return sandbox

    def start(self, run_id: UUID, request: JobRequest) -> JobResult:
        payload = request.bundle.model_dump_json()
        fingerprint = hashlib.sha256(
            f"{request.timeout_seconds}\0{payload}".encode()
        ).hexdigest()
        with self._lock(run_id):
            record = self._read(run_id)
            if record is not None:
                if record.fingerprint not in (None, fingerprint):
                    raise JobConflict
                return self._inspect(run_id, record)
            record = JobRecord(
                fingerprint=fingerprint,
                deadline=time.time() + request.timeout_seconds,
            )
            with self._admission:
                if len(self._active) >= _MAX_ACTIVE_JOBS:
                    raise JobUnavailable
                self._write(run_id, record)
                self._active.add(run_id)
                self._pending.add(run_id)
            if request.bundle.secret_env or any(
                name in request.bundle.env
                for name in ("SESSION_API_KEY", "OH_SECRET_KEY", "AGENT_SERVER_URL")
            ):
                return self._finish(
                    run_id, record, JobResult(state="preparation_failed")
                )
            context = dict(request.bundle.env)
            automation_id = context.get("AUTOMATION_ID", "")
            secret_names = [
                name for name in ("AUTOMATION_KV_TOKEN",) if name in context
            ]
            for name in self.grants.get(automation_id, ()):
                value = self.get_secret(name)
                if not value or name in context:
                    return self._finish(
                        run_id, record, JobResult(state="preparation_failed")
                    )
                context[name] = value
                secret_names.append(name)
            record.launch_requested = True
            self._write(run_id, record)
            self._launch(run_id, request.timeout_seconds)
            record.sandbox_seen = True
            self._write(run_id, record)
            staged = request.bundle.model_dump()
            staged.update(env=context, job_secret_names=secret_names)
            self._stage(run_id, record, json.dumps(staged))
            return record.result

    def _launch(self, run_id: UUID, timeout_seconds: int) -> None:
        self.gateway.create(
            name=self._name(run_id),
            image=self.image,
            command=[
                "/agent-server/.venv/bin/python",
                "-m",
                "openhands.agent_server.automation_runner",
                "--root",
                "/sandbox",
                "--timeout",
                str(timeout_seconds),
            ],
            environment={
                "OPENHANDS_SUPPRESS_BANNER": "1",
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            },
            labels={_OWNER: str(run_id)},
            provider=None,
            policy=self.policy,
            cpu=self.cpu,
            memory=self.memory,
            request_id=run_id,
        )

    def _stage(self, run_id: UUID, record: JobRecord, payload: str) -> None:
        deadline = min(record.deadline, time.time() + 45)
        while time.time() < deadline:
            sandbox = self._sandbox(run_id)
            if sandbox is not None:
                if sandbox.phase == pb.SANDBOX_PHASE_READY:
                    break
                if sandbox.phase == pb.SANDBOX_PHASE_ERROR:
                    raise JobUnavailable
            time.sleep(0.2)
        else:
            raise JobUnavailable

        with tempfile.TemporaryDirectory(dir=_STAGING_DIR) as staging:
            folder = Path(staging)
            atomic_write_text(folder / "bundle.json", payload)
            (folder / "ready").touch()
            for filename in ("bundle.json", "ready"):
                self._transfer(
                    [
                        "upload",
                        "--no-git-ignore",
                        self._name(run_id),
                        str(folder / filename),
                        f"/sandbox/{filename}",
                    ],
                    deadline,
                )

    def _transfer(
        self, args: list[str], deadline: float, download: bool = False
    ) -> None:
        timeout = min(15, deadline - time.time())
        if timeout <= 0:
            raise JobUnavailable
        command = [*self.cli, "sandbox", *args]
        if download:
            command = [
                sys.executable,
                "-c",
                _FILE_LIMIT_COMMAND,
                str(_RESULT_LIMIT),
                *command,
            ]
        try:
            subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=timeout,
                env={
                    name: os.environ[name]
                    for name in ("HOME", "PATH", "XDG_CONFIG_HOME", "XDG_RUNTIME_DIR")
                    if name in os.environ
                },
            )
        except (OSError, subprocess.SubprocessError):
            raise JobUnavailable from None

    def inspect(self, run_id: UUID) -> JobResult | None:
        with self._lock(run_id):
            record = self._read(run_id)
            return None if record is None else self._inspect(run_id, record)

    def _inspect(self, run_id: UUID, record: JobRecord) -> JobResult:
        if record.result.state != "running":
            if (
                record.finished_at is not None
                and time.time() > record.finished_at + _EXPIRED_OUTPUT_SECONDS
                and (
                    record.result.stdout is not None or record.result.stderr is not None
                )
            ):
                record.result.stdout = record.result.stderr = None
                self._write(run_id, record)
                self._output_expiry.pop(run_id, None)
            return self._cleanup(run_id, record)
        sandbox = self._sandbox(run_id)
        if sandbox is not None and not record.sandbox_seen:
            record.sandbox_seen = True
            self._write(run_id, record)
        if sandbox is not None and sandbox.status.exit_code is not None:
            if record.exit_seen_at is None:
                record.exit_seen_at = time.time()
                self._write(run_id, record)
            try:
                result = self._read_result(run_id, sandbox.status.exit_code)
            except JobUnavailable:
                if time.time() < record.exit_seen_at + _RECOVERY_GRACE_SECONDS:
                    return record.result
                result = JobResult(state="result_unavailable")
            return self._finish(run_id, record, result)
        if sandbox is not None and sandbox.phase == pb.SANDBOX_PHASE_ERROR:
            return self._finish(run_id, record, JobResult(state="preparation_failed"))
        if time.time() >= record.deadline:
            state = "result_unavailable" if sandbox is None else "timed_out"
            return self._finish(run_id, record, JobResult(state=state))
        return record.result

    def _read_result(self, run_id: UUID, exit_code: int) -> JobResult:
        with tempfile.TemporaryDirectory(dir=self.root) as staging:
            destination = Path(staging) / "result.json"
            self._transfer(
                [
                    "download",
                    self._name(run_id),
                    "/sandbox/result.json",
                    str(destination),
                ],
                time.time() + 15,
                download=True,
            )
            try:
                raw = json.loads(destination.read_bytes())
                if not isinstance(raw, dict) or "status" not in raw:
                    raise ValueError
                raw["state"] = raw.pop("status")
                code = raw.get("exit_code")
                if type(code) is int and code < 0:
                    raw["exit_code"] = 128 - code
                result = JobResult.model_validate(raw)
            except (OSError, ValueError):
                raise JobUnavailable from None
        expected = {"timed_out": 124, "preparation_failed": 125}.get(result.state)
        if result.state == "exited" and result.exit_code == exit_code:
            return result
        if expected is not None and result.exit_code is None and expected == exit_code:
            return result
        raise JobUnavailable

    def cancel(self, run_id: UUID) -> JobResult:
        with self._lock(run_id):
            record = self._read(run_id) or JobRecord()
            if record.result.state != "running":
                return self._cleanup(run_id, record)
            return self._finish(run_id, record, JobResult(state="cancelled"))

    def _finish(self, run_id: UUID, record: JobRecord, result: JobResult) -> JobResult:
        record.result = result.model_copy(update={"cleanup_pending": True})
        record.finished_at = time.time()
        self._write(run_id, record)
        self._active.discard(run_id)
        self._schedule_output_expiry(run_id, record)
        self._pending.add(run_id)
        return self._cleanup(run_id, record)

    def _schedule_output_expiry(self, run_id: UUID, record: JobRecord) -> None:
        if record.finished_at is not None and (
            record.result.stdout is not None or record.result.stderr is not None
        ):
            self._output_expiry[run_id] = record.finished_at + _EXPIRED_OUTPUT_SECONDS

    def _cleanup(self, run_id: UUID, record: JobRecord) -> JobResult:
        if not record.result.cleanup_pending:
            self._pending.discard(run_id)
            return record.result
        try:
            sandbox = self._sandbox(run_id)
            if sandbox is not None and sandbox.phase != pb.SANDBOX_PHASE_DELETING:
                self.gateway.delete(sandbox.name)
                sandbox = self._sandbox(run_id)
        except JobConflict:
            sandbox = None
            record.launch_requested = False
        except grpc.RpcError:
            return record.result
        if sandbox is None:
            if (
                record.launch_requested
                and not record.sandbox_seen
                and time.time() < record.deadline + _RECOVERY_GRACE_SECONDS
            ):
                return record.result
            record.result.cleanup_pending = False
            self._write(run_id, record)
            self._pending.discard(run_id)
        return record.result


def job_router(jobs: OpenShellJobs, key: SecretStr) -> APIRouter:
    def authorize(
        token: Annotated[str | None, Header(alias="X-Automation-Job-Key")] = None,
    ) -> None:
        if token is None or not hmac.compare_digest(
            token.encode(), key.get_secret_value().encode()
        ):
            raise HTTPException(status_code=401, detail="Invalid automation job key")

    router = APIRouter(
        prefix="/api/automation-jobs",
        dependencies=[Depends(authorize)],
        include_in_schema=False,
    )

    @router.put("/{run_id}")
    def start(run_id: UUID, request: JobRequest, response: Response) -> JobResult:
        response.headers["Cache-Control"] = "no-store"
        try:
            return jobs.start(run_id, request)
        except JobConflict:
            raise HTTPException(
                status_code=409, detail="Job identity conflict"
            ) from None
        except (JobUnavailable, grpc.RpcError, OSError):
            raise HTTPException(
                status_code=503, detail="Job start could not be verified"
            ) from None

    @router.get("/{run_id}")
    def inspect(run_id: UUID, response: Response) -> JobResult:
        response.headers["Cache-Control"] = "no-store"
        try:
            result = jobs.inspect(run_id)
        except JobConflict:
            raise HTTPException(
                status_code=409, detail="Job identity conflict"
            ) from None
        except (grpc.RpcError, OSError):
            raise HTTPException(
                status_code=503, detail="Job status unavailable"
            ) from None
        if result is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return result

    @router.delete("/{run_id}")
    def cancel(run_id: UUID, response: Response) -> JobResult:
        response.headers["Cache-Control"] = "no-store"
        try:
            result = jobs.cancel(run_id)
            if result.cleanup_pending:
                response.status_code = 202
            return result
        except (grpc.RpcError, OSError):
            raise HTTPException(
                status_code=503, detail="Job cancellation unavailable"
            ) from None

    return router
