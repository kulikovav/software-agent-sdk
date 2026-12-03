import base64
import json
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
from openshell import SandboxRef, SandboxStatusRef
from openshell._proto import openshell_pb2 as pb
from pydantic import SecretStr

from openhands.agent_server.config import Config
from openhands.agent_server.docker_runtime.openshell import jobs as job_module
from openhands.agent_server.docker_runtime.openshell.client import OpenShellGateway
from openhands.agent_server.docker_runtime.openshell.jobs import (
    OpenShellJobs,
    job_router,
)


class Gateway(OpenShellGateway):
    workspace = "default"

    def __init__(self):
        self.sandbox = None
        self.launches = 0

    def create(self, **kwargs):
        assert "expose_port" not in kwargs
        self.launches += 1
        self.sandbox = SandboxRef(
            id="sandbox",
            name=kwargs["name"],
            workspace=self.workspace,
            labels=kwargs["labels"],
            status=SandboxStatusRef(
                phase=pb.SANDBOX_PHASE_READY, current_policy_version=1
            ),
        )
        return self.sandbox

    def get(self, name):
        if self.sandbox is not None and self.sandbox.name == name:
            return self.sandbox
        return None

    def delete(self, name):
        assert self.sandbox is not None and name == self.sandbox.name
        self.sandbox = None


def make_service(tmp_path, monkeypatch, gateway):
    policy = tmp_path / "policy.yaml"
    policy.write_text("version: 1\nfilesystem_policy:\n  read_write: [/sandbox]\n")
    monkeypatch.setattr(job_module, "_STAGING_DIR", tmp_path)
    monkeypatch.setattr(job_module.shutil, "which", lambda _: "/usr/bin/openshell")
    config = Config(
        openshell_cluster="lab",
        openshell_job_image="runner@sha256:" + "a" * 64,
        openshell_job_policy=policy,
        openshell_job_state_dir=tmp_path / "jobs",
    )
    return OpenShellJobs(config, gateway, lambda _: None)


def test_job_result_survives_target_restart_and_sandbox_deletion(tmp_path, monkeypatch):
    gateway = Gateway()
    service = make_service(tmp_path, monkeypatch, gateway)
    transferred = []

    def transfer(args, deadline, download=False):
        if download:
            Path(args[-1]).write_text(
                json.dumps(
                    {
                        "status": "exited",
                        "exit_code": 23,
                        "stdout": "out",
                        "stderr": "err",
                    }
                )
            )
        else:
            transferred.append(args[-1])

    monkeypatch.setattr(service, "_transfer", transfer)
    run_id = uuid4()
    path = f"/api/automation-jobs/{run_id}"
    headers = {"X-Automation-Job-Key": "fixture"}
    bundle = {
        "entrypoint": "exit 23",
        "tarball_b64": base64.b64encode(b"archive").decode(),
    }
    app = FastAPI()
    app.include_router(job_router(service, SecretStr("fixture")))
    with TestClient(app) as client:
        assert (
            client.put(path, json={"bundle": bundle, "timeout_seconds": 20}).status_code
            == 401
        )
        for _ in range(2):
            response = client.put(
                path, headers=headers, json={"bundle": bundle, "timeout_seconds": 20}
            )
            assert response.json()["state"] == "running"
        assert (
            client.put(
                path, headers=headers, json={"bundle": bundle, "timeout_seconds": 21}
            ).status_code
            == 409
        )

    assert gateway.launches == 1
    assert transferred == ["/sandbox/bundle.json", "/sandbox/ready"]
    assert gateway.sandbox is not None
    gateway.sandbox = replace(
        gateway.sandbox,
        status=SandboxStatusRef(
            phase=pb.SANDBOX_PHASE_ERROR,
            current_policy_version=1,
            exit_code=23,
        ),
    )

    service = make_service(tmp_path, monkeypatch, gateway)
    monkeypatch.setattr(service, "_transfer", transfer)
    result = service.inspect(run_id)
    assert result is not None
    assert (result.state, result.exit_code, result.stdout, result.stderr) == (
        "exited",
        23,
        "out",
        "err",
    )
    assert gateway.sandbox is None
    assert not result.cleanup_pending
    assert service.inspect(run_id) == result


def test_cancel_before_start_prevents_launch(tmp_path, monkeypatch):
    gateway = Gateway()
    service = make_service(tmp_path, monkeypatch, gateway)
    run_id = uuid4()
    assert service.cancel(run_id).state == "cancelled"
    request = job_module.JobRequest.model_validate(
        {
            "bundle": {"tarball_b64": "eA==", "entrypoint": "exit 0"},
            "timeout_seconds": 20,
        }
    )
    assert service.start(run_id, request).state == "cancelled"
    assert gateway.launches == 0
