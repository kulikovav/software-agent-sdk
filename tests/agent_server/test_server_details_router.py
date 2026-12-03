"""Tests for the server details router, including the /ready endpoint."""

import asyncio

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

import openhands.agent_server.server_details_router as sdr
from openhands.agent_server.api import create_app
from openhands.agent_server.config import Config, load_config


@pytest.fixture(autouse=True)
def reset_initialization_state():
    """Reset the asyncio.Event between tests to avoid state leakage."""
    sdr._initialization_complete = asyncio.Event()
    yield
    sdr._initialization_complete = asyncio.Event()


@pytest.fixture
def client():
    app = create_app(Config(static_files_path=None))
    return TestClient(app)


def test_alive_and_health_return_ok_status(client):
    """The liveness and health checks should share the same JSON payload."""
    for endpoint in ("/alive", "/health"):
        response = client.get(endpoint)
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


def test_ingress_can_serve_settings_without_running_conversations(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("OH_PERSISTENCE_DIR", str(tmp_path))
    monkeypatch.setenv("OH_CONVERSATION_EXECUTION_ENABLED", "false")
    config = load_config(tmp_path / "unused.json").model_copy(
        update={
            "app_backend_public_url": "https://ingress.example",
            "enable_vscode": False,
            "preload_tools": False,
            "conversations_path": tmp_path / "conversations",
            "bash_events_dir": tmp_path / "bash",
        }
    )
    with TestClient(create_app(config)) as client:
        info = client.get("/server_info").json()
        assert "conversation_execution_disabled_v1" in info["capabilities"]
        # The bridge serves the Canvas extensions page; it is not execution.
        assert "canvas_app_backend_bridge_v1" in info["capabilities"]
        assert client.get("/api/settings").is_success
        assert client.get("/api/conversations/search").json()["items"] == []
        response = client.post(
            "/api/conversations",
            json={
                "workspace": {"working_dir": str(tmp_path)},
                "agent_profile_id": "11111111-1111-4111-8111-111111111111",
            },
        )
        assert response.status_code == 403, response.text
        # Server-level routes execute in this process even when no
        # conversation runs, so the control plane refuses them too.
        assert (
            client.post(
                "/api/bash/execute_bash_command", json={"command": "echo hi"}
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/file/create_directory",
                params={"path": str(tmp_path / "created")},
            ).status_code
            == 403
        )
        assert client.get("/api/vscode/url").status_code == 403
        assert client.get("/api/conversations/search").json()["items"] == []


def test_unknown_agent_profile_creates_no_conversation(tmp_path, monkeypatch):
    """The verify probe is safe on a misconfigured execution-enabled server.

    verify.yml starts a conversation on the ingress with a profile id that
    does not exist. That request must fail before any conversation record is
    written, so a failed control-plane check cannot create one.
    """
    monkeypatch.setenv("OH_PERSISTENCE_DIR", str(tmp_path))
    config = load_config(tmp_path / "unused.json").model_copy(
        update={
            "enable_vscode": False,
            "preload_tools": False,
            "conversations_path": tmp_path / "conversations",
            "bash_events_dir": tmp_path / "bash",
        }
    )
    with TestClient(create_app(config)) as client:
        response = client.post(
            "/api/conversations",
            json={
                "workspace": {"working_dir": str(tmp_path)},
                "agent_profile_id": "11111111-1111-4111-8111-111111111111",
            },
        )
        assert response.status_code == 404, response.text
        assert client.get("/api/conversations/search").json()["items"] == []


def test_ready_returns_503_before_init(client):
    """The /ready endpoint should return 503 while initialization is not complete."""
    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json()["status"] == "initializing"


def test_ready_returns_200_after_init(client):
    """The /ready endpoint should return 200 after mark_initialization_complete()."""
    sdr.mark_initialization_complete()
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"


def test_ready_resets_after_new_event(client):
    """After resetting the event, /ready should return 503 again."""
    sdr.mark_initialization_complete()
    assert client.get("/ready").status_code == 200

    # Simulate a reset (e.g. for testing)
    sdr._initialization_complete = asyncio.Event()
    response = client.get("/ready")
    assert response.status_code == 503


def test_server_info_reports_usable_tools(client, monkeypatch: pytest.MonkeyPatch):
    """/server_info should expose the registry-filtered usable tool list."""
    monkeypatch.setattr(
        sdr,
        "list_usable_tools",
        lambda: ["terminal", "file_editor"],
    )

    response = client.get("/server_info")

    assert response.status_code == 200
    assert response.json()["usable_tools"] == ["terminal", "file_editor"]


def test_server_info_leaves_out_browser_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
):
    """With enable_browser=False, usable_tools agrees with the catalog."""
    monkeypatch.setattr(
        sdr,
        "list_usable_tools",
        lambda: ["terminal", "browser_tool_set", "file_editor"],
    )
    client = TestClient(
        create_app(Config(static_files_path=None, enable_browser=False))
    )

    response = client.get("/server_info")

    assert response.status_code == 200
    assert response.json()["usable_tools"] == ["terminal", "file_editor"]


def test_server_info_browser_follows_configured_availability(
    monkeypatch: pytest.MonkeyPatch,
):
    """A config-fixed browser availability overrides the process probe."""
    monkeypatch.setattr(sdr, "list_usable_tools", lambda: ["terminal"])
    monkeypatch.setattr(
        sdr, "list_registered_tools", lambda: ["terminal", "browser_tool_set"]
    )

    assert sdr.build_server_info(browser_available=None).usable_tools == ["terminal"]
    assert sdr.build_server_info(browser_available=True).usable_tools == [
        "terminal",
        "browser_tool_set",
    ]
    assert sdr.build_server_info(browser_available=False).usable_tools == ["terminal"]


def test_server_info_reports_credential_binding_probe(client):
    response = client.get("/server_info")

    assert response.status_code == 200
    payload = response.json()
    assert {
        "profile_secret_scope_v1",
        "profile_persona_v1",
        "credential_binding_v1",
        "credential_binding_readiness_probe_v1",
        "credential_binding_activation_guard_v1",
        "conversation_runtime_routes_v1",
        "agent_launch_pipeline_v1",
        "profile_public_skills_v1",
        "conversation_model_router_routes_v1",
        "conversation_configuration_additions_v1",
        "conversation_mcp_install_v1",
        "conversation_budget_v1",
        "conversation_repositories_v1",
    } <= set(payload["capabilities"])
    assert payload["conversation_runtime"] == "local"


def test_server_info_reports_configured_app_backend_bridge():
    app = create_app(
        Config(
            static_files_path=None,
            app_backend_public_url="https://apps.example.test",
        )
    )
    with TestClient(app) as bridge_client:
        payload = bridge_client.get("/server_info").json()

    assert payload["app_backend_ingress_url"] == "https://apps.example.test"
    assert "canvas_app_backend_bridge_v1" in payload["capabilities"]


def test_server_info_omits_unconfigured_app_backend_bridge(client):
    payload = client.get("/server_info").json()

    assert payload["app_backend_ingress_url"] is None
    assert "canvas_app_backend_bridge_v1" not in payload["capabilities"]


def test_server_info_reports_configured_conversation_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("OH_PERSISTENCE_DIR", str(tmp_path / "persistence"))
    app = create_app(
        Config(
            static_files_path=None,
            conversation_runtime="docker",
            conversations_path=tmp_path / "conversations",
            workspace_path=tmp_path / "workspaces",
            secret_key=SecretStr("test-key"),
        )
    )
    with TestClient(app) as docker_client:
        assert (
            docker_client.get("/server_info").json()["conversation_runtime"] == "docker"
        )


def test_server_info_reports_a_governed_conversation_runtime():
    info = sdr.build_server_info("openshell")

    assert info.conversation_runtime == "openshell"
    assert "governed_conversation_runtime_v1" in info.capabilities


def test_server_info_reports_runtime_timeout_cap(
    client,
    monkeypatch: pytest.MonkeyPatch,
):
    """/server_info should expose the idle-derived terminal timeout cap."""
    monkeypatch.setenv("OH_RUNTIME_IDLE_TIMEOUT_SECONDS", "1200")

    response = client.get("/server_info")

    assert response.status_code == 200
    payload = response.json()
    assert payload["runtime_idle_timeout_seconds"] == 1200
    assert payload["max_foreground_terminal_timeout_seconds"] == 1080


def test_server_info_advertises_profile_secret_enforcement(client):
    response = client.get("/server_info")
    assert response.status_code == 200
    assert "profile_secret_scope_v1" in response.json()["capabilities"]


def test_server_info_advertises_tool_catalog_and_draft_materialize(client):
    capabilities = client.get("/server_info").json()["capabilities"]
    assert "tool_catalog_v1" in capabilities
    assert "agent_profile_draft_materialize_v1" in capabilities


def test_server_info_advertises_plugin_starts(client):
    capabilities = client.get("/server_info").json()["capabilities"]
    assert "conversation_plugins_v1" in capabilities


def test_server_info_advertises_bundle_delivery_only_with_a_sandbox():
    """A bundle must run in a sandbox, so a local server never advertises it."""
    assert "automation_bundle_v1" in sdr.build_server_info("openshell").capabilities
    assert "automation_bundle_v1" in sdr.build_server_info("docker").capabilities
    assert "automation_bundle_v1" not in sdr.build_server_info("local").capabilities
