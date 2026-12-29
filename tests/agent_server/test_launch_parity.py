"""``materialize`` and a real launch agree, for every agent source."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from openhands.agent_server.api import create_app
from openhands.agent_server.config import Config
from openhands.agent_server.docker_runtime.routers import _strip_governed_mcp
from openhands.agent_server.launch import (
    container_browser_enabled,
    forward_to_runtime,
    launch_source,
    server_launch_stores,
    target_launch_runtime,
)
from openhands.agent_server.persistence import (
    PersistedSettings,
    ServerStores,
)
from openhands.sdk import LLM
from openhands.sdk.conversation.request import (
    AutomationBundle,
    StartConversationRequest,
)
from openhands.sdk.launch import ResolvedLaunch, finalize, preview_launch, resolve
from openhands.sdk.mcp.config import MCPServer
from openhands.sdk.plugin import PluginSource
from openhands.sdk.profiles import OpenHandsAgentProfile
from openhands.sdk.profiles.agent_profile import ProfileVerificationSettings
from openhands.sdk.settings.model import (
    OpenHandsAgentSettings,
    VerificationSettings,
    validate_agent_settings,
)
from openhands.sdk.skills import Skill
from openhands.sdk.subagent.schema import AgentDefinition
from openhands.sdk.utils.cipher import Cipher
from openhands.sdk.workspace import LocalWorkspace, RepoSource
from tests.agent_server.conftest import client_context


CATALOG = [
    Skill(name="alpha", content="a", description="alpha skill"),
    Skill(name="beta", content="b", description="beta skill"),
]


@pytest.fixture
def server(tmp_path, monkeypatch) -> Iterator[TestClient]:
    monkeypatch.setenv("OH_PERSISTENCE_DIR", str(tmp_path / "persistence"))
    config = Config(
        static_files_path=None,
        session_api_keys=[],
        secret_key=SecretStr("parity-key"),
        conversations_path=tmp_path / "conversations",
        workspace_path=tmp_path / "workspace",
    )
    (tmp_path / "workspace").mkdir()
    ServerStores.from_config(config).settings.save(
        PersistedSettings(
            agent_settings=OpenHandsAgentSettings(
                mcp_config={
                    "fetch": MCPServer(command="echo", args=["fetch"]),
                    "other": MCPServer(command="echo", args=["other"]),
                }
            )
        )
    )
    ServerStores.from_config(config).llm_profiles.save(
        "default",
        LLM(model="parity-model", api_key=SecretStr("sk-parity")),
        include_secrets=True,
    )
    with (
        patch("openhands.agent_server.launch.discover_profile_skills", lambda: CATALOG),
        TestClient(create_app(config)) as client,
    ):
        yield client


def _save(profile: OpenHandsAgentProfile) -> OpenHandsAgentProfile:
    ServerStores.from_config(Config()).agent_profiles.save(profile)
    return profile


def _profile(name: str) -> OpenHandsAgentProfile:
    return OpenHandsAgentProfile(
        name=name,
        llm_profile_ref="default",
        mcp_server_refs=["fetch"],
        disabled_skills=["beta"],
        system_message_suffix="PROFILE SUFFIX",
        tool_concurrency_limit=3,
    )


def _launch(client: TestClient, workspace: str, **source: Any) -> dict[str, Any]:
    response = client.post(
        "/api/conversations",
        params={"include_skills": True},
        json={"workspace": {"working_dir": workspace}, **source},
    )
    assert response.status_code == 201, response.text
    return response.json()


def _tool_view(agent: dict[str, Any]) -> tuple[list[str], list[str]]:
    return [tool["name"] for tool in agent["tools"]], agent["include_default_tools"]


def _preview_tool_view(preview_settings: dict[str, Any]) -> tuple[list[str], list[str]]:
    agent = validate_agent_settings(preview_settings).create_agent()
    return _tool_view(agent.model_dump(mode="json"))


def _agent_view(agent: dict[str, Any]) -> dict[str, Any]:
    context = agent["agent_context"]
    return {
        "kind": agent["kind"],
        "llm": (agent["llm"]["model"], agent["llm"]["stream"]),
        "tools": [tool["name"] for tool in agent["tools"]],
        "include_default_tools": agent["include_default_tools"],
        "mcp": sorted(agent["mcp_config"]),
        "skills": [skill["name"] for skill in context["skills"]],
        "suffix": context["system_message_suffix"],
        "disabled_skills": context["disabled_skills"],
        "load_project_skills": context["load_project_skills"],
        "tool_concurrency_limit": agent["tool_concurrency_limit"],
        "condenser": (agent["condenser"] or {}).get("kind"),
    }


@pytest.mark.parametrize("browser", [True, False])
def test_materialize_matches_a_stored_profile_launch(server, tmp_path, browser):
    profile = _save(_profile("named"))
    with patch("openhands.agent_server.launch.is_tool_usable", return_value=browser):
        preview = server.post(f"/api/agent-profiles/{profile.name}/materialize").json()
        launched = _launch(
            server, str(tmp_path / "workspace"), agent_profile_id=str(profile.id)
        )

    agent = launched["agent"]
    assert preview["valid"] is True
    settings = preview["resolved_settings"]
    assert _preview_tool_view(settings) == _tool_view(agent)
    assert ("browser_tool_set" in _tool_view(agent)[0]) is browser
    assert preview["resolved_skills"] == [
        skill["name"] for skill in agent["agent_context"]["skills"]
    ]
    assert settings["llm"]["model"] == agent["llm"]["model"]
    assert sorted(settings["mcp_config"]) == sorted(agent["mcp_config"])
    assert (
        settings["agent_context"]["system_message_suffix"]
        == agent["agent_context"]["system_message_suffix"]
    )
    assert launched["launched_agent_profile"]["agent_profile_id"] == str(profile.id)


def test_default_and_a_copy_of_it_launch_the_same_agent(server, tmp_path):
    default = _save(_profile("default"))
    copy = _save(_profile("default-copy"))
    workspace = str(tmp_path / "workspace")

    with patch("openhands.agent_server.launch.is_tool_usable", return_value=True):
        from_default = _launch(server, workspace, agent_profile_id=str(default.id))
        from_copy = _launch(server, workspace, agent_profile_id=str(copy.id))

    assert _agent_view(from_default["agent"]) == _agent_view(from_copy["agent"])


def test_public_skills_select_the_public_tier_and_a_launch_can_add_one(
    server, tmp_path
):
    catalog = [*CATALOG, Skill(name="mine", content="m", description="user skill")]
    profile = _save(
        OpenHandsAgentProfile(
            name="named", llm_profile_ref="default", public_skills=["alpha"]
        )
    )
    workspace = str(tmp_path / "workspace")
    invoked = CATALOG[1].model_dump(mode="json")

    with (
        patch("openhands.agent_server.launch.discover_profile_skills", lambda: catalog),
        patch(
            "openhands.agent_server.launch.discover_public_skill_names",
            lambda: {"alpha", "beta"},
        ),
        patch("openhands.agent_server.launch.is_tool_usable", return_value=True),
    ):
        preview = server.post(f"/api/agent-profiles/{profile.name}/materialize").json()
        plain = _launch(server, workspace, agent_profile_id=str(profile.id))
        invoking = _launch(
            server,
            workspace,
            agent_profile_id=str(profile.id),
            agent_launch_additions={"skills": [invoked]},
        )

    assert preview["resolved_skills"] == ["alpha", "mine"]
    assert _agent_view(plain["agent"])["skills"] == ["alpha", "mine"]
    assert sorted(_agent_view(invoking["agent"])["skills"]) == ["alpha", "beta", "mine"]


@contextmanager
def _skill_sources(skills: list[Skill], public: set[str]) -> Iterator[None]:
    with (
        patch("openhands.agent_server.launch.discover_profile_skills", lambda: skills),
        patch(
            "openhands.agent_server.skills_router.discover_profile_skills",
            lambda: skills,
        ),
        patch(
            "openhands.agent_server.launch.discover_public_skill_names", lambda: public
        ),
        patch(
            "openhands.agent_server.skills_router.discover_public_skill_names",
            lambda: public,
        ),
    ):
        yield


def test_a_selection_from_the_skill_catalog_launches_exactly_that_selection(
    server, tmp_path
):
    catalog = [*CATALOG, Skill(name="mine", content="m", description="user skill")]
    workspace = str(tmp_path / "workspace")

    def launched_skills(profile: OpenHandsAgentProfile) -> list[str]:
        launched = _launch(server, workspace, agent_profile_id=str(profile.id))
        return sorted(_agent_view(launched["agent"])["skills"])

    with patch("openhands.agent_server.launch.is_tool_usable", return_value=True):
        with _skill_sources(catalog, public={"alpha", "beta"}):
            listed = server.get("/api/skills/catalog").json()["skills"]
            names = [skill["name"] for skill in listed]
            everything = _save(
                OpenHandsAgentProfile(name="everything", llm_profile_ref="default")
            )
            assert launched_skills(everything) == sorted(names)

            selected = ["beta", "mine"]
            chosen = _save(
                OpenHandsAgentProfile(
                    name="chosen",
                    llm_profile_ref="default",
                    public_skills=selected,
                    disabled_skills=[n for n in names if n not in selected],
                )
            )
            assert launched_skills(chosen) == selected

        grown = [
            *catalog,
            Skill(name="gamma", content="g", description="later catalog skill"),
            Skill(name="theirs", content="t", description="later user skill"),
        ]
        with _skill_sources(grown, public={"alpha", "beta", "gamma"}):
            assert launched_skills(chosen) == ["beta", "mine", "theirs"]


def test_the_global_critic_key_reaches_profile_launches_but_no_response(
    server, tmp_path
):
    context = client_context(server)
    config = context.config
    store = context.stores.settings
    stored = store.load()
    assert stored is not None
    store.save(
        stored.model_copy(
            update={
                "agent_settings": stored.agent_settings.model_copy(
                    update={
                        "verification": VerificationSettings(
                            critic_enabled=True, critic_api_key="sk-critic"
                        )
                    }
                )
            }
        )
    )
    profile = _save(
        OpenHandsAgentProfile(
            name="named",
            llm_profile_ref="default",
            verification=ProfileVerificationSettings(critic_enabled=True),
        )
    )
    settings = store.load()
    assert settings is not None
    stores = server_launch_stores(
        settings, context.stores, config.cipher, config.registered_marketplaces
    )
    request = StartConversationRequest(
        agent_profile_id=profile.id, workspace=LocalWorkspace(working_dir="/workspace")
    )
    container_cipher = Cipher("container-key")

    resolved = launch_source(request, lambda: stores, config.cipher)
    payload = forward_to_runtime(
        request, resolved, {}, container_cipher, load_memory=False
    )
    in_container = launch_source(
        StartConversationRequest.model_validate(payload),
        lambda: stores,
        container_cipher,
    )
    preview = server.post(f"/api/agent-profiles/{profile.name}/materialize").json()

    def critic_key(source) -> str | None:
        key = source.settings.verification.critic_api_key
        return key.get_secret_value() if key else None

    assert critic_key(resolved) == "sk-critic"
    assert critic_key(in_container) == "sk-critic"
    assert "sk-critic" not in str(payload)
    assert "sk-critic" not in str(preview)


def test_a_governed_start_forwards_its_repositories_to_the_container():
    """The sandbox's agent server receives the repositories the start named.

    A governed start is prepared on the outer server and forwarded; a dropped
    field would leave the run on an empty workspace.
    """
    repositories = [RepoSource(url="https://github.com/acme/api", ref="main")]
    request = StartConversationRequest(
        agent_profile_id=uuid4(),
        workspace=LocalWorkspace(working_dir="/workspace"),
        repositories=repositories,
    )

    payload = forward_to_runtime(
        request, None, {}, Cipher("container-key"), load_memory=False
    )

    assert StartConversationRequest.model_validate(payload).repositories == repositories


def test_a_forwarded_launch_carries_the_profile_subagents():
    """The sandbox's agent server receives the profile's subagent definitions.

    The container starts from the forwarded settings and never resolves the
    profile, so the definitions must ride the start request. A request
    definition wins on a name clash.
    """
    source = ResolvedLaunch(
        settings=OpenHandsAgentSettings(),
        agent_definitions=[
            AgentDefinition(name="reviewer", system_prompt="From the profile."),
            AgentDefinition(name="profile-only", system_prompt="Profile only."),
        ],
    )
    request = StartConversationRequest(
        agent_settings=source.settings.model_dump(mode="json"),
        workspace=LocalWorkspace(working_dir="/workspace"),
        agent_definitions=[
            AgentDefinition(name="reviewer", system_prompt="From the request.")
        ],
    )

    payload = forward_to_runtime(
        request, source, {}, Cipher("container-key"), load_memory=False
    )

    forwarded = StartConversationRequest.model_validate(payload).agent_definitions
    assert [definition.name for definition in forwarded] == [
        "reviewer",
        "profile-only",
    ]
    assert forwarded[0].system_prompt == "From the request."
    assert forwarded[1].system_prompt == "Profile only."


def test_governed_launch_drops_unresolvable_profile_references():
    """A governed server carries no MCP servers and no meta-profiles.

    The shared library hands over the ingress profile verbatim, so the launch
    must drop those references before it resolves them. Otherwise a profile
    that works on the ingress fails every governed launch.
    """
    profile = _save(
        OpenHandsAgentProfile(
            name="p",
            llm_profile_ref="default",
            mcp_server_refs=["missing"],
            meta_profile_ref="missing",
            enable_classify_and_switch_llm_tool=True,
        )
    )
    ServerStores.from_config(Config()).llm_profiles.save(
        "default",
        LLM(model="parity-model", api_key=SecretStr("sk-parity")),
        include_secrets=True,
    )
    settings = ServerStores.from_config(Config()).settings.load() or PersistedSettings()
    stores = server_launch_stores(
        settings, ServerStores.from_config(Config()), None, (), governed=True
    )

    resolved = launch_source(
        StartConversationRequest(
            agent_profile_id=profile.id,
            workspace=LocalWorkspace(working_dir="/workspace"),
        ),
        lambda: stores,
        None,
    )

    assert isinstance(resolved, ResolvedLaunch)
    assert resolved.settings.mcp_config == {}
    assert resolved.profile is not None


def test_governed_mcp_strip_keeps_the_profile_subagents():
    source = ResolvedLaunch(
        settings=OpenHandsAgentSettings(
            mcp_config={"fetch": MCPServer(command="echo", args=["fetch"])}
        ),
        agent_definitions=[AgentDefinition(name="reviewer")],
    )

    stripped, dropped = _strip_governed_mcp(source)

    assert isinstance(stripped, ResolvedLaunch)
    assert dropped == ["fetch"]
    assert stripped.agent_definitions == source.agent_definitions


def test_a_governed_start_forwards_its_bundle_and_plugin_config():
    """A bundle and a plugin's config reach the sandbox unchanged.

    Both are start instructions the outer server must not act on: only the
    sandbox extracts the archive and runs the entrypoint.
    """
    bundle = AutomationBundle(
        entrypoint="python3 main.py",
        setup_script_path="setup.sh",
        config={"trigger_label": "bug"},
        tarball_b64="AA==",
    )
    plugins = [
        PluginSource(source="github:acme/plugin", config={"trigger_label": "bug"})
    ]
    request = StartConversationRequest(
        agent_profile_id=uuid4(),
        workspace=LocalWorkspace(working_dir="/workspace"),
        plugins=plugins,
        bundle=bundle,
    )

    payload = forward_to_runtime(
        request, None, {}, Cipher("container-key"), load_memory=False
    )

    received = StartConversationRequest.model_validate(payload)
    assert received.bundle == bundle
    assert received.plugins == plugins


def test_inline_stored_and_agent_settings_sources_launch_the_same_agent(
    server, tmp_path
):
    stored = _save(_profile("named"))
    workspace = str(tmp_path / "workspace")
    context = client_context(server)
    config = context.config
    settings = context.stores.settings.load()
    assert settings is not None
    resolved = resolve(
        stored,
        server_launch_stores(
            settings, context.stores, config.cipher, config.registered_marketplaces
        ),
    )
    agent_settings = resolved.settings.model_dump(
        mode="json", context={"expose_secrets": True}
    )

    with patch("openhands.agent_server.launch.is_tool_usable", return_value=True):
        from_stored = _launch(server, workspace, agent_profile_id=str(stored.id))
        from_settings = _launch(server, workspace, agent_settings=agent_settings)

    assert _agent_view(from_settings["agent"]) == _agent_view(from_stored["agent"])
    assert from_settings["launched_agent_profile"] is None


@pytest.mark.parametrize("image_has_browser", [True, False])
def test_a_docker_host_preview_matches_what_the_container_launches(
    server, tmp_path, image_has_browser
):
    profile = _save(_profile("named"))
    context = client_context(server)
    host = context.config.model_copy(
        update={
            "conversation_runtime": "docker",
            "conversation_image_has_browser": image_has_browser,
        }
    )
    settings = context.stores.settings.load()
    assert settings is not None
    stores = server_launch_stores(settings, context.stores, host.cipher, ())

    preview = preview_launch(profile, stores, target_launch_runtime(host))

    container_cipher = Cipher("container-key")
    request = StartConversationRequest(
        agent_profile_id=profile.id, workspace=LocalWorkspace(working_dir="/workspace")
    )
    payload = forward_to_runtime(
        request,
        launch_source(request, lambda: stores, host.cipher),
        {},
        container_cipher,
        load_memory=False,
    )
    received = StartConversationRequest.model_validate(payload)
    container = host.model_copy(
        update={
            "conversation_runtime": "local",
            "acp_skill_sourcing": "openhands_managed",
            "enable_browser": container_browser_enabled(host),
        }
    )
    with patch("openhands.agent_server.launch.is_tool_usable", return_value=True):
        agent = finalize(
            launch_source(received, lambda: stores, container_cipher),
            target_launch_runtime(container),
        ).agent

    assert preview.resolved_settings is not None
    launched_tools = _tool_view(agent.model_dump(mode="json"))
    assert _preview_tool_view(preview.resolved_settings) == launched_tools
    assert ("browser_tool_set" in launched_tools[0]) is image_has_browser
    assert agent.agent_context is not None
    assert preview.resolved_skills == [s.name for s in agent.agent_context.skills]
