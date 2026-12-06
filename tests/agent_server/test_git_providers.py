"""Tests for the stored git provider instance context and its migration."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from pydantic import SecretStr

from openhands.agent_server.config import Config
from openhands.agent_server.conversation_service import ConversationService
from openhands.agent_server.event_service import EventService
from openhands.agent_server.git_providers import (
    MISC_SETTINGS_KEY,
    instance_context,
    instance_environment,
    instance_host,
    instance_subfolder,
    instance_urls,
    migrate_legacy_host_secrets,
    validate_instance_url,
    with_instance_context,
    with_instance_environment,
)
from openhands.agent_server.models import StartConversationRequest, StoredConversation
from openhands.agent_server.persistence import PersistedSettings, ServerStores
from openhands.agent_server.persistence.models import CustomSecret, Secrets
from openhands.agent_server.persistence.store import FileSecretsStore, FileSettingsStore
from openhands.sdk import LLM, Agent, Tool
from openhands.sdk.conversation.request import AgentLaunchAdditions
from openhands.sdk.conversation.state import (
    ConversationExecutionStatus,
    ConversationState,
)
from openhands.sdk.security.confirmation_policy import NeverConfirm
from openhands.sdk.settings.model import OpenHandsAgentSettings
from openhands.sdk.utils.cipher import Cipher
from openhands.sdk.workspace import LocalWorkspace


def _agent(*tools: Tool) -> Agent:
    return Agent(llm=LLM(model="gpt-4o", usage_id="test-llm"), tools=list(tools))


def _settings(gitlab: str | None = None) -> dict[str, Any]:
    if gitlab is None:
        return {}
    return {MISC_SETTINGS_KEY: {"gitlab": gitlab}}


def test_validate_instance_url_canonicalizes_the_stored_form():
    assert (
        validate_instance_url(" https://Git.Example.COM:8443/prefix ")
        == "https://git.example.com:8443/prefix"
    )


@pytest.mark.parametrize(
    "value",
    [
        "git.example.com",
        "ftp://git.example.com",
        "https://user:token@git.example.com",
        "https://git.example.com?x=1",
        "https://git.example.com#fragment",
        "https://git.example.com/",
        "https://",
    ],
)
def test_validate_instance_url_rejects_a_value_that_is_not_a_canonical_url(value):
    with pytest.raises(ValueError):
        validate_instance_url(value)


def test_instance_environment_names_the_url_host_and_subfolder():
    environment = instance_environment(
        _settings("https://git.example.com:8443/apps/gitlab")
    )

    assert environment == {
        "GITLAB_INSTANCE_URL": "https://git.example.com:8443/apps/gitlab",
        "GITLAB_INSTANCE_HOST": "git.example.com:8443",
        "GITLAB_SUBFOLDER": "apps/gitlab",
    }


def test_instance_environment_omits_the_subfolder_at_the_domain_root():
    environment = instance_environment(_settings("https://git.example.com"))

    assert environment == {
        "GITLAB_INSTANCE_URL": "https://git.example.com",
        "GITLAB_INSTANCE_HOST": "git.example.com",
    }


def test_instance_context_names_the_token_variable_and_never_its_value():
    context = instance_context(_settings("https://git.example.com:8443/prefix"))

    assert context is not None
    assert "https://git.example.com:8443/prefix" in context
    assert "https://git.example.com:8443/prefix/api/v4" in context
    assert "git.example.com:8443" in context
    assert "GITLAB_TOKEN" in context
    assert "glpat-secret-value" not in context
    assert "export GITLAB_HOST" not in context


def test_an_invalid_stored_url_is_ignored_instead_of_used():
    assert instance_urls(_settings("not-a-url")) == {}
    assert instance_environment(_settings("not-a-url")) == {}


def test_with_instance_context_keeps_the_caller_suffix():
    additions = with_instance_context(
        AgentLaunchAdditions(system_message_suffix_append="Caller rules"),
        _settings("https://git.example.com"),
    )

    assert additions is not None
    assert (additions.system_message_suffix_append or "").startswith("Caller rules")
    assert "https://git.example.com" in (additions.system_message_suffix_append or "")


def test_with_instance_environment_gives_only_the_terminal_the_variables():
    agent = _agent(Tool(name="file_editor"), Tool(name="terminal"))

    updated = with_instance_environment(
        agent, _settings("https://git.example.com/prefix")
    )

    [file_editor, terminal] = updated.tools
    assert file_editor.params == {}
    assert terminal.params["env"] == {
        "GITLAB_INSTANCE_URL": "https://git.example.com/prefix",
        "GITLAB_INSTANCE_HOST": "git.example.com",
        "GITLAB_SUBFOLDER": "prefix",
    }


def test_instance_context_names_the_token_on_the_cli_command():
    # The terminal exports a secret only when a command names it, so each CLI
    # command must carry the token variable.
    gitlab = instance_context(_settings("https://git.example.com")) or ""
    github = (
        instance_context({"git_providers": {"github": "https://ghe.example.com"}}) or ""
    )
    gitlab_call = (
        'GITLAB_TOKEN="$GITLAB_TOKEN" '
        'GITLAB_HOST="$GITLAB_INSTANCE_HOST" glab <command>'
    )
    github_call = (
        'GH_HOST="$GITHUB_INSTANCE_HOST" '
        'GH_ENTERPRISE_TOKEN="$GITHUB_TOKEN" gh <command>'
    )

    assert gitlab_call in gitlab
    assert github_call in github


def _stores(tmp_path: Path) -> tuple[FileSettingsStore, FileSecretsStore]:
    profile = tmp_path / "profile"
    return FileSettingsStore(profile), FileSecretsStore(profile)


def _store_secret(store: FileSecretsStore, name: str, value: str) -> None:
    store.save(
        Secrets(
            custom_secrets={
                name: CustomSecret(name=name, secret=SecretStr(value)),
            }
        )
    )


def test_migration_writes_the_setting_before_deleting_the_legacy_secret(tmp_path):
    settings_store, secrets_store = _stores(tmp_path)
    _store_secret(secrets_store, "GITLAB_HOST", "https://git.example.com/prefix")

    migrate_legacy_host_secrets(settings_store, secrets_store)

    settings = settings_store.load()
    assert settings is not None
    assert instance_urls(settings.misc_settings) == {
        "gitlab": "https://git.example.com/prefix"
    }
    secrets = secrets_store.load()
    assert secrets is not None
    assert "GITLAB_HOST" not in secrets.custom_secrets


def test_migration_matches_a_lowercase_legacy_spelling(tmp_path):
    settings_store, secrets_store = _stores(tmp_path)
    _store_secret(secrets_store, "gitlab_host", "https://git.example.com")

    migrate_legacy_host_secrets(settings_store, secrets_store)

    settings = settings_store.load()
    assert settings is not None
    assert instance_urls(settings.misc_settings)["gitlab"] == "https://git.example.com"
    secrets = secrets_store.load()
    assert secrets is not None
    assert not secrets.custom_secrets


def test_migration_skips_an_ambiguous_case_spelling(tmp_path):
    settings_store, secrets_store = _stores(tmp_path)
    secrets_store.save(
        Secrets(
            custom_secrets={
                "GITLAB_HOST": CustomSecret(
                    name="GITLAB_HOST", secret=SecretStr("https://one.example.com")
                ),
                "gitlab_host": CustomSecret(
                    name="gitlab_host", secret=SecretStr("https://two.example.com")
                ),
            }
        )
    )

    migrate_legacy_host_secrets(settings_store, secrets_store)

    settings = settings_store.load()
    assert settings is None or instance_urls(settings.misc_settings) == {}
    secrets = secrets_store.load()
    assert secrets is not None
    assert set(secrets.custom_secrets) == {"GITLAB_HOST", "gitlab_host"}


def test_migration_keeps_an_invalid_legacy_secret(tmp_path):
    settings_store, secrets_store = _stores(tmp_path)
    _store_secret(secrets_store, "GITLAB_HOST", "git.example.com")

    migrate_legacy_host_secrets(settings_store, secrets_store)

    settings = settings_store.load()
    assert settings is None or instance_urls(settings.misc_settings) == {}
    secrets = secrets_store.load()
    assert secrets is not None
    assert "GITLAB_HOST" in secrets.custom_secrets


def test_migration_keeps_the_secret_until_the_setting_reads_back(tmp_path, monkeypatch):
    settings_store, secrets_store = _stores(tmp_path)
    _store_secret(secrets_store, "GITLAB_HOST", "https://git.example.com")
    monkeypatch.setattr(settings_store, "save", lambda settings: None)

    migrate_legacy_host_secrets(settings_store, secrets_store)

    secrets = secrets_store.load()
    assert secrets is not None
    assert "GITLAB_HOST" in secrets.custom_secrets


def test_migration_deletes_a_stale_secret_when_the_setting_is_already_set(tmp_path):
    settings_store, secrets_store = _stores(tmp_path)
    settings = PersistedSettings()
    settings.update({"misc_settings_diff": _settings("https://git.example.com")})
    settings_store.save(settings)
    _store_secret(secrets_store, "GITLAB_HOST", "https://old.example.com")

    migrate_legacy_host_secrets(settings_store, secrets_store)

    settings_after = settings_store.load()
    assert settings_after is not None
    assert (
        instance_urls(settings_after.misc_settings)["gitlab"]
        == "https://git.example.com"
    )
    secrets = secrets_store.load()
    assert secrets is not None
    assert not secrets.custom_secrets


def test_migration_keeps_a_stale_secret_that_is_not_an_instance_url(tmp_path):
    settings_store, secrets_store = _stores(tmp_path)
    settings = PersistedSettings()
    settings.update({"misc_settings_diff": _settings("https://git.example.com")})
    settings_store.save(settings)
    _store_secret(secrets_store, "GITLAB_HOST", "not-an-instance-url")

    migrate_legacy_host_secrets(settings_store, secrets_store)

    secrets = secrets_store.load()
    assert secrets is not None
    assert "GITLAB_HOST" in secrets.custom_secrets


def test_migration_never_rewrites_settings_it_cannot_read(tmp_path):
    profile = tmp_path / "profile"

    def store_key(settings: PersistedSettings) -> PersistedSettings:
        settings.agent_settings = OpenHandsAgentSettings(
            llm=LLM(model="test", api_key=SecretStr("sk-test-value"))
        )
        return settings

    FileSettingsStore(profile, cipher=Cipher("key-the-server-lost")).update(store_key)
    before = (profile / "settings.json").read_bytes()
    secrets_store = FileSecretsStore(profile)
    _store_secret(secrets_store, "GITLAB_HOST", "https://git.example.com")

    # A server without the key reads no secret. It must not write null over
    # them to store an instance URL.
    migrate_legacy_host_secrets(
        FileSettingsStore(profile, cipher=Cipher("key-the-server-holds")),
        secrets_store,
    )

    assert (profile / "settings.json").read_bytes() == before
    secrets = secrets_store.load()
    assert secrets is not None
    assert "GITLAB_HOST" in secrets.custom_secrets


def test_validate_instance_url_elides_a_default_port():
    assert validate_instance_url("https://git.example.com:443") == (
        "https://git.example.com"
    )
    assert (
        validate_instance_url("http://git.example.com:80/prefix")
        == "http://git.example.com/prefix"
    )


@pytest.mark.asyncio
async def test_the_standard_start_gives_the_terminal_the_instance_context(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("OH_PERSISTENCE_DIR", str(tmp_path / "persistence"))
    config = Config(
        conversations_path=tmp_path / "conversations",
        workspace_path=tmp_path / "workspaces",
        secret_key=SecretStr("test-key"),
        session_api_keys=["test-session"],
    )
    stores = ServerStores.from_config(config)
    settings = PersistedSettings()
    settings.update({"misc_settings_diff": _settings("https://git.example.com/prefix")})
    stores.settings.save(settings)
    service = ConversationService(
        conversations_dir=config.conversations_path,
        stores=stores,
        cipher=config.cipher,
    )
    service._event_services = {}
    captured: dict[str, Any] = {}

    async def fake_start_event_service(stored: StoredConversation, **kwargs):
        captured["agent"] = kwargs["launched"].agent
        event_service = AsyncMock(spec=EventService)
        event_service.stored = stored
        event_service.get_state.return_value = ConversationState(
            id=stored.id,
            agent=captured["agent"],
            workspace=stored.workspace,
            execution_status=ConversationExecutionStatus.IDLE,
            confirmation_policy=stored.confirmation_policy,
        )
        return event_service

    request = StartConversationRequest(
        agent=_agent(Tool(name="terminal")),
        workspace=LocalWorkspace(working_dir=str(tmp_path / "workspace")),
        confirmation_policy=NeverConfirm(),
        conversation_id=uuid4(),
    )
    with patch.object(
        service, "_start_event_service", side_effect=fake_start_event_service
    ):
        await service.start_conversation(request)

    [terminal] = captured["agent"].tools
    assert (
        terminal.params["env"]["GITLAB_INSTANCE_URL"]
        == "https://git.example.com/prefix"
    )
    assert terminal.params["env"]["GITLAB_INSTANCE_HOST"] == "git.example.com"
    suffix = captured["agent"].agent_context.system_message_suffix or ""
    assert "https://git.example.com/prefix" in suffix
    assert "GITLAB_TOKEN" in suffix


def test_instance_host_and_subfolder_read_the_canonical_url():
    assert (
        instance_host("https://git.example.com:8443/prefix") == "git.example.com:8443"
    )
    assert instance_subfolder("https://git.example.com:8443/prefix") == "prefix"
    assert instance_subfolder("https://git.example.com") is None
