from uuid import uuid4

import pytest
from pydantic import SecretStr

from openhands.agent_server.config import Config
from openhands.agent_server.docker_runtime.runtime_seed import build_runtime_seed
from openhands.agent_server.persistence import ServerStores
from openhands.sdk.llm.llm import LLM
from openhands.sdk.profiles.agent_profile import (
    LaunchedAgentProfile,
    OpenHandsAgentProfile,
)
from openhands.sdk.secret import StaticSecret


@pytest.fixture
def stores(tmp_path, monkeypatch):
    monkeypatch.setenv("OH_PERSISTENCE_DIR", str(tmp_path / "persistence"))
    config = Config(
        conversations_path=tmp_path / "conversations",
        secret_key=SecretStr("host-key"),
    )
    return ServerStores.from_config(config)


def _launched(profile):
    return LaunchedAgentProfile(
        agent_profile_id=profile.id,
        revision=profile.revision,
        secret_refs=profile.secret_refs,
    )


def _secrets():
    return {
        "GITHUB_TOKEN": StaticSecret(value=SecretStr("gh-token")),
        "EMPTY": StaticSecret(value=None),
    }


def test_the_seed_copies_the_profile_without_host_only_references(stores):
    stores.llm_profiles.save(
        "test-model",
        LLM(
            model="litellm_proxy/test-model",
            base_url="http://model",
            api_key=SecretStr("model-key"),
        ),
        include_secrets=True,
        cipher=stores.cipher,
    )
    profile = OpenHandsAgentProfile(
        name="Review",
        llm_profile_ref="test-model",
        secret_refs=["GITHUB_TOKEN"],
        mcp_server_refs=["github"],
        meta_profile_ref="meta",
    )
    stores.agent_profiles.save(profile)

    seed = build_runtime_seed(stores, _launched(profile), secrets=_secrets())

    assert seed is not None
    assert seed.agent_profile_name == "Review"
    # The container has its own empty stores: an MCP server or meta-profile
    # reference it cannot resolve fails the launch the seed exists to allow.
    assert seed.agent_profile["mcp_server_refs"] is None
    assert seed.agent_profile["meta_profile_ref"] is None
    assert seed.agent_profile["llm_profile_ref"] == "test-model"
    assert seed.llm_profile_name == "test-model"
    assert seed.llm.model == "litellm_proxy/test-model"
    assert seed.llm.api_key is not None
    assert seed.llm.api_key.get_secret_value() == "model-key"
    assert seed.secrets == {"GITHUB_TOKEN": "gh-token"}


def test_an_unknown_profile_yields_no_seed(stores):
    seed = build_runtime_seed(
        stores,
        LaunchedAgentProfile(agent_profile_id=uuid4(), revision=0),
        secrets=_secrets(),
    )

    assert seed is None
