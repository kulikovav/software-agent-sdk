"""The launch configuration a conversation container needs for its own starts.

A runtime starts one agent server per conversation and forwards that
conversation's resolved agent settings inline, so the conversation it launches
itself runs correctly without any stored profile. Anything that server starts
on its own — an automation bundle whose worker dispatches one review
conversation per pull request, say — resolves a *stored* profile instead. A
fresh store seeds a ``default`` agent profile whose ``llm_profile_ref``
dangles, because the model configuration never reached the store, so such a
start fails with ``LLM profile 'default' not found``.

This module builds what the host writes into the container before it forwards
the start: the launched agent profile, the LLM profile it references, and the
run's secrets. The container is then configured like any other agent server.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from openhands.agent_server.docker_runtime.mediation import materialize_secrets
from openhands.agent_server.persistence import ServerStores
from openhands.sdk.llm.llm import LLM
from openhands.sdk.logger import get_logger
from openhands.sdk.profiles.agent_profile import (
    LaunchedAgentProfile,
    OpenHandsAgentProfile,
)
from openhands.sdk.secret import SecretSource


logger = get_logger(__name__)


@dataclass(frozen=True)
class RuntimeSeed:
    """What the host writes into a conversation container's own stores."""

    agent_profile_name: str
    agent_profile: dict[str, Any]
    llm_profile_name: str
    llm: LLM
    secrets: dict[str, str]


def build_runtime_seed(
    stores: ServerStores,
    launched: LaunchedAgentProfile,
    *,
    secrets: Mapping[str, SecretSource],
) -> RuntimeSeed | None:
    """The seed for a conversation launched from a stored profile.

    Returns ``None`` when the profile cannot be read back: the conversation
    still runs on the settings forwarded inline, and a container that cannot
    launch its own conversations behaves as it did before the seed existed. A
    profile that vanishes between resolution and this read is not a start
    failure; nothing here can use it.
    """
    name = stores.agent_profiles.name_for_id(launched.agent_profile_id)
    if name is None:
        logger.warning(
            "Launched agent profile %s is not in the host store; "
            "the container starts without a stored profile",
            launched.agent_profile_id,
        )
        return None
    try:
        profile = stores.agent_profiles.load(name)
        if not isinstance(profile, OpenHandsAgentProfile):
            logger.warning(
                "Launched agent profile %s is not an OpenHands profile; "
                "the container starts without a stored profile",
                name,
            )
            return None
        llm = stores.llm_profiles.load(profile.llm_profile_ref)
    except (FileNotFoundError, ValueError) as exc:
        logger.warning(
            "Could not read the launch profile %s for the container: %s",
            name,
            exc,
        )
        return None

    body = profile.model_dump(mode="json")
    # The container has its own empty stores: an MCP server or meta-profile
    # reference it cannot resolve fails the very launch this seed allows.
    body["mcp_server_refs"] = None
    body["meta_profile_ref"] = None
    # ``load`` already applied a provider connection's credentials; the
    # connection itself is a host store the container does not hold.
    llm = llm.model_copy(update={"provider_connection_id": None})
    materialized = materialize_secrets(secrets)
    return RuntimeSeed(
        agent_profile_name=name,
        agent_profile=body,
        llm_profile_name=profile.llm_profile_ref,
        llm=llm,
        secrets={
            secret_name: value
            for secret_name, source in materialized.items()
            if (value := source.get_value())
        },
    )
