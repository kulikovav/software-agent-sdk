"""Deliver a plugin's automation config into a conversation's workspace.

A governed plugin start carries the executable plugin's install-time ``config``
on its plugin source. The stock runner writes the same value as
``.automation/config.json`` and exports ``AUTOMATION_CONFIG_PATH``; a script
runner reads the file that variable names. A governed start on a local
workspace has no stock runner, so the server writes one per-conversation copy
and registers the path for that conversation's terminal.

The copy lives under the conversation's own workspace and its own id, so two
conversations never share a file even when they share a working directory. The
values are data: nothing here logs them, and the raised message names neither
the config nor the workspace.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from openhands.sdk.agent import AgentBase
from openhands.sdk.launch import AgentLaunchError
from openhands.sdk.plugin import PluginSource
from openhands.sdk.tool.defaults import canonical_tool_name


AUTOMATION_DIRNAME: Final[str] = ".automation"
CONFIG_DIRNAME: Final[str] = "conversations"
CONFIG_FILENAME: Final[str] = "config.json"
# The name the stock runner exports and a script runner reads.
CONFIG_PATH_ENV: Final[str] = "AUTOMATION_CONFIG_PATH"


def plugin_config(plugins: Sequence[PluginSource] | None) -> dict[str, Any] | None:
    """The executable plugin's install-time config, or None when it has none.

    Only ``plugins[0]`` is the executable plugin. A later source is a runtime
    plugin, so its config must never stand in for the executable one.
    """
    if not plugins or not plugins[0].config:
        return None
    return dict(plugins[0].config)


def plugin_config_path(workspace: str | Path, conversation_id: str | uuid.UUID) -> Path:
    """The one path this conversation's config copy may use."""
    scope = uuid.UUID(str(conversation_id))
    return (
        Path(workspace).resolve()
        / AUTOMATION_DIRNAME
        / CONFIG_DIRNAME
        / str(scope)
        / CONFIG_FILENAME
    )


def write_plugin_config(
    config: dict[str, Any],
    workspace: str | Path,
    conversation_id: str | uuid.UUID,
) -> Path:
    """Write ``config`` as a per-conversation file and return its path.

    The server writes this file for a governed start on a local workspace. The
    directory is owner-only and the file is owner-read/write, written to a
    temporary name and renamed, so a concurrent reader never sees a partial
    file. The value is written as given; validating it belongs to the service
    that produced it.
    """
    path = plugin_config_path(workspace, conversation_id)
    temporary: str | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(path.parent, 0o700)
        descriptor, temporary = tempfile.mkstemp(
            dir=path.parent, prefix=".config-", text=True
        )
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(config, stream, indent=2, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
        temporary = None
    except (OSError, TypeError, ValueError) as exc:
        # The message must not echo the config or the workspace: both can hold
        # values a client supplied, and a start error reaches the run record.
        raise AgentLaunchError(
            "The plugin configuration could not be written into the workspace"
        ) from exc
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)
    return path


def with_terminal_env(agent: AgentBase, env: Mapping[str, str]) -> AgentBase:
    """Return ``agent`` with ``env`` added to its terminal tool.

    The terminal tool already accepts session environment variables, so the
    conversation's bash commands inherit the locator without a new channel. An
    agent with no terminal tool is returned unchanged: nothing could run the
    script runner there anyway.
    """
    terminal = {"terminal", "TerminalTool"}
    tools = []
    found = False
    for tool in agent.tools:
        if canonical_tool_name(tool.name) in terminal or tool.name in terminal:
            found = True
            existing = tool.params.get("env") or {}
            tool = tool.model_copy(
                update={"params": {**tool.params, "env": {**existing, **env}}}
            )
        tools.append(tool)
    if not found:
        return agent
    return agent.model_copy(update={"tools": tools})
