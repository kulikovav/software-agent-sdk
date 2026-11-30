"""Deliver a plugin's automation config into a conversation's workspace.

A plugin start can carry the executable plugin's install-time ``config`` on its
plugin source. The stock runner writes the same value as
``.automation/config.json`` and exports ``AUTOMATION_CONFIG_PATH``; a script
runner reads the file that variable names. The server writes one copy per
conversation for any start whose plugin carries a config, and registers the
path for that conversation's terminal. The governed path is the only sender
today.

The copy lives in the conversation's local workspace, under
``.automation/conversations/<id>/``. A script reads ``AUTOMATION_CONFIG_PATH``,
never a fixed ``.automation/config.json`` path. A fork or a child writes its
own copy rather than inheriting its parent's locator. The values are data:
nothing here logs them, and the raised message names neither the config nor the
workspace.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from openhands.agent_server.utils import safe_rmtree
from openhands.sdk.agent import AgentBase
from openhands.sdk.launch import AgentLaunchError
from openhands.sdk.plugin import PluginSource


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
    """The one path this conversation's config copy may use.

    ``uuid.UUID`` rejects a non-UUID id, so an id cannot select a path outside
    the workspace.
    """
    scope = uuid.UUID(str(conversation_id))
    return (
        Path(workspace).resolve()
        / AUTOMATION_DIRNAME
        / CONFIG_DIRNAME
        / str(scope)
        / CONFIG_FILENAME
    )


def remove_plugin_config(
    workspace: str | Path, conversation_id: str | uuid.UUID
) -> None:
    """Remove this conversation's own copy, if a start wrote one.

    A start that fails after the write must not leave a secret-bearing file in
    the workspace, where it outlives the conversation that never existed. The
    directory comes from ``plugin_config_path``, so the writer and the remover
    cannot disagree about where the copy lives.
    """
    safe_rmtree(plugin_config_path(workspace, conversation_id).parent)


def _private_directory(parent: Path, name: str) -> Path:
    """Return ``parent/name`` as an owner-only directory, or refuse.

    Each component is created with mode 0700. A component that is a symlink, or
    that exists as something other than a directory, is refused: a cloned
    repository can plant one to redirect the config outside the workspace.
    This check refuses a pre-planted link. It cannot stop a same-UID racer that
    swaps the component after the check and before the write.
    """
    path = parent / name
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise ValueError(f"{name} is not a directory this server owns")
    path.mkdir(mode=0o700, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def write_plugin_config(
    config: dict[str, Any],
    workspace: str | Path,
    conversation_id: str | uuid.UUID,
) -> Path:
    """Write ``config`` as a per-conversation file and return its path.

    The server writes this file for any start whose plugin carries a config, on
    a local workspace. The directory is owner-only and the file is
    owner-read/write, written to a temporary name and renamed, so a concurrent
    reader never sees a partial file. The value is written as given; validating
    it belongs to the service that produced it.
    """
    scope = uuid.UUID(str(conversation_id))
    temporary: str | None = None
    try:
        root = Path(workspace).resolve()
        # A new conversation's workspace may not exist yet; it is the path the
        # caller resolved, so creating it here grants no access of its own.
        root.mkdir(parents=True, exist_ok=True)
        automation_dir = _private_directory(root, AUTOMATION_DIRNAME)
        conversations_dir = _private_directory(automation_dir, CONFIG_DIRNAME)
        scope_dir = _private_directory(conversations_dir, str(scope))
        path = scope_dir / CONFIG_FILENAME
        descriptor, temporary = tempfile.mkstemp(
            dir=scope_dir, prefix=".config-", text=True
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
    agent with no terminal tool is returned unchanged.
    """
    # The terminal tool ships in ``openhands-tools``, not the SDK built-ins, so
    # its spec may name it by either spelling and both reach the same tool.
    terminal_names = {"terminal", "TerminalTool"}
    tools = []
    found = False
    for tool in agent.tools:
        if tool.name in terminal_names:
            found = True
            existing = tool.params.get("env") or {}
            tool = tool.model_copy(
                update={"params": {**tool.params, "env": {**existing, **env}}}
            )
        tools.append(tool)
    if not found:
        return agent
    return agent.model_copy(update={"tools": tools})
