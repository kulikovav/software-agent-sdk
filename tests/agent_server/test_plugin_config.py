"""Tests for delivering a plugin's config into a conversation's workspace.

The config is data a client supplied, so these tests cover where each copy
lives, who may read it, and that neither the config nor the workspace appears
in a failure. The conversation-level wiring is covered beside the start it
extends: ``test_conversation_service.py``.
"""

from __future__ import annotations

import json
import stat
from pathlib import Path
from uuid import uuid4

import pytest

from openhands.agent_server.plugin_config import (
    CONFIG_FILENAME,
    CONFIG_PATH_ENV,
    plugin_config,
    with_terminal_env,
    write_plugin_config,
)
from openhands.sdk import LLM, Agent, Tool
from openhands.sdk.launch import AgentLaunchError
from openhands.sdk.plugin import PluginSource
from tests.platform_utils import symlink_or_skip


def _agent(*tools: Tool) -> Agent:
    return Agent(llm=LLM(model="gpt-4o", usage_id="test-llm"), tools=list(tools))


def test_the_executable_plugins_config_is_produced():
    primary = PluginSource(source="github:acme/primary", config={"mode": "fast"})
    required = PluginSource(source="github:acme/required", config={"mode": "slow"})

    assert plugin_config([primary, required]) == {"mode": "fast"}
    assert plugin_config([primary]) == {"mode": "fast"}
    assert plugin_config([]) is None
    assert plugin_config(None) is None


def test_a_required_plugins_config_is_not_the_executable_plugins_config():
    plugins = [
        PluginSource(source="github:acme/primary", config=None),
        PluginSource(source="github:acme/required", config={"mode": "wrong"}),
    ]

    assert plugin_config(plugins) is None


def test_each_conversation_gets_a_distinct_private_copy(tmp_path):
    workspace = tmp_path / "workspace"
    first, second = uuid4(), uuid4()

    first_path = write_plugin_config({"whose": "first"}, workspace, first)
    second_path = write_plugin_config({"whose": "second"}, workspace, second)

    assert first_path != second_path
    assert json.loads(first_path.read_text()) == {"whose": "first"}
    assert json.loads(second_path.read_text()) == {"whose": "second"}
    assert first_path.name == CONFIG_FILENAME
    assert str(first) in first_path.parts
    assert stat.S_IMODE(first_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(first_path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(first_path.parent.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(first_path.parent.parent.parent.stat().st_mode) == 0o700


def test_a_failed_write_names_neither_the_config_nor_the_workspace(tmp_path):
    marker = "CONFIGVALUEMARKER"
    workspace = tmp_path / "workspace"
    workspace.write_text("not a directory\n")

    with pytest.raises(AgentLaunchError) as caught:
        write_plugin_config({"token": marker}, workspace, uuid4())

    assert marker not in str(caught.value)
    assert str(workspace) not in str(caught.value)


def test_a_conversation_id_cannot_escape_the_workspace(tmp_path):
    with pytest.raises(ValueError):
        write_plugin_config({"mode": "fast"}, tmp_path, "../escaped")

    assert not Path(tmp_path, "escaped").exists()


def test_a_planted_automation_symlink_is_refused(tmp_path):
    """A cloned repository can plant ``.automation`` as a link to elsewhere."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    symlink_or_skip(outside, workspace / ".automation")

    with pytest.raises(AgentLaunchError):
        write_plugin_config({"token": "planted"}, workspace, uuid4())

    assert list(outside.iterdir()) == []


def test_a_planted_conversations_symlink_is_refused(tmp_path):
    """The same plant one level deeper, inside a real ``.automation``."""
    workspace = tmp_path / "workspace"
    (workspace / ".automation").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    symlink_or_skip(outside, workspace / ".automation" / "conversations")

    with pytest.raises(AgentLaunchError):
        write_plugin_config({"token": "planted"}, workspace, uuid4())

    assert list(outside.iterdir()) == []


def test_the_terminal_tool_carries_the_locator_and_other_tools_do_not():
    agent = _agent(Tool(name="file_editor"), Tool(name="terminal"))

    updated = with_terminal_env(agent, {CONFIG_PATH_ENV: "/workspace/.automation/c"})

    [file_editor, terminal] = updated.tools
    assert file_editor.params == {}
    assert terminal.params["env"] == {CONFIG_PATH_ENV: "/workspace/.automation/c"}
    # The input agent is untouched.
    assert agent.tools[1].params == {}


def test_a_terminal_tool_named_by_its_class_also_gets_the_locator():
    agent = _agent(Tool(name="TerminalTool"))

    updated = with_terminal_env(agent, {CONFIG_PATH_ENV: "/c"})

    [terminal] = updated.tools
    assert terminal.params["env"] == {CONFIG_PATH_ENV: "/c"}


def test_an_agent_without_a_terminal_tool_is_unchanged():
    agent = _agent(Tool(name="file_editor"))

    assert with_terminal_env(agent, {CONFIG_PATH_ENV: "/c"}) is agent
