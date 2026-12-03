from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


AUTOMATION_BUNDLE_MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
AUTOMATION_BUNDLE_ENV_MAX_ENTRIES = 32
AUTOMATION_BUNDLE_ENV_MAX_BYTES = 64 * 1024

_ENV_NAME_MESSAGE = "automation bundle env keys must match [A-Za-z_][A-Za-z0-9_]*"


def _validated_bundle_env(
    env: Mapping[str, str], secret_env: Mapping[str, str]
) -> None:
    if set(env) & set(secret_env):
        raise ValueError("automation bundle env and secret_env share a key")
    for name in (*env, *secret_env):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError(_ENV_NAME_MESSAGE)
    if len(env) + len(secret_env) > AUTOMATION_BUNDLE_ENV_MAX_ENTRIES:
        raise ValueError("The automation bundle names too many env entries")
    if sum(len(value) for value in env.values()) > AUTOMATION_BUNDLE_ENV_MAX_BYTES:
        raise ValueError("The automation bundle env is too large")
    if any("\x00" in value for value in env.values()):
        raise ValueError("The automation bundle env contains a NUL byte")


class AutomationBundle(BaseModel):
    """An automation bundle a governed start carries into its sandbox.

    The archive is untrusted input from an automation author. The server that
    runs the conversation in a sandbox validates and extracts it into the
    conversation's workspace, writes ``config`` as ``config.json`` at the
    extracted root, runs ``setup_script_path`` once if given, then starts
    ``entrypoint`` there. The start is a one-shot instruction: it is not
    conversation state.
    """

    entrypoint: str = Field(
        min_length=1,
        max_length=2000,
        description=(
            "Shell command that runs inside the extracted root. Automation run "
            "output comes from the command's bash events."
        ),
    )
    setup_script_path: str | None = Field(
        default=None,
        description=(
            "Optional path, relative to the extracted root, of a script to run "
            "once with bash before `entrypoint`."
        ),
    )
    config: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "JSON written as `config.json` at the extracted root, beside the "
            "entrypoint."
        ),
    )
    tarball_b64: str = Field(
        min_length=1,
        description=(
            "Base64 of a gzipped tar holding the bundle. The archive is "
            "validated and size-capped before extraction; it is never logged."
        ),
    )
    env: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Non-secret environment variables set for the entrypoint's bash "
            "process: run context the starting service owns, never "
            "credentials. Values reach the process environment only; they "
            "are never logged, persisted, or echoed in errors."
        ),
    )
    secret_env: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Environment variable name mapped to a key of the start's "
            "`secrets`. The server running the conversation resolves each "
            "value in process and sets it for the entrypoint; no value rides "
            "this field, and a key the start did not carry refuses the start."
        ),
    )

    @field_validator("setup_script_path")
    @classmethod
    def _reject_blank_setup_script(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("setup_script_path must not be blank")
        return value

    @model_validator(mode="after")
    def _validate_env_maps(self) -> AutomationBundle:
        _validated_bundle_env(self.env, self.secret_env)
        return self
