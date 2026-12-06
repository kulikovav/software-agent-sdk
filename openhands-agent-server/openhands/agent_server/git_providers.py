"""Deliver a stored git provider instance to every conversation.

The Canvas Integrations page stores one canonical instance URL per provider
under ``misc_settings.git_providers``. The token stays in the secrets store;
the URL is not a credential. A conversation needs the URL, the CLI host, and,
for an instance served under a path, the subfolder. Nothing here reads or logs
a token value.

A local conversation gets the variables on its terminal tool. A conversation
that runs in a container or a governed sandbox gets them through that
runtime's environment, because the host leaves the tool set to the runtime.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, Final
from urllib.parse import urlsplit

from openhands.agent_server.persistence.models import PersistedSettings, Secrets
from openhands.agent_server.persistence.store import FileSecretsStore, FileSettingsStore
from openhands.agent_server.plugin_config import with_terminal_env
from openhands.sdk.agent import AgentBase
from openhands.sdk.conversation.request import AgentLaunchAdditions


logger = logging.getLogger(__name__)

PROVIDERS: Final[tuple[str, str]] = ("github", "gitlab")
PROVIDER_NAMES: Final[dict[str, str]] = {"github": "GitHub", "gitlab": "GitLab"}
MISC_SETTINGS_KEY: Final[str] = "git_providers"
LEGACY_HOST_SECRETS: Final[dict[str, str]] = {
    "github": "GITHUB_HOST",
    "gitlab": "GITLAB_HOST",
}


def validate_instance_url(value: object) -> str | None:
    """Return the canonical URL, ``None`` for a blank value, or raise.

    The stored form is scheme, host, optional port, and optional path without
    a trailing slash. User information, queries, and fragments stay out: a
    provider instance URL has no use for them, and a credential in the setting
    would defeat the point of moving it out of the secrets store.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("An instance URL must be a string")
    candidate = value.strip()
    if not candidate:
        return None
    if candidate.endswith("/"):
        raise ValueError("The instance URL must not end with a slash")
    try:
        parsed = urlsplit(candidate)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("The instance URL is not a valid URL") from exc
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError("The instance URL must start with http:// or https://")
    if not parsed.hostname:
        raise ValueError("The instance URL must name a host")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("The instance URL must not include user information")
    if parsed.query or parsed.fragment:
        raise ValueError("The instance URL must not include a query or fragment")
    host = parsed.hostname.lower()
    netloc = f"[{host}]" if ":" in host else host
    if port is not None and port != (443 if scheme == "https" else 80):
        netloc = f"{netloc}:{port}"
    return f"{scheme}://{netloc}{parsed.path}"


def instance_urls(misc_settings: Mapping[str, Any] | None) -> dict[str, str]:
    """The valid instance URL of each provider, ignoring an invalid value."""
    providers = misc_settings.get(MISC_SETTINGS_KEY) if misc_settings else None
    if not isinstance(providers, Mapping):
        return {}
    result: dict[str, str] = {}
    for provider in PROVIDERS:
        try:
            url = validate_instance_url(providers.get(provider))
        except ValueError:
            # Never echo the value: a malformed one may carry user information.
            logger.warning("Ignoring an invalid stored %s instance URL", provider)
            continue
        if url:
            result[provider] = url
    return result


def instance_host(url: str) -> str:
    """The host and optional port of a canonical instance URL."""
    parsed = urlsplit(url)
    assert parsed.hostname is not None
    host = parsed.hostname.lower()
    netloc = f"[{host}]" if ":" in host else host
    return netloc if parsed.port is None else f"{netloc}:{parsed.port}"


def instance_subfolder(url: str) -> str | None:
    """The path a provider is served under, or ``None`` at the domain root."""
    return urlsplit(url).path.strip("/") or None


def instance_environment(misc_settings: Mapping[str, Any] | None) -> dict[str, str]:
    """The terminal variables that name each configured provider instance."""
    environment: dict[str, str] = {}
    for provider, url in instance_urls(misc_settings).items():
        prefix = provider.upper()
        environment[f"{prefix}_INSTANCE_URL"] = url
        environment[f"{prefix}_INSTANCE_HOST"] = instance_host(url)
        subfolder = instance_subfolder(url)
        if subfolder is None:
            continue
        if provider == "gitlab":
            # glab reads GITLAB_SUBFOLDER for an instance served under a path.
            environment["GITLAB_SUBFOLDER"] = subfolder
        else:
            environment[f"{prefix}_INSTANCE_SUBFOLDER"] = subfolder
    return environment


def _provider_section(provider: str, url: str) -> str:
    host = instance_host(url)
    subfolder = instance_subfolder(url)
    lines = [
        f"- {PROVIDER_NAMES[provider]}: {url}",
        f"  CLI host: {host}",
    ]
    if provider == "gitlab":
        api_root = f"{url}/api/v4"
        lines.extend(
            [
                f"  API root: {api_root}",
                "  Token variable: GITLAB_TOKEN (reference it by name only; "
                "never print its value)",
                '  API call: curl -fsS -H "PRIVATE-TOKEN: $GITLAB_TOKEN" '
                '"$GITLAB_INSTANCE_URL/api/v4/<path>"',
                '  CLI call: GITLAB_TOKEN="$GITLAB_TOKEN" '
                'GITLAB_HOST="$GITLAB_INSTANCE_HOST" glab <command>',
                "  Name the token on each CLI command: glab reads it from the "
                "environment and sends it only to the host that GITLAB_HOST "
                "names. Do not set GITLAB_HOST for the whole session, because "
                "it takes precedence over the git remotes of other "
                "repositories.",
            ]
        )
        if subfolder is not None:
            lines.append(
                "  This instance is served under a path. GITLAB_SUBFOLDER is "
                "set in the environment, and glab reads it."
            )
    else:
        api_root = f"{url}/api/v3"
        lines.extend(
            [
                f"  API root: {api_root}",
                "  Token variable: GITHUB_TOKEN (reference it by name only; "
                "never print its value)",
                '  API call: curl -fsS -H "Authorization: Bearer $GITHUB_TOKEN" '
                '"$GITHUB_INSTANCE_URL/api/v3/<path>"',
                '  CLI call: GH_HOST="$GITHUB_INSTANCE_HOST" '
                'GH_ENTERPRISE_TOKEN="$GITHUB_TOKEN" gh <command>',
                "  Name the token on each CLI command. gh sends "
                "GH_ENTERPRISE_TOKEN to the host that GH_HOST names.",
            ]
        )
        if subfolder is not None:
            lines.append(f"  This instance is served under the path {subfolder}.")
    return "\n".join(lines)


def instance_context(misc_settings: Mapping[str, Any] | None) -> str | None:
    """The system-message context that names each configured instance."""
    urls = instance_urls(misc_settings)
    if not urls:
        return None
    sections = [_provider_section(provider, url) for provider, url in urls.items()]
    return "Git provider instances configured for this deployment:\n" + "\n".join(
        sections
    )


def with_instance_context(
    additions: AgentLaunchAdditions | None,
    misc_settings: Mapping[str, Any] | None,
) -> AgentLaunchAdditions | None:
    """Append the instance context to the launch-time system suffix."""
    context = instance_context(misc_settings)
    if context is None:
        return additions
    standing = (additions.system_message_suffix_append or "") if additions else ""
    suffix = context if not standing else f"{standing}\n\n{context}"
    if additions is None:
        return AgentLaunchAdditions(system_message_suffix_append=suffix)
    return additions.model_copy(update={"system_message_suffix_append": suffix})


def with_instance_environment(
    agent: AgentBase, misc_settings: Mapping[str, Any] | None
) -> AgentBase:
    """Give the agent's terminal tool the configured instance variables."""
    environment = instance_environment(misc_settings)
    if not environment:
        return agent
    return with_terminal_env(agent, environment)


def _legacy_secret_name(secrets: Secrets, expected: str) -> str | None:
    """The one stored spelling of ``expected``, or ``None`` when ambiguous."""
    matches = [name for name in secrets.custom_secrets if name.upper() == expected]
    if len(matches) > 1:
        logger.warning(
            "Skipping the %s instance migration: its legacy secret has more "
            "than one case spelling",
            expected,
        )
        return None
    return matches[0] if matches else None


def _store_instance(
    settings_store: FileSettingsStore, provider: str, value: str
) -> bool:
    """Store the instance URL unless the setting already holds one, then read
    the setting back. Returns whether it now holds a valid URL for
    ``provider``.

    The write goes through the store's locked, strict update, so it can never
    write a secret it could not decrypt back as ``null``.
    """
    try:
        settings_store.update(
            lambda settings: (
                settings
                if provider in instance_urls(settings.misc_settings)
                else _with_instance(settings, provider, value)
            )
        )
        settings = settings_store.load_existing()
    except Exception:
        logger.warning(
            "Keeping the %s host secret: its setting could not be verified",
            provider,
            exc_info=True,
        )
        return False
    return settings is not None and provider in instance_urls(settings.misc_settings)


def _with_instance(
    settings: PersistedSettings, provider: str, value: str
) -> PersistedSettings:
    settings.update({"misc_settings_diff": {MISC_SETTINGS_KEY: {provider: value}}})
    return settings


def migrate_legacy_host_secrets(
    settings_store: FileSettingsStore, secrets_store: FileSecretsStore
) -> None:
    """Move a legacy host secret into ``misc_settings.git_providers``.

    Idempotent and best-effort: nothing here can stop the server. The setting
    is written and read back before the legacy secret is deleted, so a crash
    between the two leaves the secret for the next start, which then finds the
    setting set and deletes the stale secret. A secret whose value is not an
    instance URL is not ours to move. An ambiguous case spelling or an
    unreadable store leaves the secret alone too; that keeps the old Canvas
    working until an operator resolves it.
    """
    try:
        secrets = secrets_store.load(strict=True)
    except Exception:
        logger.warning("Skipping the git provider instance migration", exc_info=True)
        return
    if secrets is None:
        return

    for provider, expected in LEGACY_HOST_SECRETS.items():
        name = _legacy_secret_name(secrets, expected)
        if name is None:
            continue
        secret = secrets.custom_secrets[name].secret
        if secret is None:
            continue
        try:
            value = validate_instance_url(secret.get_secret_value())
        except ValueError:
            logger.warning(
                "Keeping the %s host secret: its value is not a valid instance URL",
                provider,
            )
            continue
        if value is None:
            continue
        if not _store_instance(settings_store, provider, value):
            continue
        try:
            secrets_store.delete_secret(name)
        except Exception:
            # The setting is already written, so the next start deletes the
            # stale secret.
            logger.warning(
                "Could not delete a migrated git provider host secret",
                exc_info=True,
            )


__all__ = [
    "LEGACY_HOST_SECRETS",
    "MISC_SETTINGS_KEY",
    "PROVIDERS",
    "instance_context",
    "instance_environment",
    "instance_host",
    "instance_subfolder",
    "instance_urls",
    "migrate_legacy_host_secrets",
    "validate_instance_url",
    "with_instance_context",
    "with_instance_environment",
]
