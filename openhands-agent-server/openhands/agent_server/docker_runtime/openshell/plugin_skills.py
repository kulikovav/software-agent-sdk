"""Copy the outer server's ambient plugin skills into a new sandbox."""

import ssl
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryFile
from uuid import uuid4

import httpx

from openhands.agent_server.docker_runtime.openshell.client import OpenShellGateway
from openhands.agent_server.docker_runtime.registry import ConversationContainer
from openhands.sdk.plugin import load_user_plugins
from openhands.sdk.skills.utils import find_skill_md


_UNPACK_SKILLS = """\
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

plugins, archive = map(Path, sys.argv[1:])
try:
    # The marker and all files appear together. A retried start keeps the
    # snapshot already delivered to this sandbox.
    if not (plugins / '.governed-skills').is_file():
        with TemporaryDirectory(dir=plugins.parent) as staging:
            with tarfile.open(archive, 'r:gz') as bundle:
                bundle.extractall(staging, filter='data')
            (Path(staging) / '.governed-skills').touch()
            try:
                Path(staging).rename(plugins)
            except OSError:
                if not (plugins / '.governed-skills').is_file():
                    raise
finally:
    archive.unlink(missing_ok=True)
"""


def _skill_files_only(member: tarfile.TarInfo) -> tarfile.TarInfo | None:
    # Never follow host links or transfer plugin MCP settings and git metadata.
    if not (member.isfile() or member.isdir()):
        return None
    if {".git", ".mcp.json", "mcp.json"}.intersection(PurePosixPath(member.name).parts):
        return None
    return member


def _archive_plugin_skills(bundle: tarfile.TarFile) -> int:
    count = 0
    for plugin in load_user_plugins():
        if not plugin.skills:
            continue
        # The sandbox's loader infers a skill-only plugin's name from its folder.
        # `installed` is reserved for the sandbox's own plugin store.
        if plugin.name in {"", ".", "..", "installed", ".governed-skills"} or (
            "/" in plugin.name or "\\" in plugin.name
        ):
            raise ValueError(f"Invalid sandbox plugin directory name: {plugin.name!r}")
        root = Path(plugin.path)
        sources = [root / "skills"]
        if not sources[0].exists():
            skill_file = find_skill_md(root)
            assert skill_file is not None  # The plugin loader found a root skill.
            sources = [
                skill_file,
                root / "scripts",
                root / "references",
                root / "assets",
            ]
        for source in sources:
            if source.exists():
                bundle.add(
                    source,
                    arcname=f"{plugin.name}/{source.name}",
                    filter=_skill_files_only,
                )
        count += 1
    return count


def seed_plugin_skills(
    container: ConversationContainer,
    persistence_dir: str,
    gateway: OpenShellGateway,
) -> int:
    """Install a skill snapshot before the inner server accepts a conversation."""
    with TemporaryFile() as archive:
        with tarfile.open(fileobj=archive, mode="w:gz") as bundle:
            count = _archive_plugin_skills(bundle)
        if not count:
            return 0
        archive.seek(0)
        archive_path = f"{persistence_dir}/.plugin-skills-{uuid4().hex}.tar.gz"
        verify = ssl.create_default_context(cafile=container.ca_bundle)
        response = httpx.post(
            f"{container.host}/api/file/upload",
            params={"path": archive_path},
            headers={"X-Session-API-Key": container.api_key},
            files={"file": ("plugin-skills.tar.gz", archive, "application/gzip")},
            verify=verify,
            timeout=30,
            trust_env=False,
        )
        response.raise_for_status()
    gateway.prepare_files(
        container.container_id,
        ["python", "-c", _UNPACK_SKILLS, f"{persistence_dir}/plugins", archive_path],
    )
    return count
