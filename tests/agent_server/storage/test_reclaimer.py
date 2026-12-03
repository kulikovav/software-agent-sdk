"""The reclaimer against a minimal storage: nothing here knows about Docker."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from openhands.agent_server.storage import Reclaimer, StoredRuntime, Tier


class FakeStorage:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.homes: dict[UUID, Path] = {}
        self.busy: set[UUID] = set()
        self.calls: list[str] = []
        self.deleted_in_idle: list[bool] = []
        self.fail_delete: set[UUID] = set()
        self.idle_depth = 0

    def add(self, *, busy: bool = False) -> tuple[UUID, Path]:
        conversation_id = uuid4()
        home = self.root / conversation_id.hex / "home"
        (home / ".cache" / "uv").mkdir(parents=True)
        (home / ".npm").mkdir()
        (home / ".bash_history").write_text("ls")
        self.homes[conversation_id] = home
        if busy:
            self.busy.add(conversation_id)
        return conversation_id, home

    def runtime(self, conversation_id: UUID) -> StoredRuntime | None:
        home = self.homes.get(conversation_id)
        if home is None or not home.parent.is_dir():
            return None
        return StoredRuntime(conversation_id, 0.0, home=home)

    def runtimes(self) -> list[StoredRuntime]:
        return [r for cid in self.homes if (r := self.runtime(cid)) is not None]

    @asynccontextmanager
    async def idle(self, conversation_id: UUID) -> AsyncIterator[bool]:
        self.idle_depth += 1
        try:
            yield conversation_id not in self.busy
        finally:
            self.idle_depth -= 1

    def archive(self, conversation_id: UUID) -> list[Path]:
        self.calls.append("archive")
        return [self.root / conversation_id.hex]

    def delete_runtime(self, conversation_id: UUID) -> None:
        if conversation_id in self.fail_delete:
            raise RuntimeError("gateway unavailable")
        self.deleted_in_idle.append(self.idle_depth > 0)
        self.calls.append("delete")

    async def on_archived(self, conversation_id: UUID) -> None:
        pass


@pytest.mark.asyncio
async def test_on_stop_drops_caches_and_keeps_the_rest(tmp_path):
    storage = FakeStorage(tmp_path)
    conversation_id, home = storage.add()
    reclaimer = Reclaimer(storage)

    await reclaimer.on_stop(conversation_id)
    await reclaimer.trash.drain()

    assert not (home / ".cache").exists() and not (home / ".npm").exists()
    assert (home / ".bash_history").read_text() == "ls"


@pytest.mark.asyncio
async def test_busy_runtime_is_left_alone(tmp_path):
    storage = FakeStorage(tmp_path)
    conversation_id, home = storage.add(busy=True)
    reclaimer = Reclaimer(storage)

    await reclaimer.on_stop(conversation_id)
    await reclaimer.start()
    await reclaimer.trash.drain()

    assert (home / ".cache").is_dir()


@pytest.mark.asyncio
async def test_start_reclaims_every_idle_runtime(tmp_path):
    storage = FakeStorage(tmp_path)
    homes = [storage.add()[1] for _ in range(3)]
    reclaimer = Reclaimer(storage)

    await reclaimer.start()
    await reclaimer.trash.drain()

    assert not any((home / ".cache").exists() for home in homes)
    assert list(reclaimer.trash.dir.iterdir()) == []


@pytest.mark.asyncio
async def test_unknown_runtime_is_a_no_op(tmp_path):
    reclaimer = Reclaimer(FakeStorage(tmp_path))

    await reclaimer.on_stop(uuid4())

    assert not reclaimer.trash.dir.exists()


@pytest.mark.asyncio
async def test_archiving_marks_the_runtime_before_deleting_the_sandbox(tmp_path):
    storage = FakeStorage(tmp_path)
    conversation_id, _ = storage.add()
    reclaimer = Reclaimer(storage)
    runtime = storage.runtime(conversation_id)
    assert runtime is not None

    assert await reclaimer.reclaim(runtime, Tier.RUNTIME) is True

    assert storage.calls == ["archive", "delete"]
    assert storage.deleted_in_idle == [False]
    await reclaimer.trash.drain()
    assert not (tmp_path / conversation_id.hex).exists()


@pytest.mark.asyncio
async def test_failed_external_delete_leaves_the_runtime_for_retry(tmp_path):
    storage = FakeStorage(tmp_path)
    conversation_id, home = storage.add()
    storage.fail_delete.add(conversation_id)
    reclaimer = Reclaimer(storage)
    runtime = storage.runtime(conversation_id)
    assert runtime is not None

    with pytest.raises(RuntimeError, match="gateway unavailable"):
        await reclaimer.reclaim(runtime, Tier.RUNTIME)

    assert storage.calls == ["archive"]
    assert storage.runtime(conversation_id) is not None
    assert home.is_dir()


@pytest.mark.asyncio
async def test_a_retry_after_a_failed_delete_archives_the_runtime(tmp_path):
    storage = FakeStorage(tmp_path)
    conversation_id, _ = storage.add()
    storage.fail_delete.add(conversation_id)
    reclaimer = Reclaimer(storage)
    runtime = storage.runtime(conversation_id)
    assert runtime is not None

    with pytest.raises(RuntimeError):
        await reclaimer.reclaim(runtime, Tier.RUNTIME)
    storage.fail_delete.clear()

    assert await reclaimer.reclaim(runtime, Tier.RUNTIME) is True
    assert storage.calls == ["archive", "archive", "delete"]


@pytest.mark.asyncio
async def test_a_busy_runtime_is_not_archived_or_deleted(tmp_path):
    storage = FakeStorage(tmp_path)
    conversation_id, home = storage.add(busy=True)
    reclaimer = Reclaimer(storage)
    runtime = storage.runtime(conversation_id)
    assert runtime is not None

    assert await reclaimer.reclaim(runtime, Tier.RUNTIME) is False

    assert storage.calls == []
    assert home.is_dir()


@pytest.mark.asyncio
async def test_one_failed_delete_does_not_stop_the_retention_pass(tmp_path):
    storage = FakeStorage(tmp_path)
    failing, _ = storage.add()
    healthy, _ = storage.add()
    storage.fail_delete.add(failing)
    reclaimer = Reclaimer(storage, retention_days=7)

    await reclaimer.run_pass()

    assert storage.runtime(failing) is not None
    assert storage.runtime(healthy) is None
