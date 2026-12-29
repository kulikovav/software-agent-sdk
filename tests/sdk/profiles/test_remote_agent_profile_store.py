"""The shared agent-profile store speaks the agent server's HTTP contract."""

from __future__ import annotations

import json
from uuid import UUID

import httpx
import pytest

from openhands.sdk.errors import UpstreamFailed
from openhands.sdk.profiles import (
    OpenHandsAgentProfile,
    ProfileLimitExceeded,
    RemoteAgentProfileStore,
    save_profile_preserving_identity,
)


CANONICAL_ID = "11111111-1111-4111-8111-111111111111"
BASE_URL = "http://discovery.test/api/discovery/agent-profiles"


def install_transport(monkeypatch, handler) -> None:
    real_client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
    )


def test_remote_store_uses_the_canonical_identity(monkeypatch):
    profiles: dict[str, dict] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-session-api-key"] == "secret"
        name = request.url.path.removeprefix("/api/discovery/agent-profiles").strip("/")
        if request.method == "GET" and not name:
            return httpx.Response(
                200,
                json={
                    "profiles": [
                        {"id": value["id"], "name": key}
                        for key, value in profiles.items()
                    ],
                    "active_agent_profile_id": None,
                },
            )
        if request.method == "POST" and name.endswith("/rename"):
            old_name = name.removesuffix("/rename")
            new_name = json.loads(request.content)["new_name"]
            profiles[new_name] = profiles.pop(old_name)
            profiles[new_name]["name"] = new_name
            return httpx.Response(200, json={"name": new_name, "message": "renamed"})
        if request.method == "POST":
            body = json.loads(request.content)
            body["id"] = CANONICAL_ID
            body["revision"] = int(profiles.get(name, {}).get("revision", -1)) + 1
            profiles[name] = body
            return httpx.Response(201, json={"name": name, "message": "saved"})
        if request.method == "DELETE":
            profiles.pop(name, None)
            return httpx.Response(200, json={"name": name, "message": "deleted"})
        if name in profiles:
            return httpx.Response(200, json={"name": name, "profile": profiles[name]})
        return httpx.Response(404, json={"detail": "not found"})

    install_transport(monkeypatch, handler)
    store = RemoteAgentProfileStore(BASE_URL, "secret")

    assert store.list() == []
    saved = save_profile_preserving_identity(
        store, OpenHandsAgentProfile(name="default", llm_profile_ref="llm")
    )

    assert str(saved.id) == CANONICAL_ID
    assert saved.revision == 0
    assert store.name_for_id(CANONICAL_ID) == "default"
    assert store.list() == ["default.json"]

    store.set_llm_profile_ref("default", "other-llm")
    reloaded = store.load("default")
    assert isinstance(reloaded, OpenHandsAgentProfile)
    assert reloaded.llm_profile_ref == "other-llm"

    store.rename("default", "renamed")
    assert store.name_for_id(CANONICAL_ID) == "renamed"

    store.delete("renamed")
    store.delete("renamed")  # A second delete is a no-op, like the file store.
    assert store.list() == []


def test_remote_store_maps_the_profile_limit(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(409, json={"detail": "Agent profile limit reached (50)."})

    install_transport(monkeypatch, handler)
    store = RemoteAgentProfileStore(BASE_URL, "secret")

    with pytest.raises(ProfileLimitExceeded):
        store.save(OpenHandsAgentProfile(name="default", llm_profile_ref="llm"))


def test_remote_store_reports_an_unreachable_route(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    install_transport(monkeypatch, handler)
    store = RemoteAgentProfileStore(BASE_URL, "secret")

    with pytest.raises(UpstreamFailed):
        store.list()


def test_remote_store_loads_a_profile_document(monkeypatch):
    profile = OpenHandsAgentProfile(name="default", llm_profile_ref="llm")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"name": "default", "profile": profile.model_dump(mode="json")},
        )

    install_transport(monkeypatch, handler)
    store = RemoteAgentProfileStore(BASE_URL, "secret")

    loaded = store.load("default")

    assert isinstance(loaded, OpenHandsAgentProfile)
    assert loaded.id == UUID(str(profile.id))
