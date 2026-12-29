"""An ``AgentProfileStoreProtocol`` backed by the deployment's shared library.

A governed server points ``OH_AGENT_PROFILE_STORE_URL`` at the discovery route
that forwards to the ingress store. The ingress mints every id, so two servers
that read the same route report the same id for the same profile. This store
only translates the protocol into HTTP; it holds no profile state.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from uuid import UUID

import httpx

from openhands.sdk.errors import (
    Forbidden,
    Invalid,
    OperationFailed,
    Unauthenticated,
    UpstreamFailed,
)
from openhands.sdk.profiles.agent_profile import (
    OpenHandsAgentProfile,
    validate_agent_profile,
)
from openhands.sdk.profiles.agent_profile_store import (
    ProfileLimitExceeded,
    canonical_profile_name,
)


if TYPE_CHECKING:
    from openhands.sdk.profiles.agent_profile import ACPAgentProfile


class RemoteAgentProfileStore:
    """The shared agent-profile library over HTTP.

    The route answers the agent server's own ``/api/agent-profiles`` contract:
    a list document, a detail document, and a mutation document. A 404 on a
    delete is a no-op, like the file store; a 409 from a save is the profile
    limit, and a 409 from a rename is a name clash.
    """

    def __init__(self, url: str, api_key: str, *, timeout: float = 30.0) -> None:
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._lock = threading.RLock()

    @contextmanager
    def lock(self, timeout: float = 30.0) -> Iterator[None]:
        """A local re-entrant guard.

        The canonical store serializes concurrent writes; this guard only keeps
        the protocol's read-modify-write helpers coherent inside one process.
        """
        del timeout  # The protocol's lock timeout has no local wait.
        with self._lock:
            yield

    def _request(
        self,
        method: str,
        suffix: str = "",
        *,
        json_body: dict[str, Any] | None = None,
        missing_ok: bool = False,
    ) -> httpx.Response:
        headers = {"X-Session-API-Key": self.api_key}
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.request(
                    method,
                    f"{self.url}{suffix}",
                    headers=headers,
                    json=json_body,
                )
        except httpx.HTTPError as error:
            raise UpstreamFailed(
                f"the agent profile store is unreachable: {error}"
            ) from error
        if response.status_code == 404 and missing_ok:
            return response
        self._raise_for_status(response)
        return response

    @staticmethod
    def _detail(response: httpx.Response) -> str:
        try:
            payload = response.json()
        except ValueError:
            return response.text[:400]
        if isinstance(payload, dict):
            detail = payload.get("detail", payload.get("error"))
            if isinstance(detail, str):
                return detail
            if detail is not None:
                return json.dumps(detail)
        return str(payload)

    def _raise_for_status(self, response: httpx.Response) -> None:
        if 200 <= response.status_code < 300:
            return
        detail = self._detail(response)
        if response.status_code == 404:
            raise FileNotFoundError(detail)
        if response.status_code == 409:
            if "limit" in detail.lower():
                raise ProfileLimitExceeded(detail)
            raise FileExistsError(detail)
        if response.status_code == 422:
            raise Invalid(detail)
        if response.status_code == 401:
            raise Unauthenticated(detail)
        if response.status_code == 403:
            raise Forbidden(detail)
        if response.status_code >= 500:
            raise UpstreamFailed(detail)
        raise OperationFailed(detail)

    @staticmethod
    def _summaries(response: httpx.Response) -> list[dict[str, Any]]:
        try:
            payload = response.json()
        except ValueError as error:
            raise Invalid("the agent profile store answered a non-JSON list") from error
        profiles = payload.get("profiles") if isinstance(payload, dict) else None
        if not isinstance(profiles, list):
            raise Invalid("the agent profile store answered no profile list")
        summaries: list[dict[str, Any]] = []
        for item in profiles:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                raise Invalid("the agent profile store answered an invalid summary")
            summaries.append(item)
        return summaries

    def list(self) -> list[str]:
        return [f"{summary['name']}.json" for summary in self.list_summaries()]

    def list_summaries(self) -> list[dict[str, Any]]:
        return self._summaries(self._request("GET"))

    def save(
        self,
        profile: OpenHandsAgentProfile | ACPAgentProfile,
        *,
        max_profiles: int | None = None,
    ) -> None:
        # The canonical store owns the id, the revision, and the profile limit.
        del max_profiles
        self._request(
            "POST", f"/{profile.name}", json_body=profile.model_dump(mode="json")
        )

    def load(self, name: str) -> OpenHandsAgentProfile | ACPAgentProfile:
        response = self._request("GET", f"/{name}")
        try:
            payload = response.json()
        except ValueError as error:
            raise Invalid(
                "the agent profile store answered a non-JSON profile"
            ) from error
        profile = payload.get("profile") if isinstance(payload, dict) else None
        if not isinstance(profile, dict):
            raise Invalid(f"the agent profile store answered no profile for {name!r}")
        return validate_agent_profile(profile)

    def delete(self, name: str) -> None:
        self._request("DELETE", f"/{name}", missing_ok=True)

    def rename(self, old_name: str, new_name: str) -> None:
        self._request("POST", f"/{old_name}/rename", json_body={"new_name": new_name})

    def set_llm_profile_ref(
        self, name: str, new_ref: str, old_ref: str | None = None
    ) -> None:
        # ponytail: a ref-only route on the ingress would keep the file store's
        # no-revision-bump edit. Until a second caller needs it, load + save is
        # enough; the cost is one revision bump per cascade.
        profile = self.load(name)
        if not isinstance(profile, OpenHandsAgentProfile):
            return
        old_key = canonical_profile_name(old_ref or profile.llm_profile_ref or "")
        update: dict[str, Any] = {}
        rewrote_default = canonical_profile_name(profile.llm_profile_ref) == old_key
        if rewrote_default:
            update["llm_profile_ref"] = new_ref
        refs = profile.available_llm_profile_refs
        if isinstance(refs, list):
            rewritten = [
                new_ref
                if isinstance(ref, str) and canonical_profile_name(ref) == old_key
                else ref
                for ref in refs
            ]
            if rewrote_default and new_ref not in rewritten:
                rewritten.insert(0, new_ref)
            deduped = list(dict.fromkeys(rewritten))
            if deduped != refs:
                update["available_llm_profile_refs"] = deduped
        if update:
            self.save(profile.model_copy(update=update))

    def name_for_id(self, profile_id: str | UUID) -> str | None:
        target = str(profile_id)
        for summary in self.list_summaries():
            if str(summary.get("id")) == target:
                return str(summary["name"])
        return None
