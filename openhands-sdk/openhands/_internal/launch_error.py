from typing import Any


class AgentLaunchError(ValueError):
    """A launch request that cannot be satisfied as given."""

    code = "invalid_agent_launch"

    def to_detail(self) -> dict[str, Any]:
        return {"code": self.code, "message": str(self)}
