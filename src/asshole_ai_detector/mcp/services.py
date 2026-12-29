"""Explicit service bindings; no models, network clients or default fake results."""

from collections.abc import Awaitable, Callable

from pydantic import BaseModel

from .contracts import ToolContract

# Fixed public messages per unavailability reason; never exception text.
UNAVAILABLE_MESSAGES = {
    "not_bound": "No available implementation for this tool.",
    "loading": "The backend is still loading; retry shortly.",
    "load_failed": "The backend failed to load; check the server log and configuration.",
    "remote_unreachable": "The remote inference service is unreachable.",
    "closed": "The backend has been shut down.",
}


class ServiceUnavailable(Exception):
    """The requested service is not configured or is temporarily unavailable.

    ``reason`` selects a fixed public message; any other value (or exception
    text) is never shown to clients.
    """

    def __init__(self, reason: str = "not_bound") -> None:
        super().__init__(reason)
        self.reason = reason if reason in UNAVAILABLE_MESSAGES else "not_bound"


class ServiceTimeout(Exception):
    """A bound backend did not answer within the tool timeout (MCP-02)."""


class BackendError(Exception):
    """A bound backend failed (model, index or remote error); details stay in logs."""


class InvalidRequest(Exception):
    """A request passed its schema but is invalid once server settings apply.

    For example, retrieval parameters that break ``dense >= rerank >= evidence``
    after being merged with the configured values. Reported as invalid_input.
    """


class InvalidServiceOutput(Exception):
    """A service returned data incompatible with its declared contract."""


class ServiceRegistry:
    """Bind async typed callables explicitly; an empty registry is unavailable.

    Ownership of service resources remains with the caller. Bindings are made
    before constructing the server. No import or environment variable enables
    a service implicitly.
    """

    def __init__(self) -> None:
        self._handlers: dict[str, Callable[[BaseModel], Awaitable[BaseModel]]] = {}

    def bind[I: BaseModel, O: BaseModel](
        self,
        contract: ToolContract[I, O],
        handler: Callable[[I], Awaitable[O]],
    ) -> None:
        async def validated_handler(request: BaseModel) -> BaseModel:
            # Validate here too so service adapters cannot bypass the boundary.
            # exclude_unset keeps which fields the caller actually set (e.g. a
            # partial retrieval parameters override), so adapters can tell
            # explicit values from schema defaults.
            typed_request = contract.input_model.model_validate(
                request.model_dump(exclude_unset=True)
            )
            response = await handler(typed_request)
            if not isinstance(response, contract.output_model):
                raise InvalidServiceOutput
            # Revalidate even existing model instances (which may be mutated or
            # built with model_construct); Pydantic otherwise trusts instances.
            return contract.output_model.model_validate(response.model_dump())

        self._handlers[contract.name] = validated_handler

    def available(self, name: str) -> bool:
        return name in self._handlers

    async def invoke(self, name: str, request: BaseModel) -> BaseModel:
        handler = self._handlers.get(name)
        if handler is None:
            raise ServiceUnavailable
        return await handler(request)

    def copy(self) -> "ServiceRegistry":
        registry = ServiceRegistry()
        registry._handlers = self._handlers.copy()
        return registry
