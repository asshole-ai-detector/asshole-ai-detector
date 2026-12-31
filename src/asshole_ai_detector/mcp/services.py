"""Explicit service bindings; no models, network clients or default fake results."""

from collections.abc import Awaitable, Callable, Mapping
from typing import Any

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


# Turns raw tool arguments into the arguments that are validated, e.g. filling
# unset retrieval parameters with the configured values. Must not raise.
InputResolver = Callable[[Mapping[str, Any]], Mapping[str, Any]]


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
        self._resolvers: dict[str, InputResolver] = {}

    def bind[I: BaseModel, O: BaseModel](
        self,
        contract: ToolContract[I, O],
        handler: Callable[[I], Awaitable[O]],
        *,
        resolve_input: InputResolver | None = None,
    ) -> None:
        """Bind ``handler``; ``resolve_input`` runs on the arguments before validation.

        Resolving before validation lets server settings fill unset fields, so
        cross-field checks (such as ``dense >= rerank >= evidence``) see the
        values that will actually be used, not the schema defaults.
        """

        async def validated_handler(request: BaseModel) -> BaseModel:
            # Validate here too so service adapters cannot bypass the boundary.
            # exclude_unset keeps only the fields the caller set, so the
            # resolver can fill the rest (resolving twice gives the same result).
            arguments: Mapping[str, Any] = request.model_dump(exclude_unset=True)
            if resolve_input is not None:
                arguments = resolve_input(arguments)
            typed_request = contract.input_model.model_validate(arguments)
            response = await handler(typed_request)
            if not isinstance(response, contract.output_model):
                raise InvalidServiceOutput
            # Revalidate even existing model instances (which may be mutated or
            # built with model_construct); Pydantic otherwise trusts instances.
            return contract.output_model.model_validate(response.model_dump())

        self._handlers[contract.name] = validated_handler
        if resolve_input is not None:
            self._resolvers[contract.name] = resolve_input
        else:
            self._resolvers.pop(contract.name, None)

    def validate_input[I: BaseModel](
        self, contract: ToolContract[I, Any], arguments: Mapping[str, Any]
    ) -> I:
        """Resolve (if the tool has a resolver) and validate; raises ValidationError."""
        resolver = self._resolvers.get(contract.name)
        if resolver is not None:
            arguments = resolver(arguments)
        return contract.input_model.model_validate(arguments)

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
        registry._resolvers = self._resolvers.copy()
        return registry
