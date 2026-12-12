"""Central, explicit registries for environment, algorithm, and encoder plugins."""

from collections.abc import Callable
from typing import Any


class Registry:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, Any] = {}

    def register(self, name: str) -> Callable[[Any], Any]:
        def decorator(value: Any) -> Any:
            if name in self._items:
                raise ValueError(f"{self.kind} {name!r} is already registered")
            self._items[name] = value
            return value

        return decorator

    def get(self, name: str) -> Any:
        try:
            return self._items[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._items)) or "none"
            raise KeyError(f"Unknown {self.kind} {name!r}; registered: {available}") from exc

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._items))


env_registry = Registry("environment")
algo_registry = Registry("algorithm")
encoder_registry = Registry("encoder")

register_env = env_registry.register
register_algo = algo_registry.register
register_encoder = encoder_registry.register
