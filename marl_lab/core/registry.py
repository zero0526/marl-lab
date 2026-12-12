from typing import Any, Callable

ENV_REGISTRY: dict[str, type] = {}
RENDERER_REGISTRY: dict[str, Callable[[], type]] = {}

def register_env(name: str):
    def decorator(cls: type) -> type:
        ENV_REGISTRY[name] = cls
        return cls
    return decorator

def register_renderer(name: str):
    """Đăng ký renderer tách biệt để quá trình train headless không import Pygame."""
    def decorator(cls: type) -> type:
        RENDERER_REGISTRY[name] = lambda: cls
        return cls
    return decorator

def make_env(name: str, **kwargs: Any):
    if name not in ENV_REGISTRY:
        raise KeyError(f"Env '{name}' chưa được đăng ký. Hiện có: {list(ENV_REGISTRY)}")
    return ENV_REGISTRY[name](**kwargs)