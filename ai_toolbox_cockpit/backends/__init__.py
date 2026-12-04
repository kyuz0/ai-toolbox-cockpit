__all__ = ["BACKENDS", "backend_options"]


def __getattr__(name):
    # CPU preparation modules do not need to import the interactive backends.
    if name in __all__:
        from . import registry
        return getattr(registry, name)
    raise AttributeError(name)

