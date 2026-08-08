"""Synthetic grayscale test-image generation (SyntheticImageGenerator).

Needs numpy (and matplotlib for `save_previews`), which ship as an optional
`image` extra, so they're resolved lazily: importing `ask.image` never forces
them in, only actually using `SyntheticImageGenerator` or `save_previews` does.
"""
__all__ = ["SyntheticImageGenerator", "save_previews"]


def __getattr__(name):
    if name in __all__:
        from . import generator

        return getattr(generator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
