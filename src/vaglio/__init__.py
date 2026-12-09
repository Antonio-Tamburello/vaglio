"""Vaglio: how far can you trust your LLM judge?

A small RAG over EU law produces answers, a person labels them, and several LLM
judges are measured against the person. `vaglio.cli` is the entry point.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("vaglio")
except PackageNotFoundError:  # pragma: no cover - only when running from a raw checkout
    __version__ = "0.0.0"

__all__ = ["__version__"]
