"""Vesuvius Challenge 5-Track Compounding Execution Flywheel."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("vesuvius-flywheel")
except PackageNotFoundError:
    __version__ = "0.1.0"

__all__ = ["__version__"]
