"""The exceptions this package raises.

Every refusal is a `RelabelError`, which is a `ValueError`, so a caller that
already catches `ValueError` keeps working. The subclasses say which input was
wrong: an experiment definition, an artifacts tree, or a bundle on disk.
"""

from __future__ import annotations

__all__ = ["RelabelError", "ArtifactError", "BundleError"]


class RelabelError(ValueError):
    """An experiment definition or a draw request is ill-defined."""


class ArtifactError(RelabelError):
    """A published artifacts tree is missing, malformed or inconsistent."""


class BundleError(RelabelError):
    """An exported bundle is missing, malformed or does not match its hashes."""
