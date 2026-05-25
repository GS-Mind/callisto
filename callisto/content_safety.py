"""Stable public import for the ContentSafety detector."""

from callisto.content_safety_d7c_patched import ContentFinding, ContentSafetyDetector

__all__ = ["ContentFinding", "ContentSafetyDetector"]
