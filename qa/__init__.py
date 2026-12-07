"""Quality assurance package for Agy Document Translator."""

from qa.completeness import (
    CompletenessReport,
    check_completeness,
    detect_zawgyi,
    has_myanmar_unicode,
    normalize_myanmar_unicode_canonical,
)
from qa.rendering import (
    RenderingReport,
    check_epub_rendering,
    check_rendering,
)

__all__ = [
    "CompletenessReport",
    "RenderingReport",
    "check_completeness",
    "check_epub_rendering",
    "check_rendering",
    "detect_zawgyi",
    "has_myanmar_unicode",
    "normalize_myanmar_unicode_canonical",
]
