"""Token selectors. Importing the package registers every built-in selector."""

from . import coverfold, flashvid, holitom, semvid_v1, streaming  # noqa: F401
from .base import REGISTRY, Selection, SelectionContext, Selector, budget_tokens, build_selector  # noqa: F401
