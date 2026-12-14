"""The interactive demo's sessions: chat about pictures with an uncompressed cache and KTV-compressed ones side by
side, on the experiments' runtime and registered policies (``scripts/demo.py`` is the web app; docs/DEMO.md)."""

from .inputs import DemoError, answers_agree, check_cap, fraction_label, synthetic_chart
from .session import SIDES, UNCOMPRESSED, Answer, DemoSession, Memory, release_memory, warm_up

__all__ = ["SIDES", "UNCOMPRESSED", "Answer", "DemoError", "DemoSession", "Memory", "answers_agree", "check_cap",
           "fraction_label", "release_memory", "synthetic_chart", "warm_up"]
