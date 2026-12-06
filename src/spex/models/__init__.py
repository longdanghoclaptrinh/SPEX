"""Forecasting models: the TimeBase backbone (stage 1) and SPEX (stage 2)."""

from .spex import SPEX, DayWeekInteraction
from .timebase import TimeBase

MODELS = {"timebase": TimeBase, "spex": SPEX}


def build_model(name: str = "spex", **kwargs):
    return MODELS[name](**kwargs)


__all__ = ["SPEX", "DayWeekInteraction", "TimeBase", "MODELS", "build_model"]
