"""SPEX: Sparse Pattern EXtraction with cross-variable dependency for long-term load forecasting."""

from .models import SPEX, TimeBase, build_model

__version__ = "1.0.0"
__all__ = ["SPEX", "TimeBase", "build_model", "__version__"]
