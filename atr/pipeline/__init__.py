"""Pipeline flow. Knows only the ports from `atr.ports`, never a concrete tool."""

from atr.pipeline.pipeline import Pipeline, PipelineError

__all__ = ["Pipeline", "PipelineError"]
