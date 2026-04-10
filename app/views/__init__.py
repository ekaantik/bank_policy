"""
Views package — entry-point and runner layer.

The views layer:
    1. Handles CLI arguments / script entry-points
    2. Calls the service layer
    3. Has no business logic of its own
"""
from .pipeline_runner import PipelineRunner

__all__ = ["PipelineRunner"]
