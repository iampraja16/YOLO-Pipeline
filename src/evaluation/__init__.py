"""src/evaluation — metrics, severity computation, stratified eval."""
from .metrics import compute_detection_metrics
from .severity import SeverityEvaluator
from .stratified import StratifiedEvaluator

__all__ = ["compute_detection_metrics", "SeverityEvaluator", "StratifiedEvaluator"]
