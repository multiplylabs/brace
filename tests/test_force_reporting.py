import pytest

torch=pytest.importorskip('torch')
from benchmarks.eval.force_metrics import ForceExertionMetrics


def test_within_tolerance_percent_is_converted_exactly_once():
    metrics=ForceExertionMetrics.__new__(ForceExertionMetrics)
    names=('force_within_20pct','settled_force_within_20pct','force_dial_within_20pct','torque_within_20pct')
    metrics._sums={k:torch.tensor([5.0]) for k in names}
    metrics._counts={k:torch.tensor([20.0]) for k in names}
    actual=metrics.results()
    assert all(actual[k]==25.0 for k in names)
