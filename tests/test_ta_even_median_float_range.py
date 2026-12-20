import pytest

from naughty.ta.builders import median
from naughty.ta.streaming import StreamingRollingStats


@pytest.mark.parametrize("window", [2, 2050])
@pytest.mark.parametrize("value", [1e308, -1e308, 5e-324])
def test_even_median_preserves_finite_constant(window: int, value: float) -> None:
    evaluator = StreamingRollingStats.from_expr(median(window))
    for _ in range(window - 1):
        evaluator.update(value)
    assert evaluator.update(value) == value
