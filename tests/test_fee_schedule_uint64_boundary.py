import numpy as np
import pytest

from naughty.runner.venues import InvalidExprError, TieredFeeModel


def test_future_fee_timestamp_cannot_wrap_into_the_past() -> None:
    with pytest.raises(InvalidExprError, match="int64"):
        TieredFeeModel(
            schedule_by_sym={"SOL": (np.array([2**63], dtype=np.uint64), np.array([True]))}
        )


def test_last_representable_fee_timestamp_is_inclusive() -> None:
    last = 2**63 - 1
    model = TieredFeeModel.tiered(
        majors=frozenset({"BTC"}),
        major_rate=0.0004,
        top_n_rate=0.0007,
        other_rate=0.0012,
        schedule_by_sym={"SOL": (np.array([last], dtype=np.uint64), np.array([True]))},
    )
    assert model.rate_for("SOL", last - 1) == 0.0012
    assert model.rate_for("SOL", last) == 0.0007
