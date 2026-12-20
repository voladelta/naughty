import numpy as np
import pytest

from naughty.compiler.precompute import sorted_ts_union


@pytest.mark.parametrize("copies", [1, 2])
@pytest.mark.parametrize("timestamps", [[30, 10, 20], [10, 20, 20, 30]])
def test_flush_grid_is_chronological_and_unique_for_matching_feeds(copies, timestamps):
    feeds = [np.array(timestamps, dtype=np.int64) for _ in range(copies)]
    np.testing.assert_array_equal(sorted_ts_union(feeds), [10, 20, 30])
