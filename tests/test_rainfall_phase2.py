from datetime import datetime, timedelta

from rainfall_phase2 import complete_sums


def test_complete_sums_only_uses_contiguous_preceding_hours():
    hour = timedelta(hours=1)
    start = datetime(2022, 9, 4, 23)
    values = {start: 1, start + hour: 2, start + 2 * hour: 3,
              start + 3 * hour: None, start + 5 * hour: 4}
    assert complete_sums(values, 3) == {start + 2 * hour: 6}
