import pandas as pd

from dfp.report import md_table, sparkline


def test_sparkline_spans_low_to_high():
    line = sparkline([1, 2, 3, 4, 5])
    assert len(line) == 5 and line[0] == "▁" and line[-1] == "█"
    assert sparkline([3, 3, 3]) == "▄▄▄"


def test_md_table_formats_floats():
    out = md_table(pd.DataFrame({"model": ["a"], "wape": [0.12345]}))
    assert out.splitlines()[2] == "| a | 0.123 |"
