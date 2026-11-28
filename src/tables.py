"""
Styler for tables.
"""

import pandas as pd
from pandas.io.formats.style import Styler


def report_table(frame: pd.DataFrame, decimals: int) -> Styler:
    """
    Format a report table with Swedish decimals and row labels.
    """

    table = frame.style
    table.format(precision=decimals, decimal=",", escape="html")
    table.format_index(escape="html", axis=0)
    table.format_index(escape="html", axis=1)

    if isinstance(frame.index, pd.RangeIndex):
        table.hide(axis="index")

    return table
