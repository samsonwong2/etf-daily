"""Offline checks for the HRP heatmap=False distance axis."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from etf_daily.hrp.dendrogram import style_hrp_no_heatmap


def test_style_hrp_no_heatmap_marks_center_pair():
    fig = go.Figure()
    fig.update_layout(
        xaxis=dict(
            tickmode="array",
            tickvals=[5, 15, 25, 35],
            ticktext=["甲", "乙", "丙", "丁"],
        ),
        yaxis_title="Distance",
    )
    corr = np.array(
        [
            [1.0, 0.2, 0.1, 0.0],
            [0.2, 1.0, 0.8, 0.3],
            [0.1, 0.8, 1.0, 0.4],
            [0.0, 0.3, 0.4, 1.0],
        ]
    )
    style_hrp_no_heatmap(fig, codependence=corr, names=["甲", "乙", "丙", "丁"])

    assert fig.layout.yaxis.dtick == 0.1
    assert fig.layout.yaxis.tick0 == 0
    assert fig.layout.yaxis.minor.dtick == 0.05
    assert fig.layout.yaxis.title.text == "Distance"

    assert len(fig.layout.shapes) == 4
    heights = []
    for line in fig.layout.shapes:
        assert line.type == "line"
        assert line.line.dash == "dash"
        assert line.y0 == line.y1
        assert float(line.x0) == 5
        assert float(line.x1) == 35
        heights.append(float(line.y0))
    for guide_y in (0.2, 0.6, 0.8):
        assert any(abs(y - guide_y) < 1e-12 for y in heights)
    assert any(abs(y - np.sqrt(0.1)) < 1e-12 for y in heights)

    assert len(fig.layout.annotations) == 0
