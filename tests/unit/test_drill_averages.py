"""Averages in the drill engine: which count weights an average. (Mix vs rate itself
lives in graph/tree.py — tests/unit/test_tree.py, test_explain_average.py.)"""
from graph import drill

META = [{"name": "v", "measures": [
    {"name": "v.avg_score", "aggType": "avg", "aliasMember": "reviews.avg_score"},
    {"name": "v.count", "aggType": "count", "aliasMember": "reviews.count"},
    {"name": "v.total", "aggType": "sum", "aliasMember": "reviews.total"}],
    "dimensions": [{"name": f"v.{d}", "type": "string", "aliasMember": f"reviews.{d}"}
                   for d in ("category", "seller", "price_band")]}]


def test_an_average_is_weighted_by_its_cubes_count_and_totals_are_not_averages():
    assert drill.weight_measure("v.avg_score", META) == "v.count"
    assert drill.weight_measure("v.total", META) is None
    assert drill.weight_measure("v.count", META) is None
