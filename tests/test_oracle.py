"""test_oracle - ORACLE aggregate math (hermetic, no network, no data).

Covers oracle_aggregates in mscpu.run (pure function):
- pinned MRR@All progression (rank 400->0.0025 ... rank 1->1.0)
- MRR@25 sits 0 until rank<=25, then equals the MRR@All contribution
- median over positive ranks (None when nothing ranked)
- pool_hit / recall1500 plain means
"""
import os
import sys

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("PYODIDE") == "1",
    reason="needs local files (runner-only gate)",
)

sys.path.insert(0, "src")

from mscpu.run import oracle_aggregates


def test_single_rank1():
    agg = oracle_aggregates([1], [1.0], [0.0])
    assert agg["n"] == 1
    assert agg["mrr_all"] == 1.0
    assert agg["mrr25"] == 1.0
    assert agg["median_rank"] == 1.0
    assert agg["frac_absent"] == 0.0
    assert agg["pool_hit"] == 1.0
    assert agg["recall1500"] == 0.0


def test_progression_ranks():
    ranks = [400, 90, 31, 14, 1]
    agg = oracle_aggregates(ranks, [1.0] * 5, [0.0] * 5)
    assert agg["mrr_all"] == pytest.approx(sum([1 / 400, 1 / 90, 1 / 31, 1 / 14, 1.0]) / 5)
    assert agg["mrr25"] == pytest.approx((1 / 14 + 1.0) / 5)
    assert agg["median_rank"] == 31.0
    assert agg["pool_hit"] == 1.0


def test_all_absent():
    agg = oracle_aggregates([0, 0], [1.0, 0.0], [0.0, 0.0])
    assert agg["mrr_all"] == 0.0
    assert agg["mrr25"] == 0.0
    assert agg["median_rank"] is None
    assert agg["frac_absent"] == 1.0
    assert agg["pool_hit"] == 0.5


def test_even_median():
    agg = oracle_aggregates([4, 10], [1.0, 1.0], [1.0, 1.0])
    assert agg["median_rank"] == 7.0
    assert agg["recall1500"] == 1.0
