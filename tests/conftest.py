import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
from _gurobi import GUROBI  # noqa: E402

SOLVERS = [pytest.param("gurobi", marks=pytest.mark.skipif(not GUROBI, reason="gurobipy or licence missing")),
           "highs"]


@pytest.fixture(params=SOLVERS)
def solver(request):
    return request.param
