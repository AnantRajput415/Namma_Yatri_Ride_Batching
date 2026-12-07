"""Whether Gurobi can run here (gurobipy installed and a licence: the pip wheel's own covers these small tests)."""


def gurobi_works():
    try:
        import gurobipy as gp
        gp.Env(params={"OutputFlag": 0}).dispose()
        return True
    except Exception:
        return False


GUROBI = gurobi_works()
