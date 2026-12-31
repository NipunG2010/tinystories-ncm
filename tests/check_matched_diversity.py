"""Check the vectorized schedule solver against SciPy's independent LP solver."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"reproduction"))
from diversity import panels, frontier


def check(rows, floor=False):
    values = frontier(rows, floor=floor)
    for row, predicted in zip(rows, values, strict=True):
        time, diversity, *losses = row.T
        for loss, estimate in zip(losses, predicted, strict=True):
            result = linprog(loss, A_ub=[time, -diversity] if floor else [time], b_ub=[0,0] if floor else [0],
                             A_eq=[np.ones(len(row))] if floor else [np.ones(len(row)), diversity],
                             b_eq=[1] if floor else [1, 0],
                             options={"primal_feasibility_tolerance": 1e-10,
                                      "dual_feasibility_tolerance": 1e-10})
            if result.status == 2:
                assert np.isposinf(estimate)
            else:
                assert result.success
                np.testing.assert_allclose(estimate, result.fun, atol=1e-8, rtol=0)
        if np.array_equal(row, rows[0]) and result.success:
            print("First optimum", result.x)


if __name__ == "__main__":
    check(np.array([[[-1., 0., 5.], [1., 0., 1.], [1., 1., 2.]],
                    [[-1., -1., 2.], [-1., 1., 2.], [1., 0., 0.]],
                    [[1., 0., 1.], [1., 2., 3.], [2., 1., 2.]]]))
    _, menus = panels()
    for menu in menus:
        check(menu[::100])
        check(menu[::100], floor=True)
    print("Verified both scorers on the original and 100 paired draws per menu.")
