from types import SimpleNamespace

import numpy as np


def least_squares(fun, x0, diff_step=None, x_scale=1.0, max_nfev=100, method="trf", loss="soft_l1", f_scale=1.0,
                  ftol=1e-8, xtol=1e-8, gtol=1e-8):
    """The numbers that make fun(x) smallest (Levenberg-Marquardt), with outliers
    counting less, like SciPy's loss="soft_l1"."""
    assert loss == "soft_l1"
    x = np.asarray(x0, np.float64).copy()
    eps = np.finfo(float).eps ** 0.5

    def cost_of(f):
        return f_scale ** 2 * float(np.sum(np.sqrt(1 + (f / f_scale) ** 2) - 1))

    f = np.asarray(fun(x), np.float64)
    cost, calls = cost_of(f), 1
    damp = 1e-3
    while calls < max_nfev:
        h = eps * np.where(x >= 0, 1.0, -1.0) * np.maximum(1.0, np.abs(x))
        if diff_step is not None:
            h = np.where(x == 0, h, diff_step * x)
        J = np.empty((f.size, x.size))
        for i in range(x.size):
            y = x.copy()
            y[i] += h[i]
            J[:, i] = (fun(y) - f) / (y[i] - x[i])
        z = (f / f_scale) ** 2
        # the second-order view of the loss, as SciPy scales it
        r1, r2 = (1 + z) ** -0.5, -0.5 * (1 + z) ** -1.5
        js = np.sqrt(np.maximum(r1 + 2 * r2 * z, np.finfo(float).eps))
        g = J.T @ (r1 * f)
        if np.abs(g).max(initial=0) < gtol:
            break
        Js = J * js[:, None]
        A = Js.T @ Js
        d = np.maximum(np.diag(A), 1e-12)
        done = stepped = False
        while calls < max_nfev:
            try:
                step = -np.linalg.solve(A + damp * np.diag(d), g)
            except np.linalg.LinAlgError:
                damp *= 10
                if damp > 1e16:
                    done = True
                    break
                continue
            fn = np.asarray(fun(x + step), np.float64)
            calls += 1
            new = cost_of(fn) if np.isfinite(fn).all() else np.inf
            small = np.linalg.norm(step) < xtol * (xtol + np.linalg.norm(x))
            if new < cost:
                done = small or cost - new < ftol * cost
                x, f, cost, stepped = x + step, fn, new, True
                damp = max(damp / 9, 1e-12)
                break
            if small or damp > 1e16:
                done = True
                break
            damp *= 5
        if done or not stepped:
            break
    return SimpleNamespace(x=x, fun=f, cost=cost, nfev=calls)
