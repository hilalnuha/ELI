import numpy as np

LN2 = np.log(2)


def reference_sample(f, lb, ub, dim, M=10**6, seed=0):
    rng = np.random.default_rng(seed)
    return np.sort(f(rng.uniform(lb, ub, (M, dim))))


def eli(best, t, ref):
    k = np.searchsorted(ref, best)
    return np.log10(ref.size * LN2 / ((k + 1) * t)), k


def eli_pvalue(e):
    return 1 - 2.0 ** (-10.0 ** (-e))


def sphere(x):
    return np.sum(x**2, axis=1)


def rastrigin(x):
    return 10 * x.shape[1] + np.sum(x**2 - 10 * np.cos(2 * np.pi * x), axis=1)


def random_search(f, lb, ub, dim, T, rng):
    return f(rng.uniform(lb, ub, (T, dim))).min()


def pso(f, lb, ub, dim, T, rng, n=40, w=0.7298, c=1.49618):
    x = rng.uniform(lb, ub, (n, dim))
    v = np.zeros((n, dim))
    fx = f(x)
    p, fp = x.copy(), fx.copy()
    g = p[fp.argmin()]
    for _ in range(T // n - 1):
        r1, r2 = rng.random((2, n, dim))
        v = w * v + c * r1 * (p - x) + c * r2 * (g - x)
        x = np.clip(x + v, lb, ub)
        fx = f(x)
        better = fx < fp
        p[better], fp[better] = x[better], fx[better]
        g = p[fp.argmin()]
    return fp.min()


if __name__ == "__main__":
    f, lb, ub, dim, t = rastrigin, -5.12, 5.12, 10, 500
    ref = reference_sample(f, lb, ub, dim)
    rng = np.random.default_rng(1)
    for name, alg in [("RS", random_search), ("PSO", pso)]:
        best = alg(f, lb, ub, dim, t, rng)
        e, k = eli(best, t, ref)
        print(f"{name}: best={best:.2f}  k={k}  ELI={e:.2f}  p={eli_pvalue(e):.3f}")
