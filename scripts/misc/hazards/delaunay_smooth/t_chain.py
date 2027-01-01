import numpy as np
from chain import chain

S0 = np.load("metric.npz")["C"]
rng = np.random.default_rng(3)
K = 8
for t in range(4):
    Q = np.linalg.qr(rng.normal(size=(K, K)))[0]
    sd = 10 ** rng.uniform(-1, 1, K)
    T = S0 @ (Q * sd)
    P = np.linalg.inv(T @ T.T)
    m = rng.normal(size=K) * 0.1
    n = [0]

    def vg(z):
        n[0] += 1
        return float(-0.5 * (z - m) @ P @ (z - m)), -P @ (z - m)

    for c in (0, 1):
        o = chain(vg, m + 0.5 * S0 @ rng.normal(size=K) * c, S0, c)
        d = [r for r in o["runs"] if not r["warm"]]
        w = (np.array([r["z"] for r in d]) - m) @ np.linalg.inv(T).T
        print(
            t,
            c,
            "true widths / start widths %.2f-%.2f" % (sd.min(), sd.max()),
            "step %.2f acceptance %.2f" % (o["step"], np.mean([r["accept"] for r in d])),
            "mean",
            np.round(w.mean(0), 1),
            "sd",
            np.round(w.std(0), 1),
            "metric error",
            np.round(
                np.sqrt(
                    np.linalg.eigvalsh(
                        np.linalg.solve(T, np.array(o["C"]))
                        @ np.linalg.solve(T, np.array(o["C"])).T
                    )
                )[[0, -1]],
                2,
            ),
        )
