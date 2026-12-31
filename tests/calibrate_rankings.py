"""Select 12/16 ranking controls on archived calibration batches only. No timing."""
import numpy as np

from check_budgets import b, read, ts, losses
import gain


def candidates(x, target, features):
    yield "raw entropy", features[:, 0]
    keep = np.isfinite(target)
    for n in (8, 32):
        edges = np.quantile(x[keep, 0], np.arange(1, n)/n)
        groups = np.searchsorted(edges, x[keep, 0])
        counts = np.bincount(groups, minlength=n)
        if not counts.all():
            raise ValueError("Empty training bin")
        values = np.bincount(groups, weights=target[keep])/counts
        yield f"entropy bins={n}", values[np.searchsorted(edges, features[:, 0])]
    for latent in (.25, 1., 4.):
        # Every column in this restricted fit gets the latent penalty.
        mean, scale, beta = gain.fit_targets(x[:, 1:], target, latent_penalty=latent,
                                              entropy_penalty=latent)
        yield f"latent={latent}", (features[:, 1:]-mean)/scale @ beta
        for entropy in (.001, .1, 1.):
            params = gain.fit_targets(x, target, latent_penalty=latent, entropy_penalty=entropy)
            mean, scale, beta = params
            yield f"latent={latent} entropy={entropy}", (features-mean)/scale @ beta


def calibrate(root, worker):
    fit = root/"gain-repeat-v1"/f"worker{worker}"
    panel = root/"budgets-v1"/f"worker{worker}"
    train = read(fit/"training.json")
    x = np.load(fit/"training.npy", allow_pickle=False)
    target = losses(dict(rows=train["direct"])) - losses(dict(rows=train["refined"]))
    seeds = b.PLAN.seeds(worker)[:b.PLAN.calibration]
    n = len(seeds)*16
    features = np.load(panel/"features.npy", mmap_mode="r", allow_pickle=False)[:n]
    if (x.shape != (4096, 1153) or features.shape != (1280, 1153)
            or not np.isfinite(features).all() or train["seeds"] != gain.training_seeds(worker, True)):
        raise ValueError("Unexpected fitting or calibration split")
    np.testing.assert_allclose(gain.fit_targets(x, target), b.params(worker), atol=1e-6, rtol=1e-5)
    branches = []
    for policy in ("direct", "mean12"):
        data = read(panel/f"{policy}.json")
        rows = data["rows"][:n]
        hashes = [r["draft_sha256"] for r in data["timings"][:len(seeds)]]
        if ([(r["seed"], r["index"]) for r in rows] != [(s, i) for s in seeds for i in range(16)]
                or not set(hashes).isdisjoint(train["hashes"]) or len(set(hashes)) != len(seeds)
                or (branches and hashes != original)):
            raise ValueError("Unpaired or overlapping calibration batches")
        original = hashes
        branches.append(losses(dict(rows=rows)).reshape(-1, 16))
    direct, refined = branches
    if not np.isfinite(branches).all():
        raise ValueError("Missing calibration loss")
    estimates = {}
    for name, prediction in candidates(x, target, features):
        positions = np.argsort(-prediction.reshape(-1, 16), kind="stable")[:, :12]
        delta = np.take_along_axis(direct-refined, positions, axis=1).sum()/n
        estimates[name] = float(direct.mean()-delta)
        print(worker, name, f"{estimates[name]:.7f}")
    for label, subset in (("restricted", [k for k in estimates if " entropy=" not in k]),
                          ("full", [k for k in estimates if " entropy=" in k])):
        print(worker, label, min(subset, key=estimates.get))


if __name__ == "__main__":
    for w in (0, 1):
        calibrate(ts.ROOT/"results/tinystories", w)
