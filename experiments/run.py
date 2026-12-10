"""Run the original comparison and two new block quantization experiments."""
import csv
from itertools import product
from pathlib import Path
import runpy

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
core = runpy.run_path(str(ROOT / "src" / "core.py"))
REPORTS = ROOT / "reports"


def block_quantize(keys, size, recent=0):
    """INT4 by channel in each completed block, with a FP32 tail."""
    end = len(keys) - recent
    blocks = [core["quantize"](keys[start:min(start + size, end)], 4, 0)
              for start in range(0, end, size)]
    return np.concatenate([decoded for decoded, _ in blocks] + [keys[end:]]), (
        sum(cost for _, cost in blocks) + keys[end:].nbytes
    )


def evaluate(seed, block, recent, scenario):
    """Use a shared trace and compare clean and sparse-spike conditions."""
    rng = np.random.default_rng(4130 + seed)
    n, d = 2048, 64
    keys = rng.standard_normal((n, d), dtype=np.float32)
    values = np.eye(32, dtype=np.float32)[rng.integers(32, size=n)]
    targets = np.concatenate((rng.choice(n - 128, 64, replace=False),
                              rng.choice(np.arange(n - 128, n), 64, replace=False)))
    queries = keys[targets] + 1.65 * rng.standard_normal((len(targets), d), dtype=np.float32)
    keys[:, :4] *= 12
    queries[:, :4] /= 12
    queries[:, 4:8] *= 0.18
    if scenario == "sparse_spikes":
        keys[rng.choice(n, 32, replace=False), 4:8] *= 20
    decoded, size = block_quantize(keys, block, recent)
    value_cache, value_size = core["quantize"](values, 4, 1)
    expected = values[targets].argmax(axis=1)

    def hits(cache, vals):
        scores = queries @ cache.T / np.sqrt(d)
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        return (weights @ vals).argmax(axis=1) == expected

    reference = hits(keys, values)
    observed = hits(decoded, value_cache)
    return {
        "seed": seed, "scenario": scenario, "block": block, "recent": recent,
        "accuracy_pct": 100 * observed.mean(),
        "delta_pp": 100 * (observed.mean() - reference.mean()),
        "old_pct": 100 * observed[:64].mean(),
        "recent_pct": 100 * observed[64:].mean(),
        "cache_bytes": size + value_size,
    }


def main():
    core["main"]()
    rows = [evaluate(seed, block, tail, scenario)
            for seed, block, tail, scenario in product(
                range(16), (32, 128, 512, 2048), (0, 32, 128),
                ("systematic", "sparse_spikes"))]
    core["write_csv"](REPORTS / "block_trials.csv", rows)
    stats = []
    draws = np.random.default_rng(714).integers(16, size=(5000, 16))
    for block, recent, scenario in product(
            (32, 128, 512, 2048), (0, 32, 128), ("systematic", "sparse_spikes")):
        group = [r for r in rows if (r["block"], r["recent"], r["scenario"]) == (block, recent, scenario)]
        delta = np.array([r["delta_pp"] for r in group])
        ci = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
        stats.append({
            "scenario": scenario, "block": block, "recent": recent,
            **{name: round(float(np.mean([r[name] for r in group])), 3)
               for name in ("accuracy_pct", "delta_pp", "old_pct", "recent_pct")},
            "ci_low_pp": round(float(ci[0]), 3), "ci_high_pp": round(float(ci[1]), 3),
            "cache_bytes": group[0]["cache_bytes"],
        })
    core["write_csv"](REPORTS / "block_summary.csv", stats)


if __name__ == "__main__":
    main()
