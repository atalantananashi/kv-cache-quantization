"""Single-head associative recall benchmark with packed KV caches."""
import csv
from itertools import product
from pathlib import Path

import numpy as np


SEEDS = range(16)
LENGTHS = (128, 512, 2048)
AMPLITUDES = (1, 4, 12)
DIM = 64
QUERIES = 96
MODES = ("FP32", "INT8 token", "INT8 mixed", "INT4 token", "INT4 mixed")


def quantize(matrix, bits, axis):
    """Return decoded tensor and actual bytes of codes and FP32 scales."""
    limit = (1 << (bits - 1)) - 1
    scale = np.max(np.abs(matrix), axis=axis, keepdims=True) / limit
    scale = np.where(scale == 0, np.float32(1), scale)
    signed = np.clip(np.rint(matrix / scale), -limit, limit).astype(np.int8)
    if bits == 8:
        return signed.astype(np.float32) * scale, signed.nbytes + scale.nbytes
    codes = signed.ravel().astype(np.uint8) & 15
    packed = codes[::2] | (codes[1::2] << 4)
    restored = np.empty_like(codes)
    restored[::2], restored[1::2] = packed & 15, packed >> 4
    signed = ((restored.astype(np.int8) ^ 8) - 8).reshape(matrix.shape)
    return signed.astype(np.float32) * scale, packed.nbytes + scale.nbytes


def trial(seed, length, amplitude):
    rng = np.random.default_rng(seed + length * 100)
    keys = rng.standard_normal((length, DIM), dtype=np.float32)
    values = np.eye(32, dtype=np.float32)[rng.integers(32, size=length)]
    targets = rng.choice(length, size=QUERIES, replace=False)
    queries = keys[targets] + 1.65 * rng.standard_normal((QUERIES, DIM), dtype=np.float32)
    keys[:, :4] *= amplitude
    queries[:, :4] /= amplitude
    expected = values[targets].argmax(axis=1)

    for mode in MODES:
        if mode == "FP32":
            decoded_k, decoded_v = keys, values
            size = keys.nbytes + values.nbytes
        else:
            bits = 8 if mode.startswith("INT8") else 4
            key_axis = 0 if mode.endswith("mixed") else 1
            decoded_k, key_bytes = quantize(keys, bits, key_axis)
            decoded_v, value_bytes = quantize(values, bits, 1)
            size = key_bytes + value_bytes
        logits = queries @ decoded_k.T / np.sqrt(DIM)
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        predicted = (weights @ decoded_v).argmax(axis=1)
        yield {
            "seed": seed, "length": length, "amplitude": amplitude, "mode": mode,
            "key_hits": int(np.count_nonzero(logits.argmax(axis=1) == targets)),
            "value_hits": int(np.count_nonzero(predicted == expected)),
            "queries": QUERIES, "cache_bytes": size,
        }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    directory = Path(__file__).resolve().parents[1] / "reports"
    directory.mkdir(exist_ok=True)
    rows = [r for seed, n, a in product(SEEDS, LENGTHS, AMPLITUDES)
            for r in trial(seed, n, a)]
    summary = []
    rng = np.random.default_rng(2026)
    indices = rng.integers(len(SEEDS), size=(5000, len(SEEDS)))
    for length, amplitude in product(LENGTHS, AMPLITUDES):
        block = [r for r in rows if (r["length"], r["amplitude"]) == (length, amplitude)]
        baseline = np.array([r["value_hits"] for r in block if r["mode"] == "FP32"])
        for mode in MODES:
            group = [r for r in block if r["mode"] == mode]
            scores = np.array([r["value_hits"] for r in group])
            delta = (scores - baseline) * 100 / QUERIES
            low, high = np.percentile(delta[indices].mean(axis=1), [2.5, 97.5])
            summary.append({
                "length": length, "amplitude": amplitude, "mode": mode,
                "key_accuracy_pct": round(100 * sum(r["key_hits"] for r in group) / (len(group) * QUERIES), 3),
                "value_accuracy_pct": round(float(100 * scores.mean() / QUERIES), 3),
                "delta_vs_fp32_pp": round(float(delta.mean()), 3),
                "delta_ci_low_pp": round(float(low), 3), "delta_ci_high_pp": round(float(high), 3),
                "cache_bytes": group[0]["cache_bytes"],
            })
    write_csv(directory / "trials.csv", rows)
    write_csv(directory / "summary.csv", summary)


if __name__ == "__main__":
    main()
