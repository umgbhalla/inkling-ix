"""Compare route predictions on captured FL-gen texts. No Metal calls."""
from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "ref"))
from ixref.formats import Weights, bf, widen_bf16

layout = np.dtype([("ids", "<u4", (8,)), ("residual", "<u2", (2304,)), ("moe_x", "<u2", (2304,))])
layers = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))
phases = ["prelude"]*6 + ["pass1"]*12 + ["pass2"]*12 + ["pass3"]*12 + ["coda"]*6


def masks(ids):
    assert ids.shape[-1] == 8 and ids.max() < 128
    selected = np.zeros((*ids.shape[:-1], 128), dtype=bool)
    np.put_along_axis(selected, ids, True, axis=-1)
    assert selected.sum() == ids.size, "repeated expert ID"
    return selected


def counts(truth, guess):
    assert truth.shape == guess.shape
    hits = np.count_nonzero(truth & guess)
    return np.array([truth.size // 128, np.count_nonzero(truth), np.count_nonzero(guess), hits], dtype=np.int64)


def route(x, weight, bias):
    logits = x @ weight.T
    score = np.float32(1) / (np.float32(1) + np.exp(-logits)) + bias
    assert np.isfinite(score).all()
    return masks(np.argsort(-score, axis=-1, kind="stable")[..., :8])


def metrics(values):
    n, used, predicted, hits = map(int, values)
    unused = predicted - hits
    return (n, used, predicted, hits, unused, f"{100*hits/used:.4f}", f"{100*unused/predicted:.4f}",
            f"{predicted/n:.4f}", f"{unused/n:.4f}")


def main(root, model):
    files = sorted(root.glob("*.bin"))
    assert len(files) == 24
    assert all(p.stat().st_size == 48 * 128 * layout.itemsize for p in files)
    traces = [np.memmap(p, dtype=layout, mode="r", shape=(48,128)) for p in files]
    weights = Weights(model)
    # [text, position, visit, expert]. Never mix two text boundaries.
    truth = masks(np.stack([t["ids"] for t in traces]).transpose(0,2,1,3))
    stats = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    detail = []

    def record(name, target, guess):
        num = counts(target, guess)
        stats[name, phases[v]] += num
        stats[name, "all"] += num
        detail.append((name, v, layer, phases[v], *metrics(num)))

    def inputs(visit, key):
        return widen_bf16(np.stack([t[key][visit] for t in traces]))

    for v, layer in enumerate(layers):
        actual = truth[:,:,v]
        prev = actual[:,:-1]
        record("A_previous_token", actual[:,1:], prev)
        if 18 <= v < 42:
            prior = truth[:,:,v-12]
            record("B_previous_pass", actual, prior)
            record("C_union", actual[:,1:], prev | prior[:,1:])
            if v >= 30:
                record("B_first_to_third", actual, truth[:,:,v-24])
                record("C_first_to_third", actual[:,1:], prev | truth[:,1:,v-24])

        path = f"model.llm.layers.{layer}."
        gate = weights(path+"mlp.gate.weight")
        bias = weights(path+"mlp.gate.bias")
        norm = weights(path+"mlp_norm.weight")
        # Only the control uses current moe_x. The predictor sees no current-visit outputs.
        record("replay_control", actual, route(inputs(v,"moe_x"), gate, bias))
        if v:
            def predict(source):
                x = inputs(source, "residual")
                inv = np.float32(1) / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + np.float32(1e-6))
                return route(bf(x * inv * norm), gate, bias)
            previous = predict(v-1)
            record("D_previous_residual", actual, previous)
            # Each new core pass restarts from the last prelude slot.
            record("D_entering_partial", actual, predict(5) if v in (18,30) else previous)

    fields = ["visits","used","predicted","hits","unused","hit_pct","waste_pct","guessed_per_visit","unused_per_visit"]
    with (root/"visits.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["predictor","visit","layer","phase"] + fields)
        w.writerows(detail)
    with (root/"summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["predictor","phase"] + fields)
        for (name,phase), num in sorted(stats.items()):
            w.writerow([name,phase,*metrics(num)])
            print("[M]", name, phase, *metrics(num))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
