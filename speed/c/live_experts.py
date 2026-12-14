"""Skip routed projections for rows that cannot commit another position."""
from contextlib import contextmanager
from unittest.mock import patch

import expert_pair


def _padding(batch, active, positions):
    # GatherQMM requires at least four routes per expert for its matrix path.
    routes = 8 if positions else 16
    return max(0, 4 * 256 // routes - active) if expert_pair.grouped(batch) else 0


def expected_stats(lengths_by_round, batch, steps, *, positions=False):
    """Reconstruct work from committed lengths for the 40-layer verifier."""
    if not 8 <= batch <= 512 or steps <= 0:
        raise ValueError("Invalid live expert workload")
    remaining = [steps] * batch
    rounds = skipped = padded = 0
    width = batch * (2 if positions else 1)
    for lengths in lengths_by_round:
        active = sum(min(n, 2 if positions else 1) for n in remaining)
        if not active or len(lengths) != batch:
            raise ValueError("Invalid live expert round")
        if active < width:
            rounds += 1
            padding = _padding(batch, active, positions)
            skipped += width - active - padding
            padded += padding
        for i, n in enumerate(lengths):
            if type(n) is not int or not min(1, remaining[i]) <= n <= min(2, remaining[i]):
                raise ValueError("Invalid live expert commit")
            remaining[i] -= n
    if any(remaining):
        raise ValueError("Unfinished live expert workload")
    stats = dict(rounds=rounds, calls=40 * rounds, skipped=40 * skipped, padded=40 * padded)
    if positions:
        stats["unit"] = "positions"
    return stats


@contextmanager
def live_experts(remaining, stats, *, positions=False):
    """Use only inside paired_experts, around one isolated NAX verification."""
    if stats is None:
        yield
        return
    batch = len(remaining)
    if not 8 <= batch <= 512 or any(type(n) is not int or n < 0 for n in remaining):
        raise ValueError("Invalid live expert batch")
    for key in ("rounds", "calls", "skipped", "padded"):
        stats.setdefault(key, 0)
    if positions:
        stats["unit"] = "positions"
    if min(remaining) >= (2 if positions else 1):
        yield
        return
    if positions:
        # Select before seeing the target logits. A possible second commit
        # must retain both projections even if the draft is later rejected.
        active = [2*i+j for i, count in enumerate(remaining) for j in range(min(count, 2))]
        width = batch * 2
    else:
        active = [i for i, count in enumerate(remaining) if count]
        width = batch
    if not active:
        raise ValueError("No row can commit a position")

    import mlx.core as mx

    padding = _padding(batch, len(active), positions)
    select = mx.array(active + [active[0]] * padding, dtype=mx.int32)
    # A causal pass cannot read a later position. Commit discards all the
    # placeholders, including the second position of a one-token row.
    inverse = [0] * width
    for slot, i in enumerate(active):
        inverse[i] = slot
    restore = mx.array(inverse, dtype=mx.int32)
    project = expert_pair.project_pair
    stats["rounds"] += 1

    def compact(switch, x, indices):
        if x.shape[0] != batch or indices.shape[0] != batch:
            raise ValueError("Live expert batch changed")
        if positions:
            if x.shape[1] != 2 or indices.shape[1] != 2:
                raise ValueError("Expected paired expert positions")
            x = x.reshape(width, 1, x.shape[-1])
            indices = indices.reshape(width, 1, indices.shape[-1])
        result = project(switch, x[select], indices[select], original_batch=batch)
        stats["calls"] += 1
        stats["skipped"] += width - len(active) - padding
        stats["padded"] += padding
        restored = result[restore]
        return restored.reshape(batch, 2, *result.shape[2:]) if positions else restored

    with patch.object(expert_pair, "project_pair", compact):
        yield
