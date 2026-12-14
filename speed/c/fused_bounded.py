"""Fold the last accepted prefix into verification, two recurrent layers at a time."""
from contextlib import contextmanager
import hashlib

from batch_verify import Delayed, require


def expected_fused_stats(rounds, midstream_abort_after, *, queued=False, live_lengths=None, steps=None,
                         timed=False):
    """The warmup includes two complete aborts and one interruption after a pair."""
    require((midstream_abort_after == 0 if timed else 0 < midstream_abort_after < rounds),
            "Missing midstream abort")
    # A probe retires one pair. Its recovery flushes the other 14.
    # During timing, only the first round has no prior prefix.
    probe = int(not timed)
    full = rounds - 1 - probe
    stats = dict(group_size=2, flushes=1+probe, groups=15+14*probe, output_calls=30+90*probe,
                 midstream_abort_after=midstream_abort_after,
                 fused_calls=30*full+2*probe, fused_groups=15*full+probe)
    if queued:
        # Two submissions, then a wait for all three pairs. The partial
        # interruption forces one extra wait on the first submitted pair.
        stats.update(queued_pairs=10*full+probe, waits=5*full+probe)
    if live_lengths is not None:
        require(len(live_lengths) == rounds and steps is not None, "Missing verification schedule")
        remaining = [steps]*len(live_lengths[0])
        stats.update(live_calls=0, skipped_positions=0)
        for i, lengths in enumerate(live_lengths):
            # The first block and the first after the abort use output-only.
            if i not in (0, midstream_abort_after) and min(remaining) < 2:
                stats["live_calls"] += 30
                stats["skipped_positions"] += 30*sum(2-min(n,2) for n in remaining)
            remaining = [n-k for n,k in zip(remaining,lengths,strict=True)]
        require(not any(remaining), "Incomplete verification schedule")
    return stats


def pending_hashes(lm, cache, delayed):
    """Compute each expected state separately. Leave the pending prefix intact."""
    import numpy as np
    hashes = []
    require(len(delayed.pending) == 30, "Need a complete pending prefix")
    for layer, entry in zip(lm.model.layers, cache, strict=True):
        if layer.is_linear:
            owner, block = delayed.pending[id(entry)]
            require(owner is entry and entry[1] is not None, "Missing accepted state")
            _, state = delayed.kernel((block[0], *block), block, entry[1], delayed.keep, flush=True)
            hashes.append(hashlib.sha256(np.asarray(state)).hexdigest())
            del state
    require(len(hashes) == 30, "Missing pending hashes")
    return hashes


class FusedBounded(Delayed):
    """Keep accepted state outside the transaction that can reject the next block."""

    def __init__(self, mx, batch, *, queued=False, live=False):
        super().__init__(mx, batch, nax=True, bounded_state=True)
        self.stats.update(fused_calls=0, fused_groups=0)
        self.queued = queued
        if queued:
            self.stats.update(queued_pairs=0, waits=0)
        self.live_kernel = None
        self.widths = None
        if live:
            from nax_decode import make_delayed
            self.live_kernel = make_delayed(mx,live=True)
            self.stats.update(live_calls=0, skipped_positions=0)
        self._states = {}
        self._group = {}

    @contextmanager
    def detached(self, remaining=None):
        """Wrap verify(), including transaction startup, rollback and publication."""
        require(not self._states and not self._group, "Overlapping fused rounds")
        if not self.pending:
            yield
            return
        # ArraysCache snapshots both slots. Keep its convolution window and
        # metadata transactional. The previous prefix is already irrevocable.
        caches = {key: cache for key, (cache, _) in self.pending.items()}
        require(len(caches) == 30 and all(c[0] is not None and c[1] is not None
                                          and not c.history_capacity for c in caches.values()),
                "Incomplete or active recurrent cache")
        if remaining is not None:
            require(self.live_kernel is not None and len(remaining) == self.keep.size and
                    all(type(n) is int and n >= 0 for n in remaining) and any(remaining),
                    "Invalid remaining positions")
            if min(remaining) < 2:
                widths = [min(n,2) for n in remaining]
                self.widths = self.mx.array(widths, dtype=self.mx.int32)
                self.skipped = 2*len(widths)-sum(widths)
        self._states = {key: cache[1] for key, cache in caches.items()}
        try:
            for cache in caches.values():
                cache[1] = None
            yield
        except BaseException:
            # The transaction has restored convolution windows and attention.
            # Finish only the previous layers that did not retire successfully.
            self.staged.clear()
            self._restore(caches)
            self.flush()
            raise
        else:
            self._restore(caches)

    def _restore(self, caches):
        self.widths = None
        self._group.clear()
        for key, cache in caches.items():
            cache[1] = self._states[key]
        self._states.clear()

    def begin(self):
        require(bool(self._states) == bool(self.pending), "Missing detached scope")
        self.staged = {}

    def retire(self):
        """Release the previous states only after the submitted work succeeds."""
        size = self.stats["group_size"]
        require(self._group and len(self._group)%size == 0, "Incomplete fused pair")
        self.mx.eval(list(self._group.values()))
        if self.queued:
            self.stats["waits"] += 1
        for layer, state in self._group.items():
            self._states[layer] = state
            del self.pending[layer]
        self.stats["fused_groups"] += len(self._group)//size
        self._group.clear()

    def update(self, q, k, v, a, b, A_log, dt_bias, *, mask, use_kernel, cache):
        if not self._states:
            return super().update(q, k, v, a, b, A_log, dt_bias, mask=mask,
                                  use_kernel=use_kernel, cache=cache)
        from mlx_vlm.models.qwen3_5.gated_delta import _compute_g_beta
        key = id(cache)
        require(mask is None and use_kernel and cache.history_capacity == q.shape[1] == 2
                and cache[1] is None and key in self.pending and key not in self.staged,
                "Invalid fused recurrent update")
        block = (k, v, *_compute_g_beta(A_log, a, b, dt_bias))
        args = ((q, *block), self.pending[key][1], self._states[key], self.keep)
        if self.widths is None:
            out, advanced = self.kernel(*args)
        else:
            out, advanced = self.live_kernel(*args, widths=self.widths)
            self.stats["live_calls"] += 1
            self.stats["skipped_positions"] += self.skipped
        self._group[key] = advanced
        self.staged[key] = (cache, block, None)
        self.stats["fused_calls"] += 1
        size = self.stats["group_size"]
        if len(self._group)%size == 0:
            if self.queued and len(self._group) < 3*size:
                self.mx.async_eval(list(self._group.values())[-size:])
                self.stats["queued_pairs"] += 1
            else:
                self.retire()
        return out, advanced

    def prepare(self, lengths):
        require(not self.pending and not self._group, "Incomplete fused verification")
        super().prepare(lengths)
