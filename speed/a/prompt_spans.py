"""Select contiguous prompt spans within a row budget."""

import numpy as np


def select_spans(tokens, budget, signals=None):
    head, tail, width = 48, 48, 24
    middle = len(tokens) - head - tail
    spans = (budget - head - tail) // width
    _, inverse, counts = np.unique(tokens, return_inverse=True, return_counts=True)
    weights = 1.0 / np.sqrt(counts[inverse])
    query = np.unique(np.concatenate((tokens[:head], tokens[-tail:])))
    query_weights = np.isin(tokens, query) * weights
    score = weights + 2.0 * query_weights
    if signals is not None:
        score = score + signals
    prefix = np.concatenate(([0.0], np.cumsum(score)))
    regions = head + np.arange(spans + 1) * middle // spans
    chosen = [np.arange(head)]
    for left, right in zip(regions[:-1], regions[1:]):
        first = np.arange(left, right - width + 1)
        start = first[np.argmax(prefix[first + width] - prefix[first])]
        chosen.append(np.arange(start, start + width))
    chosen.append(np.arange(len(tokens) - tail, len(tokens)))
    return np.concatenate(chosen)
