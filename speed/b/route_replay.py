#!/usr/bin/env python3
"""Replay expert prefetch choices on held-out Splash routes."""

import argparse
from collections import Counter, defaultdict
import json
import math
import statistics

import numpy as np

from bench_splash import append_measurement
from native import RUNS

EXPERTS = 256
LAYERS = 40


def load_rows(path):
    rows = defaultdict(dict)
    for line in path.read_text().splitlines():
        prompt, cycle, layer, row, *ids = [int(x) for x in line.split()]
        if layer >= LAYERS or len(ids) != 8 or len(set(ids)) != 8 or max(ids) >= EXPERTS:
            raise ValueError(f"Unexpected expert row for prompt {prompt}, cycle {cycle}, layer {layer}")
        rows[prompt, cycle, layer][row] = set(ids)
    if not rows:
        raise ValueError(f"No routes in {path}")
    return rows


def predict(train, layer, current, width):
    frequency = Counter()
    conditional = defaultdict(Counter)
    for previous, actual in train[layer]:
        frequency.update(actual)
        for expert in previous:
            conditional[expert].update(actual)
    prior = {expert: (frequency[expert] + 1) / (len(train[layer]) + 2)
             for expert in range(EXPERTS)}
    scores = dict.fromkeys(prior, 0.0)
    for prev in current:
        counts = conditional[prev]
        observations = sum(counts.values()) / 8
        if observations == 0:
            continue
        for expert in scores:
            scores[expert] += math.log((counts[expert] + 4 * prior[expert]) /
                                       ((observations + 4) * prior[expert]))
    return set(sorted(scores, key=lambda e: (math.log(prior[e]) + scores[e], -e), reverse=True)[:width])


def replay(rows):
    if any(len(by_row) != 1 for by_row in rows.values()):
        raise ValueError("This replay needs consecutive single-row decode cycles")
    prompts = sorted({prompt for prompt, _, _ in rows})
    if len(prompts) < 6:
        raise ValueError("Need at least six prompts for held-out replay")
    samples = {}
    for held in prompts:
        train = defaultdict(list)
        for (prompt, cycle, layer), by_row in rows.items():
            if prompt != held and layer > 0:
                train[layer].append((rows[prompt, cycle, layer - 1][0], by_row[0]))
        metrics = defaultdict(list)
        for (prompt, cycle, layer), by_row in rows.items():
            if prompt != held:
                continue
            actual = by_row[0]
            if cycle:
                prediction = rows[prompt, cycle - 1, layer][0]
                metrics["previous token"].append(len(actual & prediction) / 8)
            if layer:
                previous = rows[prompt, cycle, layer - 1][0]
                for width in (8, 16, 32):
                    forecast = predict(train, layer, previous, width)
                    hits = len(actual & forecast)
                    metrics[f"lookahead {width} recall"].append(hits / 8)
                    metrics[f"lookahead {width} unused"].append((width - hits) / width)
        samples[held] = {key: statistics.mean(values) for key, values in metrics.items()}
    return samples


def verify_union(rows):
    samples = defaultdict(list)
    unions = {}
    for key, routed in rows.items():
        union = set.union(*routed.values())
        anchor = routed[0]
        samples[key[0]].append((len(routed), len(union), len(anchor) / len(union)))
        unions[key] = sorted(union)
    result = {p: {key: statistics.mean(row[i] for row in values)
                  for i, key in enumerate(("verify rows", "distinct experts", "anchor share"))}
              for p, values in samples.items()}
    for held in result:
        counts = defaultdict(list)
        tests = []
        for (prompt, cycle, layer), target in unions.items():
            if layer == 0:
                continue
            previous = unions[prompt, cycle, layer - 1]
            if prompt != held:
                counts[layer].append((previous, target))
            else:
                tests.append((layer, previous, target))
        fitted = {}
        for layer, examples in counts.items():
            known = np.zeros(EXPERTS, np.float64)
            visits = np.zeros(EXPERTS, np.float64)
            joint = np.zeros((EXPERTS, EXPERTS), np.float64)
            for previous, target in examples:
                known[target] += 1
                visits[previous] += 1
                joint[np.ix_(previous, target)] += 1
            prior = (known + 1) / (len(examples) + 2)
            conditional = (joint + 4 * prior[None, :]) / (visits[:, None] + 4)
            fitted[layer] = np.log(prior), np.log(conditional / prior)
        metrics = defaultdict(list)
        for layer, previous, target in tests:
            prior, weights = fitted[layer]
            ranks = np.argsort(-(prior + weights[previous].sum(axis=0)))
            for width in (8, 16, 32):
                matches = len(set(ranks[:width]).intersection(target))
                metrics[f"verify lookahead {width} recall"].append(matches / len(target))
                metrics[f"verify lookahead {width} unused"].append(1 - matches / width)
        result[held].update({name: statistics.mean(values) for name, values in metrics.items()})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    out = RUNS / args.run
    traces = load_rows(out / "routes.txt")
    data = verify_union(traces) if args.verify else replay(traces)
    for metric in next(iter(data.values())):
        values = [row[metric] for row in data.values()]
        unit = "count" if metric in {"distinct experts", "verify rows"} else "fraction"
        append_measurement(args.run, metric, values, unit, "stock Splash route trace", None, out.name)
        print(metric, f"{statistics.median(values):.4f}", f"[{min(values):.4f}, {max(values):.4f}]")
    (out / "replay.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
