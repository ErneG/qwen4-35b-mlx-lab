# Ceilings (Qwen4-35B-A3B Q8_0 on M5 Max)

Prefill: from ERN-636 (results/prefill-roofline.md): 6.0 GFLOP/token; practical limit ~4,450 tok/s with MLX bf16
kernels; Splash measured 3,974 tok/s cold at 4,295 tokens.

Decode (bandwidth bound): bytes per emitted token = active weights (attention/GDN + shared expert + 8/256 of routed
experts + LM head) at ~1.06 bytes/param for Q8_0 + KV/state reads, divided by the DFlash2 accepted length.
TODO in the first slot: measure real bandwidth (device copy) and fill in with scripts/ceiling.py.

## Sizes (stock Q8_0 GGUF, measured from the tensor table, 9 Dec 2026)
- routed experts 34.23 GB (256, top-8); dense (attention, GDN, shared expert, norms, router) 1.97 GB;
  LM head 0.54 GB; token embedding 0.54 GB (lookup only); PLE table 21.76 GB (one row per layer per token: tiny reads).
- DFlash2 drafter: 0.75 GB BF16, 5 layers, block_size 8, own vocab head (248,320).

## Decode, derived (bandwidth B not measured yet; M5 Max spec value unverified)
Per verify cycle, a block of r rows touches the union of experts: u(r) = 1 - (1 - 8/256)^r.
- `--verify-rows all` (r = 8): u = 0.224 -> experts 7.7 GB; cycle = 1.97 + 0.54 + 7.7 + 0.75 = ~10.9 GB.
  At 3.1 accepted tokens per cycle (log value): ~3.5 GB per token -> B / 3.5 tok/s.
- `--verify-rows auto` with r = 4: u = 0.119 -> 4.1 GB; cycle ~7.4 GB. Even at 2.6 tok/cycle: ~2.8 GB per token,
  about 1.25x the `all` ceiling. So lever 1 (verify-rows auto) is the first experiment.
- No speculation: 1.97 + 0.54 + 34.23 x 8/256 = 3.58 GB per token -> B / 3.6.
Fill B from a device-copy measurement in the first slot, then run scripts/ceiling.py with these numbers.

## 14 Dec 2026 · Limits for one interactive user

Use the [measured traffic](../speed/b/THEORY.md) for the eight-row verifier.
The verification pass touched 6.68 GB of distinct target weights.
At a measured 474.5 GB/s, this takes about 14.1 ms if each weight comes from memory once.
At 3.7 tokens per cycle the upper estimate is 263 tokens/s before draft and cache reads.
At 6.1 tokens per cycle it is 433 tokens/s. The observed 192 tokens/s on 26 updated-model
requests is about 73% of the first estimate. The two measurements use different prompt sets.
Reaching 500 tokens/s would need over seven tokens per cycle at that traffic even before overhead.
Reaching 700 would need nearly ten. The current eight-row verifier cannot emit ten in one cycle.

The [prefill study](../results/prefill-roofline.md) estimated 6.03 billion operations per input token.
At 50 to 60 trillion operations per second and 50% utilization the estimate is 4,146 to 4,975 tokens/s.
A cold target of 10,000 needs faster math or fewer operations. Keep cache hits separate.
Use [time to a correct result](../results/t3-performance.md) as the primary goal.
