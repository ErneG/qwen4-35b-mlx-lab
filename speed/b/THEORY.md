# ERN-656 decode bandwidth limit

The local Q8_0 file has 2.528 GB of dense weights, with the vocabulary head. It has 34.226 GB of routed weights. A single row routes 8 of 256 experts in each layer. The active expert weights take 1.070 GB per row. The token table and per-layer embedding table use row lookups.

The 30 recurrent layers each read a 32 × 128 × 128 FP32 state. These layers read 62.9 MB per plain step. The 10 attention layers read 10.24 KB of INT8 key and value data per cached token, before scales and index data. A 512-token history adds about 5.2 MB. A plain step reads about 3.67 GB before state writes.

Metal copied 2 GiB in each of nine measured samples. Two copy runs measured 472.7 and 507.8 GB/s of combined reads and writes. MLX read 474.5 GB/s from a 2 GiB random buffer. This gives a plain-step estimate of 129 tok/s before state writes.

At 900 tok/s, 474.5 GB/s gives 0.527 GB per output token. At 6.1 tokens per cycle this permits 3.22 GB per cycle. The dense weights and one set of eight experts already need 3.60 GB per cycle. The 8-row verifier needs more accepted tokens or fewer bytes per cycle to approach the goal.

The BF16 checkpoint has 31 multi-token prediction tensors in one layer. The matching Q8_0 companion has a 540.3 MB vocabulary head, 58.3 MB of other dense weights and 855.6 MB of routed weights. One autoregressive draft row would read about 625 MB with the full head and eight routed experts. The read test puts that draft alone near 759 tok/s before target verification. A smaller draft head or joint proposals would change that limit.

The top-6 run accepted 5.99 tokens per cycle. To reach 900 tok/s at that acceptance, a cycle could take 6.65 ms. The measured median was 17.82 ms. At 474.5 GB/s, the 6.65 ms budget allows 3.16 GB per cycle. Even one set of six experts across the model plus the dense weights takes 3.33 GB. Verification reads the experts in several rows. It also reads the draft weights and cache.

The stock eight-row trace touched 31.04 distinct experts per layer across six prompts. That is about 4.15 GB of routed weights and 6.68 GB with the dense weights. At 474.5 GB/s, a 900 tok/s stream would need 12.7 accepted tokens for that weight pass alone. The stock run accepted 6.10.

The 32-expert forecast for verification found 64.9% of the routes and had 38.1% unused predictions. Those predictions would add about 1.63 GB per cycle if each unused expert comes from memory. Even at full measured bandwidth the resulting weight reads take 17.5 ms. The stock cycle took 20.02 to 20.18 ms. This leaves an ideal gain of about 1.15x before draft traffic, cache traffic or predictor cost.
