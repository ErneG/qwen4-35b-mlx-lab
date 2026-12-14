# Lane C decode limits

The prior prefill roofline measured 449 GB/s read bandwidth. The ERN-649 decode spike measured 448 GB/s for the gated delta state update. Its expert and dense weight sizes are about 34 GB and 2.5 GB per step at large batch. The expert union includes nearly all experts at these batch sizes.

Each of 30 gated delta layers has 2 MiB of fp32 state per row. One read and one write cost 120 MiB per output token. At 3,750 tokens per second this would need 472 GB/s for the state alone. Half-width state still needs 236 GB/s at the target. At batch 512 the 36.5 GB of model weights add 267 GB/s. Together they need 503 GB/s before attention, compute or other memory traffic. This calculation assumes a full read of both the weights and state on each step.

At 449 GB/s the same accounting gives a short-context upper bound of about 3,350 tokens per second at batch 512 with half-width state. To reach the target, reduce traffic per token or verify more than one output token per state load. Treat this as a bandwidth bound. The measured rates and GPU cache behavior can differ across operations.

## Measured int8 state and compact experts

The int8 cache stores 132 bytes for each row of 128 state values. It includes a four-byte scale. The full model
reads and writes about 32.44 MB per output token. At 3,750 tokens per second it needs 121.7 GB/s for state.
With 36.5 GB of weight reads per step, batch 384 would need about 478 GB/s for weights and state. Batch 512
would need about 389 GB/s. Its bandwidth-only step floor is 118 ms and the target permits 137 ms.

The compact model retains 8.56 GB of routed weights. With about 2.5 GB of dense weights and the int8 state,
its batch-384 bandwidth floor is about 52 ms. The recovered model measured about 228 ms. This difference
includes compute, kernel launch cost, mapped PLE and memory latency. The floor assumes ideal reads and no
overlap losses.

## Review history size

Ten QSA layers store two K heads and two V heads at width 256 and one index head at width 128. BF16 storage
uses 22.5 KiB per cached position per row. The length replay uses the oldest live position for all rows
because the batch cache pads to that width. The estimate excludes allocator reserve, index summaries,
recurrent state and copies in progress. At width 256, the estimated peak is 22.34 GiB for prior-length refill
and 90.19 GiB for fixed groups.
