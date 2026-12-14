# Prefill limits

The ERN-636 model count is 6.03 billion operations per token at 4K. At 19,900 tok/s, the model needs about 120 TOPS before memory traffic or dispatch overhead. At the prior measured dense int8 peak of 105 TOPS, the pure compute limit is 17,413 tok/s. The routed experts use about 34 GB of 8-bit weights. One pass over those weights at the prior measured 449 GB/s read rate takes about 76 ms, before the other model weights and intermediates. Each chunk can require another pass.

The target allows 215.8 ms for 4,295 input tokens. A 100 TOPS device can do about
5.03 GFLOP per token in that time. A 50 TOPS path can do 2.51 GFLOP per token.
If other work takes 60 ms, those amounts fall to 3.63 and 1.81 GFLOP per token.
A lower route count saves projection work only. Every expert can still be active
somewhere in a 4K prompt. An entire skipped layer saves weight reads as well.

For input selection, effective prefill rate is 4,295 divided by wall time. Raw
model row rate uses the retained row count. The compute estimate for a depth cut
uses the affected rows and layers. Its token rate still counts each attention cache
position that exists. See PLAN.md for the estimate for each proposed cut.
