# Official terminal benchmark plan

The official scores are pending. Use an isolated runner.

1. Use an approved isolated runner with container support. Keep the model service private.
   Give the runner access to a dedicated test instance only. Keep the T3 services separate.
2. Pin the Terminal-Bench release, task revisions, client version and model digests.
   Confirm that the runner can reach the private test endpoint before starting a task.
3. Run a small setup check. Then run the same authorized tasks with stock Q8, the current
   custom Q8 configuration and the candidate. Keep the tool definitions, output limits,
   step bounds and timeouts fixed. Record any tasks outside the permitted scope.
4. Save task-level outcomes, timeouts, run failures, token counts, elapsed times and tool
   actions. Keep task setup errors separate from model errors. Check for individual losses.
5. Reject a change that loses an existing pass. Repeat paired timing checks before reporting
   a gain. Publish the exact task count and any exclusions. Keep local fixture scores separate.
