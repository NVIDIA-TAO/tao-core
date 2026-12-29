# Gap and failure analysis

Gap analysis turns "the model scores 0.71" into "the model misses people in knee-length coats and confuses
beige with grey bottoms". The rest of a round depends on it: mining searches near the failures it names,
generation makes data for the groups it advises. KHAI's step and methods are in
[analyze](../analyze/README.md); this page is about doing it well.

## Good failure groups

A useful failure group is:

- **Specific**: one attribute value, one confusion or one condition (`top outer type=hoodie`), not "hard
  images".
- **Large enough to matter**: fixing it must be able to move the KPI. Rank groups by impact, which is
  roughly the number of failures the group holds above what the overall error rate predicts, not by error
  rate alone. A group with a 90 % error rate and 8 queries matters less than one with 40 % and 400.
- **Large enough to measure**: below a minimum support (KHAI's `minimum_support`), the group's error rate
  is noise. With 20 queries, one more miss changes the rate by 5 points.
- **Real**: caused by the model, not by wrong labels. A large share of "failures" in metadata-driven groups
  are label errors: the query says "red bag" and the image has none.
- **Actionable**: there is a fix: the pool has samples of that group, or a generator can make them.

## Three ways to find groups

1. **From task metrics and slices** (KHAI `task_metrics`): per-sample measurements grouped by the task
   analyzer's failure kinds (for retrieval, a miss at rank 1 or a low average precision). Cheap and
   deterministic, but only as fine as the slices the data carries.
2. **From attribute metadata plus a VLM check** (KHAI `astra_attribute`): group failures by the attribute a
   query asks for and its top result lacks, then have a vision-language model check a sample of failures per
   group. Groups whose failures the VLM does not confirm are probably label noise and are dropped
   (`min_confirm`). Shrinking each group's confirmation rate toward the global rate (`prior_strength`)
   keeps a group with three of three confirmed from outranking one with 80 of 100.
3. **From ranking evidence** (KHAI `deterministic_v2`): take the lowest-scoring queries and read the
   ranking: an image ranked above the weakest relevant one that has another value of an asked attribute
   shows a confusion (beige ranked as grey). No model or VLM needed; the result pairs naturally with
   contrast mining.

## Using a VLM for failure analysis

A VLM is good at confirming a concrete, visual hypothesis ("does this person wear a backpack?") and poor at
open-ended "why did the model fail?". Work in two steps: generate hypotheses from metadata or rankings, then
verify each one on a sample of images.

- Ask closed questions with a fixed answer set; ask for the visible evidence, not a guess.
- Sample several failures per group (KHAI default 20) and several groups (30); budget the calls
  (`max_calls`) and run them in parallel (`workers`).
- Downscale images to what the question needs (`image_side`, 512 pixels by default); small accessories may
  need more.
- Check the VLM itself: on a handful of correct predictions, it should mostly agree; if it confirms
  "failures" on correct samples, the group is not real.
- Keep the VLM out of the benchmark: it reads proxy failures only.

## Across rounds

Treat each group as a cause with a history (KHAI's root-cause ledger): first round seen, error rate per
round, the fix applied, and whether it is `open`, `fixed` or under `review`. Then:

- a cause whose error rate falls after mining: keep mining for it while it falls;
- a cause flat after two rounds of mining: the pool probably lacks such samples; generate for it, or add
  real data;
- a cause that appears only after training: a regression; look at what the new data taught (for example,
  many synthetic dresses making real skirts look like dresses);
- a cause marked fixed should stay fixed; if it comes back, the fix was noise.

## What to measure

- Share of all proxy failures covered by the reported groups. If the top groups cover 15 % of failures, the
  round's fix can at best address 15 %.
- Per-group error rate before and after the round, next to the overall KPI change.
- For VLM-verified groups: the confirmation rate and the number of VLM calls per round.
