# Choose and test precision

Check the target hardware, runtime, model operations, allowed numerical error and quality
threshold. Use the baseline precision and measurements for comparison.

1. Pick a supported precision or mixed-precision policy. Record tensor types, exclusions,
   fallback behavior and the backend's actual reported precision.
2. Where calibration is required, use representative examples disjoint from evaluation
   and held-out acceptance data. Match preprocessing, input ranges and shape profiles.
   Preserve the recipe, seed and input IDs. Invalidate cached scales after graph,
   calibration or runtime changes.
3. Publish the candidate and any required scales or cache with version and artifact IDs.
   Use `build-candidate/SKILL.md` if the backend builds precision choices into an engine.
4. Check finite outputs and quality using `verify/SKILL.md`. Reject an unsupported
   precision, missing calibration or excess error. Document silent fallback and never
   attribute a result to a precision the backend did not execute.
