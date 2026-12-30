Status: placeholder (not implemented in KHAI yet).

# data-aug: generative augmentation of pool samples

Intended scope:

- An `augment` step that makes new training samples from real pool crops for the weak attribute groups of a
  gap report: edit one attribute of a real person (rule A) or generate a new person (rule B). It is the
  "mining & augmentation" routing path between mining and generation.
- Today the step is declared in the step catalog (`khai/core/cv/workflows/steps/data_gear.yaml`, operation
  `augment`) and used by the `deft` workflow, but its builder is `not_built`
  (`khai/harness/cv/runner/gears/data_gear/steps.py`): building a workflow that uses it fails
  (`not_implemented`), and a segment has no `augment` op.
- Its method `guided_augment` already has a params contract and defaults
  (`khai/core/cv/schema/methods/augment.py`, `methods.augment` in `khai/core/cv/defaults.py`): `policy`,
  `seed`, `workers`, `verify`, `vary_person`, `outfit_from_pool`, `garment_cues`, `min_pool_height`,
  `min_color_share`, `max_targets`, `samples_per_target`, `max_samples_per_target`, `edit_urls`,
  `generate_urls`, `verify_urls`, `allowed_hosts`, the three `*_token_env` names, `allow_image_egress`,
  `generate_steps`, `generate_guidance`, `generate_size`, `timeout_s`, `retries`.
- When built, this folder will hold the step's README in the same sections as the other steps: when the
  router sends a failure here instead of to mining, how labels are kept correct after an edit, and what to
  measure (accepted share, per-group KPI change).
- Plain label-preserving augmentation (crops, flips, erasing) is not this step: it is part of the teacher's
  training configuration (`dataset.augmentation`), see [train](../train/README.md).
