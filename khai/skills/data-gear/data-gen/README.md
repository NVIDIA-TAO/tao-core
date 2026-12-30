Status: placeholder (not implemented in KHAI yet).

# data-gen: data generation beyond the round's generate op

Intended scope:

- What is built today is documented in [generate](../generate/README.md): a segment round's `generate` op
  with the `zimage_t2i_v2` method, for the failure groups the gap analysis advises and the generator can
  make (`SDG_GROUPS`).
- Not built yet: the workflow runner's own `generate`, `auto_label` and `verify` steps
  (`khai/harness/cv/runner/gears/data_gear/steps.py`, `not_built`). They are declared in the step catalog
  (`khai/core/cv/workflows/steps/data_gear.yaml`) and used by the `deft` workflow; a plan naming them fails
  to compile.
- Their methods have contracts but no step to run them: `auto_labeling.model_pseudo_label`
  (`min_confidence`, default 0.5), `verify.vlm_verify` (no params yet) and `synthetic.copy_paste`
  (`objects_per_image`, default 3) (`khai/core/cv/schema/methods/`).
- When built, this folder will cover: labelling generated or unlabelled pool rows with the teacher's
  pseudo-labels, VLM verification of labelled samples (rejects go back to routing with coded retry limits),
  and generators for tasks other than PAS person retrieval.
- A mining pool can already carry a `synthetic` source next to `real` (`PoolSource` in
  `khai/core/cv/vocab.py`), for synthetic data the user made before the plan.
