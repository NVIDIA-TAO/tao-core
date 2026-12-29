# generate: make synthetic training rows for advised failure groups

## What it does and why

The generate step makes new, labelled synthetic images for failure groups that mining cannot fix, usually
because the pool has too few real samples of that attribute combination. With `zimage_t2i_v2` it makes PAS
pedestrians from a text-to-image endpoint, crops each with a person detector, degrades it toward the camera
domain and keeps it only when the attribute verifier confirms it (the model stack's `pas-sdg` run;
`khai/core/cv/schema/methods/synthetic.py`).

## When it runs

Every round has a generate step (keep it as the template has it). It does work only for the failures the
router sends it: open causes the gap analysis advised `generate`, whose group the generator can make, when
the plan's synthetic method has both a `generator` and a `verifier`. Otherwise it returns `count` 0 without
a Job. Round 1 always mines. Without an SDG profile (the default after onboarding), every round mines
(`docs/apps/gateway-configuration.md`).

The generate step exists only in plans run as segments: in a workflow run as a gear stage, `generate` is
**not built yet** (`khai/harness/cv/runner/gears/data_gear/steps.py`, `not_built`), which is why
`deft_mining.yaml` has no generate step.

## Inputs and outputs

- Input: **`report`** (an analyze step). The Job also gets the routing and the segment's name as its
  `namespace` (`^[a-z][a-z0-9-]{0,31}$`), which keeps each round's row ids apart.
- Output (`GenerateResult`): `count` and `sample_ids` of the synthetic rows, as a training dataset snapshot
  (`dataset`; null when nothing was made), and `provenance`: the ledger `causes` generated for, or the
  `reason` nothing was made (`docs/core/components.md`).
- The train step reads it through `generated`: `["@generated", "@generate"]`, every synthetic set so far
  plus this round's. Synthetic rows are never pool rows and are never mined.

## Procedure

1. Write `{"id": "generate", "op": "generate", "in": {"report": "@gap"}}` after the mine step, in every
   round.
2. Never drop it and never choose for the router: the router decides per round.
3. Read the digest: the router line (`the round mines|generates: <reason>`, with the share of open
   failures) and the generate line (rows made and for which causes).

## Methods and settings

`zimage_t2i_v2` (the `siglip2-pas` catalog method), params with defaults from `defaults.py`:

| Param | Meaning | Default |
| --- | --- | --- |
| `domain_config` | the domain config in the model stack's package | `skills/pas-sdg/configs/domains/nv_pas_cctv.json` |
| `milestone` | accepted images the quota plan aims at | 500 |
| `count` | images asked for each target of the quota plan (at most the milestone) | 100 |
| `candidates` | a pilot run of this many candidates; null runs to the milestone | 500 |
| `seed` | base seed; each round's namespace offsets it | 20261203 |
| `exclude` | targets left out of the quota plan | [] |
| `groups` | the `attribute=value` groups it can make; a round generates only these | `SDG_GROUPS` |
| `vocab_dir` | the dataset's PAS vocabulary folder | filled in by the plan |
| `generator`, `verifier` | text-to-image endpoint and PAS attribute verifier (`base_url`, `model`, `api_key_env`) | null; `/model sdg` sets them |
| `vlm` | the follow-up checks' VLM (dress, cropped jacket) | null; the DEFT profile |
| `detector` | the person detector that crops and checks framing | NVIDIA PeopleNet from NGC |

`SDG_GROUPS` covers top outer types (camisole, cropped jacket, hoodie, knee length coat, robe, shirt,
sweater, t shirt, vest), `bottom type=dress`, `top outer color=beige`, `bottom color=grey|beige`,
`shoe type=sandals`, six shoe colours, one-colour bags and backpacks, `accessory=black glasses` and
`accessory=black hat`.

`copy_paste` (`objects_per_image`, 3) is the shipped default synthetic method, but it has no generator or
verifier endpoint, so a segment round with it never generates.

## What to check

- The router's share: a generate round that covers a small share of the open failures adds little.
- Accepted vs asked: few accepted images per target means the verifier rejects most candidates; look at the
  `reason` and the endpoint logs before asking for more.
- The next round's ledger: a generated cause should fall in error rate. If it does not after one round, the
  synthetic images may not match the camera domain; check a sample by eye.
- Share of synthetic rows in the training set: when synthetic rows outnumber the real mined rows for a
  group, watch the proxy metric for that group and the overall KPI for a drop.
- Generation time: the run record reports how long a round's last generate step took.

## Common failures

| Symptom | Cause | Fix |
| --- | --- | --- |
| every round "every failure goes to mining" | no SDG profile, no ledger, or no advised cause in `groups` | expected; set `/model sdg` before the plan if generation is wanted |
| generate Job fails on the endpoint | endpoint down, wrong key, or listening on 127.0.0.1 only | the Jobs reach a `localhost` service through the machine's interfaces: serve on 0.0.0.0; fix the profile |
| `count` 0 with causes routed | the verifier rejected every candidate | check the domain config and the verifier; raise `candidates` only after a look at rejects |
| synthetic rows lower the KPI | domain gap or wrong labels | exclude the targets (`exclude`) by a plan command; keep mining for those groups |

Background: [synthetic data and when it helps](../references/synthetic-data.md).
