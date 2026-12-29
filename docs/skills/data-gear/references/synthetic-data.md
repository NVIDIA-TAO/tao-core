# Synthetic data and when it helps

Synthetic images can supply what the real data lacks: attribute combinations that are rare in the pool,
controlled variations of one factor, and labels that are correct by construction. They also bring a domain
gap and label errors of their own. In KHAI a round generates only for advised failure groups the generator
can make ([generate](../generate/README.md)); this page is about when that pays off and how to tell.

## When it helps

| Situation | Synthetic data | Why |
| --- | --- | --- |
| the pool lacks the failing group (few "knee length coat" people) | likely helps | mining cannot find what is not there |
| the group is rare and mining's neighbours are off-target | likely helps | targeted examples beat distant neighbours |
| a confusion between two values (beige vs grey) | helps if the generator controls that one value | paired, otherwise identical examples isolate the difference |
| the pool has plenty of the group and mining already works | little gain | real data is closer to deployment data |
| the failure is camera-specific (blur, low light, odd angles) | helps only if degradation matches the cameras | a clean studio image teaches the wrong conditions |
| the failure is label noise | does not help | no data fixes wrong evaluation labels |

## Risks and how to control them

- **Domain gap.** Generated people look cleaner and more centered than surveillance crops. Crop with the
  same person detector as real data, apply the camera's degradations (resolution, compression, blur,
  lighting), and check by eye that a mixed batch is hard to sort into real and synthetic.
- **Label errors.** A prompt for "beige trousers" can produce grey ones. Verify each image with a model that
  checks the asked attributes, and keep only confirmed images. KHAI's `zimage_t2i_v2` keeps an image only
  when the verifier confirms it; dress and cropped-jacket checks use a VLM.
- **Narrow variety.** One prompt template produces one kind of person. Vary everything not under test:
  age, build, pose, background, other clothing. Vary seeds per round (KHAI offsets the seed by the round's
  namespace) so rounds do not repeat people.
- **Over-weighting.** When synthetic rows outnumber real rows for a group, the model learns the synthetic
  look of that group. Keep real data in the majority for each group, or at least keep each training batch
  mixed. Watch the KPI on real proxy data, never a synthetic proxy.
- **Collateral damage.** Many synthetic dresses can make real long coats look like dresses. Check the
  neighbouring groups' error rates, not only the target's.
- **Leakage.** Generate from attribute groups, not from specific proxy or benchmark images.

## How much to generate

Start small and measure. A pilot of a few hundred candidates (KHAI `candidates`, 500 by default) shows the
verifier's acceptance rate and the cost per accepted image before a full run to the `milestone`. Increase
only while each round's gain on the target groups holds. Gains from synthetic data usually flatten well
before real data's would, so a doubling that adds less than the proxy noise is the point to stop.

## What to measure

- Acceptance rate per target: accepted images over candidates. Low rates mean the generator cannot make the
  group reliably; the accepted few are also the least varied.
- Per-group error rate on the real proxy set, before and after the round, for the generated groups and their
  neighbours.
- The overall KPI with and without the synthetic sets, when the budget allows one comparison round.
- Share of synthetic rows in the round's training set.
- Generation time per round against the GPU and endpoint budget.

## Other ways to get rare data

Generation is not the only answer to a missing group. Collecting and labelling a few hundred real examples
of the group, or editing real pool crops to change one attribute (generative augmentation, which KHAI has
specified but not built yet, see [data-aug](../data-aug/README.md)), keep more of the real domain. Prefer
them when they are available.

Label-preserving augmentation at training time (random crops, horizontal flips, random erasing of patches)
is a different tool: it makes the model robust to small changes of the same images. For attribute and
re-identification models, avoid strong colour jitter, because colour is often the attribute being learned,
and check that a flip does not swap a left/right attribute.
