# Dataset splits and leakage

A DEFT loop makes many decisions on one proxy set: which failures to fix, which pool samples to mine, which
checkpoint to keep. Each decision is only as honest as the split behind it. This page says how to split
data for the loop and how to detect leakage. KHAI's own rules are in [split](../split/README.md) and
[data](../data/README.md).

## What each role must be

- **Proxy**: a stand-in for deployment data, used every round. It must be large enough that the KPI is
  stable and must contain the failure groups you want to improve.
- **Mining pool**: a source of training data. It can be larger and messier than the proxy set, but must not
  contain the proxy's people, scenes or frames.
- **Benchmark**: untouched until the end. It answers one question: did the loop improve the model on data it
  never saw, directly or indirectly?

## Leakage: what it is and why the loop amplifies it

Leakage is any path by which information about the evaluation data reaches training. In an ordinary
train/test split it inflates one number. In a DEFT loop it compounds: mining searches the pool for samples
that look like proxy failures, so if the pool holds near copies of proxy samples, mining finds exactly
those copies and trains on them. The proxy KPI rises round after round while the model learns nothing that
transfers.

Common leakage paths in person re-identification and attribute data:

| Path | Example | Prevent it by |
| --- | --- | --- |
| same person in two roles | a person's morning images in the proxy, afternoon images in the pool | split by identity, never by image |
| near-duplicate frames | frames 100 and 101 of one track in different roles | split by video, track or capture session |
| identity labels local to a video | "person 3" in two videos is two people, and one person has two labels | map identities across sessions before splitting, or split by session |
| same scene and camera | the background identifies the location; the model learns it | where you care about new sites, hold out whole cameras or sites |
| re-encoded files | the same image saved at another quality | compare perceptual hashes or embeddings, not only bytes |
| synthetic data from proxy prompts | generated people described from proxy images | generate only from attribute groups, never from specific proxy samples |
| human inspection | tuning a threshold after looking at benchmark failures | look only at proxy failures; open the benchmark once |

KHAI checks two of these: no shared sample id and no identical image (by content digest) across roles
(`check_disjoint`). The rest are the data preparer's job.

## How to split

1. Choose the unit that must not cross roles: for person data, the physical person; for video, the
   track or the session; for multi-site data, possibly the site.
2. Assign whole units to roles with a fixed seed, and stratify by what matters for the KPI: the attribute
   values the loop will target, the source dataset, the camera type. A proxy set without enough "sandals"
   queries cannot show whether mining for sandals worked.
3. Decide sizes from the noise you can accept. For a recall-style metric over N queries, one query is 1/N of
   the score, and the standard error of a proportion p is about sqrt(p(1-p)/N). With N = 2,000 and
   p = 0.7, that is about 0.01: a gain below about 0.02 between two checkpoints is within noise.
4. Check per role: row and identity counts, rows per identity, attribute value shares, and overlap (the
   [checker script](../scripts/README.md) covers ids and identical images).

## Detect leakage after the fact

- Compare proxy and benchmark gains. A proxy gain of 0.08 with a benchmark gain near 0 points to leakage or
  to over-tuning on the proxy set.
- Inspect mined samples' nearest proxy neighbours. Cosine similarity close to 1 (for example above 0.98 in
  the model's space) between a mined sample and a proxy query usually means a near duplicate.
- Check identity overlap with a pretrained re-identification embedding: pairs across roles that are very
  close and share attributes deserve a look.

## Reusing the proxy set

Every keep-best decision selects the highest of several noisy scores on the same set. Over many rounds and
teachers, the kept proxy score becomes optimistic, even with no leakage. Keep the number of decisions
bounded (the round limit), require gains above the noise level before calling a round useful, and trust
only the benchmark, scored once, for the final claim. If a project runs many plans on the same proxy set,
refresh it from new data from time to time.
