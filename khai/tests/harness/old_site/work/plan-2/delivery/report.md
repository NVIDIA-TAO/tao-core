# KHAI run plan-2: short of the target

_Record final, 1970-01-12T13:46:40Z._

- **Why it stopped:** teachers tried (stop when every allowed teacher was tried without meeting the targets; 1 of 3 teachers tried; 0.83 of 10 GPU-hours used)
- **miou on the tuning set:** 0.850 → 0.850; target ≥ 0.900, short by 0.050
- **Change from the baseline:** +0.000 (+0.0%)
- **Test set:** not scored (this KHAI service has no benchmark scorer configured)
- **Model to use:** no local file (round start, teacher teacher-a)
- **Main caveat:** not scored (this KHAI service has no benchmark scorer configured)
- **Next:** allow another teacher or more rounds (you)
- **Plan supervisor's note:** it is over

## Rounds

| Round | Aimed at | Asked | Added | Tuning miou | Change | GPU-hours | Kept |
|---|---|---|---|---|---|---|---|

## Data

| Dataset | Role | May train | May choose |
|---|---|---|---|
| benchmark | test | no | no |
| mining_pool | pool | yes | no |
| proxy | tuning | no | yes |

Sent off the worker: nothing by the CV methods.

## Cost

0.833 of 10 GPU-hours; 0.000 hours since the plan started; 0 samples (rows) added to training; planning-model tokens: not recorded.

## Next steps

1. allow another teacher or more rounds (you)

## Not checked

- the test set: not scored (this KHAI service has no benchmark scorer configured)
- near copies and the same person or object across the tuning set and the data pool: not measured
- whether the gain holds on live traffic
- what the planning model receives: not audited

## Resume

This plan has ended; start a new plan to continue.
