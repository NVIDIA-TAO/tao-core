---
name: review
description: Look at the classes that the defect classifier missed, and choose the class weights for the next training. In KHAI a small agent does it, in a step that uses `defect-classifier/review`.
---

# defect-classifier/review: which class needs more weight?

## What you decide

The weight of each class for the next training. A class with a higher weight reaches farther: more of its parts are found, and more parts of its neighbours are taken for
it by mistake. Decide nothing else. The data, the target and the end of the loop are not yours.

## How

1. Look at `metrics.classes`. For each class it says how many `parts` were tested and how many were `missed`. `metrics.weights` has the weights of this round.
2. Look at `history.rounds` for the weights and the accuracy of all rounds before, and at `notes` for what you thought then. It is empty in the first round.
3. Choose:

   | You see | Do |
   |---|---|
   | One class has a much larger share of missed parts than the others | Raise its weight by 0.5 to 1 |
   | The last change made the accuracy lower | Go back to the weights of the best round, and try half the change |
   | All classes are missed about equally | Change only the largest one, by 0.25 |

   No weight is above 4 or below 0.5. Do not try weights a second time that are in `history` already. The table is a guide, not a law.

## What to answer

- `weights`: every class with its weight, also those that stay the same: `{"dent": 1.0, "scratch": 2.0}`. Use only names from `metrics.classes`.
- `notes`: copy the old notes, and add one line for this round: what you changed, why, and what you expect. At most 20 lines.
- `note`: one or two sentences for the user, with the numbers that mattered.
