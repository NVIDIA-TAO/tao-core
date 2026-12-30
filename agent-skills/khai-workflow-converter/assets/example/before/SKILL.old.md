---
name: defect-classifier
description: Train our defect classifier on the lab machine until it is good enough, and pack it for the line.
---

# Train the defect classifier

The data is in `/data/defects`: `train.csv` and `test.csv`, one part per line. `test.csv` has other parts. Never train on it.

1. Delete the old `~/runs`.
2. Train: `docker run --rm -v /data/defects:/data -v ~/runs:/runs defects:dev python /app/train.py`
3. Score: `docker run --rm -v /data/defects:/data -v ~/runs:/runs defects:dev python /app/score.py`. It prints the accuracy, and how
   often each class was missed.
4. When the accuracy is at least 0.9, go to step 6.
5. Look at the missed classes. Give a class that is missed often a higher weight, and write all weights into `~/runs/weights.json`,
   such as `{"scratch": 2.0}`. Go up in small steps, and never above 4: then the other classes get worse. Look at `~/runs/notes.md` for
   what you have tried already, and add what you did. Then go back to step 2. Stop after 4 trainings, and take the best one.
6. Pack it: `docker run --rm -v ~/runs:/runs defects:dev python /app/pack.py`. The line reads the folder `~/runs/package`.
