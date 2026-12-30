---
name: pack
description: Make the package for the production line from a defect classifier. Load it when a workflow file has a step that uses `defect-classifier/pack`.
---

# defect-classifier/pack

Gives `package`, a tar file with `model.json` and `labels.txt`. The line needs them as a folder: `tar -xf package.tar`.
