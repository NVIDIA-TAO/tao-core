# Prepare the data

The ops read three folders. You write a script that makes them from the user's dataset, in `$WORK`, and run it with
`$PT python3 prepare.py` (the dataset is `/data`, read only).
[scripts/data/middlebury_stereo.py](../scripts/data/middlebury_stereo.py) is a complete example: copy it when the
dataset has the same form.

| Folder | Content | For |
|---|---|---|
| `data/samples/<sample>/<input>.npy` | One file per input of the graph, **preprocessed**, with the batch dimension | `run_engine` |
| `data/eval/rows.jsonl`, `data/eval/images/` | One JSON row per sample with ground truth, and the files it names | `evaluate` |
| `data/calibration/<sample>/<input>.npy` | As `samples`, other images | `quantize` to INT8 or FP8 only |

## Steps

1. **Look at the dataset**: folders, formats, sizes, splits, number of samples. Which part has ground truth?
2. **Split it.** Never calibrate on samples that are scored. Use a split the dataset has; else split by scene or
   recording, not by image. Some tens of scored samples or more; 100 to 500 for calibration. Do not choose samples by
   result.
3. **Preprocess exactly as the model does**: size and interpolation, RGB or BGR, value range, mean and standard
   deviation, layout. `export.json` says it per input (`inputs`: name, type, shape; `preprocess`: size, color,
   `normalize`; `in_graph: false` means that you must do it). The model's `dataloader/` and `scripts/` have the code.
4. **Write the rows.** The task's file, `khai/core/cv/catalog/tasks/<category>/<task>.yaml` in the image, has the
   fields under `annotation.row_schema`. Also give each row a `sample_id` equal to its folder name in `samples`.
   Arrays (`target`, `valid_mask`, …) are given as `{"path": "<file>.npy"}` below `images/`.
5. **Scale the ground truth with the image** when it is in pixels: boxes, disparity, optical flow, key points.
6. **Check it**: `evaluate` on the unchanged checkpoint must give about the accuracy the model is known for; the
   engine's run on `samples` must give nearly the same numbers. The two take different ways through your data, so
   agreement is a good test.

Copy to `$WORK`, never change the user's dataset. Sizes add up: 100 pairs of 480×640 RGB in FP32 are about 0.7 GB.
