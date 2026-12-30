# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Example of a data preparation: stereo depth, Middlebury 2014 and 2021 scenes. Runs in the PyTorch image.

Makes the three folders that ../../references/data.md describes:

  calibration/<s000…>/{left_image,right_image}.npy   114 pairs of 2014, for `quantize --samples`
  samples/<scene>/{left_image,right_image}.npy        14 scenes of 2021, for `run_engine --samples`
  eval/rows.jsonl, eval/images/                      the same scenes with ground truth, for `evaluate`

The preprocessing is that of Fast-FoundationStereo (../../references/models/fast-foundation-stereo.md).
Another way of resizing moves the numbers.
"""

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HEIGHT, WIDTH, MAX_DISPARITY = 480, 640, 192  # the last is the range of scored ground truth: do not change it
MEAN = np.array([123.675, 116.28, 103.53], np.float32).reshape(3, 1, 1)  # RGB, of 0..255 values
STD = np.array([58.395, 57.12, 57.375], np.float32).reshape(3, 1, 1)


def image(path):
    """RGB uint8 at the network's size."""
    pixels = cv2.imread(str(path))
    assert pixels is not None, f"cannot read {path}"
    return cv2.resize(
        cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB), (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA
    ), pixels.shape[1]


def tensor(pixels):
    """NCHW float32, normalized: the normalization is not in the graph."""
    return ((pixels.transpose(2, 0, 1).astype(np.float32) - MEAN) / STD)[None]


def disparity(path, full_width):
    """Ground truth at the network's size, in pixels of that size."""
    with open(path, "rb") as f:
        assert f.readline().strip() == b"Pf", path
        width, height = map(int, re.findall(rb"\d+", f.readline()))
        scale = float(f.readline())
        values = np.fromfile(f, "<f4" if scale < 0 else ">f4").reshape(height, width)
    values = np.flipud(values).astype(np.float32)
    return cv2.resize(values, (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST) * (WIDTH / full_width)


def save_pair(folder, left, right):
    folder.mkdir(parents=True)
    np.save(folder / "left_image.npy", tensor(left))
    np.save(folder / "right_image.npy", tensor(right))


def main():
    global HEIGHT, WIDTH
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data", type=Path, required=True, help="folder with 2014/<scene>/ and 2021/<scene>/"
    )
    parser.add_argument("--pairs", type=Path, default=Path(__file__).with_name("middlebury_stereo_pairs.txt"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--height", type=int, default=HEIGHT)
    parser.add_argument("--width", type=int, default=WIDTH)
    args = parser.parse_args()
    HEIGHT, WIDTH = args.height, args.width

    pairs = [line.split() for line in args.pairs.read_text().splitlines() if line.strip()]
    for index, (left, right) in enumerate(pairs):
        save_pair(
            args.output / f"calibration/s{index:03d}", image(args.data / left)[0], image(args.data / right)[0]
        )

    images, rows = args.output / "eval/images", []
    images.mkdir(parents=True)
    for scene in sorted(path for path in (args.data / "2021").iterdir() if path.is_dir()):
        name = scene.name
        (left, full_width), (right, _) = image(scene / "im0.png"), image(scene / "im1.png")
        save_pair(args.output / "samples" / name, left, right)
        truth = disparity(scene / "disp0.pfm", full_width)
        valid = np.isfinite(truth) & (truth > 0) & (truth < MAX_DISPARITY)
        Image.fromarray(left).save(images / f"{name}_l.png")
        Image.fromarray(right).save(images / f"{name}_r.png")
        np.save(images / f"{name}_d.npy", np.where(valid, truth, 0))
        np.save(images / f"{name}_m.npy", valid)
        rows.append(
            {
                "sample_id": name,
                "file_name": f"{name}_l.png",
                "right_file_name": f"{name}_r.png",
                "target": {"path": f"{name}_d.npy"},
                "valid_mask": {"path": f"{name}_m.npy"},
                "scene": name,
            }
        )
    (args.output / "eval/rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(f"{len(pairs)} calibration pairs, {len(rows)} evaluation scenes")


if __name__ == "__main__":
    main()
