# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where the data of a plan is."""

from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any

from khai.core.cv.vocab import PoolSource, Role

VOCABULARY = "vocab"  # the folder with a data set's PAS vocabulary, beside the folders of its roles


def location(dataset: Any) -> str:
    """A request dataset's location: a bare URI, ``{uri}``, or a mining pool's real source."""
    if isinstance(dataset, str):
        return dataset
    if "uri" in dataset:
        return dataset["uri"]
    return location(dataset.get(PoolSource.REAL.value) or next(iter(dataset.values())))


def vocab_dir(datasets: Mapping[str, Any]) -> str:
    """The PAS vocabulary a dataset carries: ``vocab/`` beside its proxy role's folder."""
    proxy = PurePosixPath(location(datasets[Role.PROXY.value]).removeprefix("file://"))
    return str(proxy.parent / VOCABULARY)


__all__ = ["location", "vocab_dir"]
