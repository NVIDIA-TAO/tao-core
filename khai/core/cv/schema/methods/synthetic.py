# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``synthetic`` method params: how new samples are generated (shapes only; values:
defaults.py
``methods.synthetic``).
"""

from typing import Optional, Union

from khai.core.cv.schema.common import Document, Positive, Text
from khai.core.cv.schema.packs import CheckpointSource
from khai.core.cv.vocab import Method


class CopyPaste(Document):
    """Paste object instances onto new backgrounds."""

    objects_per_image: Positive  # instances pasted per generated image


class Endpoint(Document):
    """A service the method calls: its URL, the model it asks for (when it serves several) and the name of
    the gateway credential sent to it (None: called without a key). The host fills them in from the
    gateway's profiles; the Job reads the key from its environment, never from the params."""

    base_url: Text
    model: Optional[Text] = None
    api_key_env: Optional[Text] = None


class ZImageT2IV2(Document):
    """Quota-targeted PAS pedestrians from a text-to-image endpoint, cropped, degraded and kept when the
    verifier confirms them (the model stack's ``pas-sdg`` run), for the causes a round routes to generation.
    """

    domain_config: Text  # the domain config: a path in the model stack's package
    milestone: Positive  # accepted images the quota plan aims at; its quotas are scaled to each batch
    count: Positive  # images asked for each target of the quota plan (at most the milestone)
    candidates: Optional[Positive] = None  # a pilot run of this many candidates; None runs to the milestone
    seed: int  # the run's base seed; each round's namespace offsets it, so rounds make different people
    exclude: list[Text]  # targets left out of the quota plan
    groups: list[Text]  # the failure groups (``attribute=value``) it can make: a round generates only these
    vocab_dir: Optional[Text] = None  # the dataset's PAS vocabulary folder; the plan fills it in
    generator: Optional[Endpoint] = None  # the text-to-image endpoint (OpenAI images API); /model sdg
    verifier: Optional[Endpoint] = None  # the PAS attribute verifier; /model sdg sets it
    vlm: Optional[Endpoint] = None  # the follow-up checks' VLM (dress, cropped jacket): the DEFT profile's
    # the person detector that crops each image and checks its framing: its catalog source and file (NVIDIA
    # PeopleNet on NGC), which the host puts in the site's models store and replaces with the file's path
    detector: Optional[Union[CheckpointSource, Text]] = None


PARAMS = {Method.COPY_PASTE: CopyPaste, Method.ZIMAGE_T2I_V2: ZImageT2IV2}
