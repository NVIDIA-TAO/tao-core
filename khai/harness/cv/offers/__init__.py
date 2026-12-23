# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The operation images' ``khai-op describe`` documents: the store they are kept in, the offers they
answer (``Offers.image_for``, ``Offers.missing``) and the fetch of the missing ones (``fill``)."""

from khai.harness.cv.offers.fetch import fill
from khai.harness.cv.offers.offers import ImageRouting, Offers
from khai.harness.cv.offers.store import DescribeStore, digest_of

__all__ = ["DescribeStore", "ImageRouting", "Offers", "digest_of", "fill"]
