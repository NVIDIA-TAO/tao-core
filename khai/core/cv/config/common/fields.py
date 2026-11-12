# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Annotated field types shared by model configuration sections."""

from dataclasses import dataclass
from typing import Annotated, TypeVar

from pydantic import Field, FiniteFloat, GetJsonSchemaHandler
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema

from khai.core.cv.schema.common import Fraction, NonNegativeFloat, Positive, PositiveFloat


@dataclass(frozen=True)
class AutoMLCandidate:
    """Marks a field as a hyperparameter-search candidate; it defines no search range."""

    def __get_pydantic_json_schema__(
        self, schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        json_schema = handler(schema)
        json_schema["automl_enabled"] = True
        return json_schema


_T = TypeVar("_T")
Tunable = Annotated[_T, AutoMLCandidate()]
"""A tuning candidate; the ``automl_enabled`` marker travels with the annotation, not ``Field``."""

AdamBeta = Annotated[float, Field(ge=0, lt=1)]
"""One Adam optimizer beta coefficient."""

ImageSide = Annotated[int, Field(ge=32)]
"""One image dimension in pixels."""

Seed = Annotated[int, Field(description="Random seed for model initialization and training.")]

Epochs = Annotated[Positive, Field(description="Number of training epochs, subject to the job budget.")]

TrainBatchSize = Annotated[Positive, Field(description="Samples per training batch.")]

LearningRate = Annotated[PositiveFloat, Field(description="Optimizer learning rate.")]

WeightDecay = Annotated[NonNegativeFloat, Field(description="Optimizer weight decay.")]

HFlipProbability = Annotated[Fraction, Field(description="Horizontal-flip probability.")]

TrtMaxBatchSize = Annotated[
    Positive, Field(description="Maximum batch size in the TensorRT optimization profile.")
]

RGBMean = Annotated[
    tuple[FiniteFloat, FiniteFloat, FiniteFloat],
    Field(description="RGB channel means used to normalize images."),
]

RGBStd = Annotated[
    tuple[PositiveFloat, PositiveFloat, PositiveFloat],
    Field(description="Positive RGB channel standard deviations."),
]
