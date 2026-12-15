# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The knowledge evaluation question set (``schema_version: 1``): questions with the sources that answer them.

``expected_sources`` are knowledge source ids (``khai:gears/data/mining/knn_embedding``); an empty list marks
a question the knowledge base must not answer. The shipped sets are ``eval/khai.yaml`` (KHAI's collections,
which the knowledge pack ships) and ``eval/tao.yaml`` (the TAO collections a site may build from
tao-skill-bank 7.3.1); a site that builds other collections keeps its own file.
"""

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import Field

from khai.core.cv.document import Document, Versioned
from khai.core.cv.schema.common import Text

__all__ = ["Question", "QuestionSet", "SHIPPED_QUESTIONS", "load_questions"]

SHIPPED_QUESTIONS = (
    Path(__file__).parent / "eval" / "khai.yaml",
    Path(__file__).parent / "eval" / "tao.yaml",
)

Kind = Literal[
    "model",
    "format",
    "tradeoff",
    "deploy",
    "alternative",
    "method",
    "astra",
    "workflow",
    "error",
    "finding",
    "licence",
    "unanswerable",
]


class Question(Document):
    """One question, the collections searched and the sources that answer it."""

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]{0,63}$")
    kind: Kind
    question: Text
    collections: list[Text] = Field(min_length=1)
    expected_sources: list[Text]
    model: Optional[Text] = None
    task: Optional[Text] = None


class QuestionSet(Versioned):
    questions: list[Question] = Field(min_length=1)


def load_questions(path: Optional[Path] = None) -> tuple[Question, ...]:
    """The questions of ``path`` (every shipped set when None); ``ValueError`` for an invalid file or a
    repeated id."""
    questions = [question for each in ((path,) if path else SHIPPED_QUESTIONS) for question in _read(each)]
    ids = [question.id for question in questions]
    if len(set(ids)) != len(ids):
        raise ValueError(f"The question set {path.name if path else 'shipped'} repeats a question id")
    return tuple(questions)


def _read(path: Path) -> list[Question]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"Cannot read the question set {path.name}: {type(error).__name__}") from None
    return QuestionSet.parse(data, f"question set {path.name}").questions
