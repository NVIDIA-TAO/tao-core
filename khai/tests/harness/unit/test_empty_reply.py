# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An agent reply with no text says why, and is logged: a model that used its whole output budget (a
thinking model reasoning until ``max_output_tokens``) is told apart from any other empty reply."""

import logging

from khai.core.contracts.llm import FinishReason, LLMTurn, TokenUsage
from khai.harness.agents.task_agent import empty_reply


def test_an_empty_reply_at_the_output_limit_says_to_raise_it(caplog):
    turn = LLMTurn(
        text="",
        finish_reason=FinishReason.MAX_TOKENS,
        provider_finish_reason="length",
        usage=TokenUsage(output_tokens=4096),
    )
    with caplog.at_level(logging.WARNING, "khai.harness.agents.task_agent"):
        error = empty_reply("cv_agent", turn, 4096, "report")

    assert error.code == "empty_model_reply"
    assert error.info.message.startswith(
        "The cv_agent returned no report: the model used its whole output budget (4096 tokens,"
        " KHAI_LLM_MAX_OUTPUT_TOKENS) before writing a reply"
    )
    assert error.info.to_dict()["details"] == {
        "agent": "cv_agent",
        "finish_reason": "max_tokens",
        "output_tokens": 4096,
        "max_output_tokens": 4096,
    }
    (record,) = [record for record in caplog.records if record.getMessage() == "agent.empty_reply"]
    assert record.levelno == logging.WARNING


def test_another_empty_reply_names_its_finish_reason():
    turn = LLMTurn(text=" ", finish_reason=FinishReason.END_TURN, provider_finish_reason="stop")
    message = empty_reply("intake", turn, 16384).info.message

    assert message == "The intake returned no text (finish reason end_turn, provider stop)"
