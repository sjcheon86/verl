# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def _load_extract_prompt_logprobs():
    source = Path("verl/workers/rollout/vllm_rollout/utils.py").read_text()
    module = ast.parse(source)
    fn_node = next(
        node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "extract_prompt_logprobs"
    )
    isolated_module = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(isolated_module)
    namespace = {"Optional": Optional, "RequestOutput": object}
    exec(compile(isolated_module, filename="extract_prompt_logprobs", mode="exec"), namespace)
    return namespace["extract_prompt_logprobs"]


extract_prompt_logprobs = _load_extract_prompt_logprobs()


@dataclass
class _FakeTokenLogProb:
    logprob: float
    rank: int


@dataclass
class _FakeRequestOutput:
    prompt_token_ids: list[int]
    prompt_logprobs: list[dict | None]


def test_extract_prompt_logprobs_keeps_sampled_token_when_outside_topk():
    output = _FakeRequestOutput(
        prompt_token_ids=[101, 202, 303],
        prompt_logprobs=[
            None,
            {
                "11": _FakeTokenLogProb(logprob=-0.1, rank=1),
                "12": _FakeTokenLogProb(logprob=-0.2, rank=2),
                "202": _FakeTokenLogProb(logprob=-2.5, rank=5),
            },
            {
                "303": _FakeTokenLogProb(logprob=-0.3, rank=1),
                "14": _FakeTokenLogProb(logprob=-1.4, rank=2),
            },
        ],
    )

    result = {}
    extract_prompt_logprobs(output=output, num_prompt_logprobs=2, result_dict=result)

    assert result["prompt_ids"] == [[11, 12], [303, 14], [0, 0]]
    assert result["prompt_logprobs"] == [[-0.1, -0.2], [-0.3, -1.4], [0.0, 0.0]]
    assert result["prompt_sampled_logprobs"] == [[-2.5], [-0.3], [0.0]]


def test_extract_prompt_logprobs_zero_mode_tracks_actual_token():
    output = _FakeRequestOutput(
        prompt_token_ids=[101, 202],
        prompt_logprobs=[None, {"202": _FakeTokenLogProb(logprob=-1.7, rank=1)}],
    )

    result = {}
    extract_prompt_logprobs(output=output, num_prompt_logprobs=0, result_dict=result)

    assert result["prompt_ids"] == [[202], [0]]
    assert result["prompt_logprobs"] == [[-1.7], [0.0]]
    assert result["prompt_sampled_logprobs"] == [[-1.7], [0.0]]
