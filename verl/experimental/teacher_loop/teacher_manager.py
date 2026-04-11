# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
import asyncio
from typing import Any, Optional
from uuid import uuid4

import ray
import torch
from omegaconf import DictConfig
from tensordict import TensorDict
from torch.nn import functional as F

from verl.experimental.agent_loop import AsyncLLMServerManager
from verl.protocol import DataProto
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.tokenizer import normalize_token_ids
from verl.workers.config import DistillationConfig, DistillationLossConfig


def _get_teacher_sampling_params(
    distillation_config: DistillationConfig,
    distillation_loss_config: DistillationLossConfig,
) -> dict[str, Any]:
    """Get sampling parameters for teacher model when computing log probabilities for distillation."""
    if distillation_config.teacher_model.inference.temperature != 1.0:
        raise NotImplementedError("vLLM does not support temperature for prompt_logprobs.")

    num_logprobs = distillation_loss_config.topk if distillation_loss_config.loss_settings.use_topk else 0
    return {
        "max_tokens": 1,
        "temperature": distillation_config.teacher_model.inference.temperature,
        "prompt_logprobs": num_logprobs,
    }


def _compute_teacher_entropy(teacher_logprobs: torch.Tensor) -> torch.Tensor:
    """Compute per-token entropy from teacher top-k log probabilities."""
    if teacher_logprobs.dim() == 1 or teacher_logprobs.shape[-1] == 1:
        return torch.zeros(teacher_logprobs.shape[0], dtype=teacher_logprobs.dtype, device=teacher_logprobs.device)

    probs = teacher_logprobs.float().exp()
    entropy = -(probs * teacher_logprobs.float()).sum(dim=-1)
    return entropy.clamp_min(0.0)


def _pad_teacher_outputs(
    teacher_ids: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    prompt_width: int,
    response_width: int,
    prompt_length: int,
    response_length: int,
    pad_token_id: int,
    teacher_sampled_logprobs: torch.Tensor | None = None,
    teacher_entropy: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    # TODO(wuxibin): remove padding and use tensordict.
    left_pad_size = prompt_width - prompt_length
    right_pad_size = response_width - response_length
    padding = (0, 0, left_pad_size, right_pad_size)
    padded_ids = F.pad(teacher_ids, padding, value=pad_token_id).unsqueeze(0)
    padded_logprobs = F.pad(teacher_logprobs, padding, value=0.0).unsqueeze(0)

    padded_sampled_logprobs = None
    if teacher_sampled_logprobs is not None:
        sampled_padding = (left_pad_size, right_pad_size)
        padded_sampled_logprobs = F.pad(teacher_sampled_logprobs, sampled_padding, value=0.0).unsqueeze(0)

    padded_entropy = None
    if teacher_entropy is not None:
        entropy_padding = (left_pad_size, right_pad_size)
        padded_entropy = F.pad(teacher_entropy, entropy_padding, value=0.0).unsqueeze(0)

    return padded_ids, padded_logprobs, padded_sampled_logprobs, padded_entropy


def _unpad_teacher_inputs(data: DataProto) -> tuple[list[int], int, int]:
    """Unpad valid sequence ids and prompt/response lengths from a single sample.
    The sample is a left-padded prompt concatenated with a right-padded response.
    TODO(wuxibin): remove padding and use tensordict.
    """
    assert len(data) == 1, "Teacher logprob computation expects a single sample"

    input_ids = data.batch["input_ids"][0]
    attention_mask = data.batch["attention_mask"][0]
    prompt_width = data.batch["prompts"][0].shape[0]
    response_width = data.batch["responses"][0].shape[0]
    assert attention_mask.shape[0] == prompt_width + response_width, (
        "attention_mask sequence length must match prompt and response widths"
    )
    valid_prompt_length = int(attention_mask[:prompt_width].sum().item())
    valid_response_length = int(attention_mask[-response_width:].sum().item())
    prompt_num_padding = prompt_width - valid_prompt_length
    sequence_ids = input_ids[prompt_num_padding : prompt_width + valid_response_length]
    sequence_ids = normalize_token_ids(sequence_ids)
    return sequence_ids, valid_prompt_length, valid_response_length


class AsyncTeacherLLMServerManager(AsyncLLMServerManager):
    """Teacher-specific async client used for distillation logprob computation."""

    def __init__(
        self,
        config: DictConfig,
        servers: list[tuple[str, ray.actor.ActorHandle]],
        load_balancer_handle: ray.actor.ActorHandle,
        distillation_config: DictConfig | DistillationConfig,
        pad_token_id: int,
    ):
        super().__init__(config=config, servers=servers, load_balancer_handle=load_balancer_handle)
        if isinstance(distillation_config, DistillationConfig):
            self.distillation_config = distillation_config
        else:
            self.distillation_config: DistillationConfig = omega_conf_to_dataclass(distillation_config)
        self.distillation_loss_config: DistillationLossConfig = self.distillation_config.distillation_loss
        self.pad_token_id = pad_token_id

    async def compute_teacher_logprobs_single(
        self,
        sequence_ids: list[int],
        multi_modal_data: Optional[dict[str, Any]] = None,
        compute_entropy: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Compute teacher log probabilities for a single unpadded sequence."""
        multi_modal_data = multi_modal_data or {}
        teacher_output = await self.generate(
            request_id=uuid4().hex,
            prompt_ids=sequence_ids,
            sampling_params=_get_teacher_sampling_params(self.distillation_config, self.distillation_loss_config),
            image_data=multi_modal_data.get("images"),
            video_data=multi_modal_data.get("videos"),
        )
        # Shapes: # S, (1 or K), where S is the response length, K is either 1 or topk depending on
        # the distillation loss settings.
        teacher_ids = torch.tensor(teacher_output.extra_fields["prompt_ids"], dtype=torch.int32)
        teacher_logprobs = torch.tensor(teacher_output.extra_fields["prompt_logprobs"])
        teacher_sampled_logprobs = torch.tensor(teacher_output.extra_fields["prompt_sampled_logprobs"]).squeeze(-1)
        assert teacher_ids.shape[0] == teacher_logprobs.shape[0] == len(sequence_ids)
        assert teacher_sampled_logprobs.shape[0] == len(sequence_ids)

        teacher_entropy = None
        if compute_entropy:
            teacher_entropy = _compute_teacher_entropy(teacher_logprobs)

        return teacher_ids, teacher_logprobs, teacher_sampled_logprobs, teacher_entropy

    async def compute_teacher_logprobs_batch(self, data: DataProto) -> DataProto:
        """Compute teacher log probabilities for a batch of prompt-response pairs."""
        multi_modal_data_batch = data.non_tensor_batch.get("teacher_multi_modal_data")
        tasks = []
        lengths = []
        prompt_width = data.batch["prompts"].shape[1]
        response_width = data.batch["responses"].shape[1]
        compute_entropy = getattr(self.distillation_loss_config, "compute_teacher_entropy", False)

        # Compute logprobs for each sample in the batch
        for i in range(len(data)):
            item = data[i : i + 1]
            sequence_ids, prompt_length, response_length = _unpad_teacher_inputs(item)
            multi_modal_data = None if multi_modal_data_batch is None else multi_modal_data_batch[i]
            lengths.append((prompt_length, response_length))
            tasks.append(
                asyncio.create_task(
                    self.compute_teacher_logprobs_single(
                        sequence_ids=sequence_ids,
                        multi_modal_data=multi_modal_data,
                        compute_entropy=compute_entropy,
                    )
                )
            )
        outputs = await asyncio.gather(*tasks)

        # Pad the teacher logprobs, ids, and any EOPD-specific per-token metadata.
        padded_teacher_ids = []
        padded_teacher_logprobs = []
        padded_teacher_sampled_logprobs = []
        padded_teacher_entropy = []
        has_sampled_logprobs = outputs[0][2] is not None
        has_entropy = compute_entropy and outputs[0][3] is not None
        for (teacher_ids, teacher_logprobs, teacher_sampled_logprobs, teacher_entropy), (
            prompt_length,
            response_length,
        ) in zip(outputs, lengths, strict=True):
            padded_ids, padded_logprobs, padded_sampled_logprobs, padded_entropy = _pad_teacher_outputs(
                teacher_ids,
                teacher_logprobs,
                prompt_width=prompt_width,
                response_width=response_width,
                prompt_length=prompt_length,
                response_length=response_length,
                pad_token_id=self.pad_token_id,
                teacher_sampled_logprobs=teacher_sampled_logprobs,
                teacher_entropy=teacher_entropy,
            )
            padded_teacher_ids.append(padded_ids)
            padded_teacher_logprobs.append(padded_logprobs)
            if has_sampled_logprobs and padded_sampled_logprobs is not None:
                padded_teacher_sampled_logprobs.append(padded_sampled_logprobs)
            if has_entropy and padded_entropy is not None:
                padded_teacher_entropy.append(padded_entropy)

        batch_dict = {
            "teacher_ids": torch.cat(padded_teacher_ids),
            "teacher_logprobs": torch.cat(padded_teacher_logprobs),
        }
        if has_sampled_logprobs and padded_teacher_sampled_logprobs:
            batch_dict["teacher_sampled_logprobs"] = torch.cat(padded_teacher_sampled_logprobs)
        if has_entropy and padded_teacher_entropy:
            batch_dict["teacher_entropy"] = torch.cat(padded_teacher_entropy)

        batch = TensorDict(batch_dict, batch_size=len(data))
        return DataProto(batch=batch)
