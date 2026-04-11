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

from types import SimpleNamespace

import torch
from tensordict import TensorDict

from verl.trainer.distillation.losses import compute_eopd_loss, distillation_ppo_loss
from verl.workers.config import DistillationConfig, DistillationLossConfig


def test_eopd_uses_teacher_logprob_of_student_token():
    data = TensorDict(
        {
            "input_ids": torch.tensor([[101, 102, 201, 202]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1, 1]], dtype=torch.long),
            "response_mask": torch.tensor([[1, 1]], dtype=torch.long),
            "position_ids": torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
            "prompts": torch.tensor([[101, 102]], dtype=torch.long),
            "responses": torch.tensor([[201, 202]], dtype=torch.long),
            "teacher_ids": torch.tensor([[11, 12], [21, 22], [31, 32], [41, 42]], dtype=torch.long),
            "teacher_logprobs": torch.tensor(
                [[-0.5, -0.8], [-0.2, -0.7], [-0.1, -0.9], [-0.4, -1.0]], dtype=torch.float32
            ),
            "teacher_sampled_logprobs": torch.tensor([0.0, -3.5, -0.8, 0.0], dtype=torch.float32),
            "teacher_entropy": torch.tensor([0.0, 0.2, 1.0, 0.0], dtype=torch.float32),
        },
        batch_size=[],
    )

    model_output = {
        "distillation_losses": torch.tensor([0.0, 1.2, 0.4, 0.0], dtype=torch.float32),
        "student_mass": torch.tensor([0.0, 0.7, 0.6, 0.0], dtype=torch.float32),
        "teacher_mass": torch.tensor([0.0, 0.8, 0.9, 0.0], dtype=torch.float32),
        "log_probs": torch.tensor([0.0, -1.2, -0.7, 0.0], dtype=torch.float32),
    }
    distillation_config = DistillationConfig(
        distillation_loss=DistillationLossConfig(
            loss_mode="eopd",
            topk=2,
            entropy_aware=True,
            entropy_threshold=0.8,
        )
    )

    reverse_kl_losses, metrics = compute_eopd_loss(
        config=SimpleNamespace(),
        distillation_config=distillation_config,
        model_output=model_output,
        data=data,
    )

    torch.testing.assert_close(reverse_kl_losses, torch.tensor([[2.3, 0.1]], dtype=torch.float32))
    torch.testing.assert_close(model_output["eopd_supervised_fkl"], torch.tensor([[0.0, 0.4]], dtype=torch.float32))
    assert metrics["distillation/eopd_high_entropy_ratio"] == 0.5


def test_eopd_fkl_coef_scales_supervised_term(monkeypatch):
    data = TensorDict(
        {
            "input_ids": torch.tensor([[101, 102, 201, 202]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1, 1]], dtype=torch.long),
            "response_mask": torch.tensor([[1, 1]], dtype=torch.long),
            "position_ids": torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
            "prompts": torch.tensor([[101, 102]], dtype=torch.long),
            "responses": torch.tensor([[201, 202]], dtype=torch.long),
            "teacher_ids": torch.tensor([[11, 12], [21, 22], [31, 32], [41, 42]], dtype=torch.long),
            "teacher_logprobs": torch.tensor(
                [[-0.5, -0.8], [-0.2, -0.7], [-0.1, -0.9], [-0.4, -1.0]], dtype=torch.float32
            ),
            "teacher_sampled_logprobs": torch.tensor([0.0, -3.5, -0.8, 0.0], dtype=torch.float32),
            "teacher_entropy": torch.tensor([0.0, 0.2, 1.0, 0.0], dtype=torch.float32),
        },
        batch_size=[],
    )

    model_output = {
        "distillation_losses": torch.tensor([0.0, 1.2, 0.4, 0.0], dtype=torch.float32),
        "student_mass": torch.tensor([0.0, 0.7, 0.6, 0.0], dtype=torch.float32),
        "teacher_mass": torch.tensor([0.0, 0.8, 0.9, 0.0], dtype=torch.float32),
        "log_probs": torch.tensor([0.0, -1.2, -0.7, 0.0], dtype=torch.float32),
    }
    distillation_config = DistillationConfig(
        distillation_loss=DistillationLossConfig(
            loss_mode="eopd",
            topk=2,
            entropy_aware=True,
            entropy_threshold=0.8,
            eopd_fkl_coef=2.5,
            use_policy_gradient=False,
            use_task_rewards=False,
        )
    )
    actor_config = SimpleNamespace(
        loss_agg_mode="token-mean",
        global_batch_info={"dp_size": 1, "batch_num_tokens": 2, "global_batch_size": 1, "loss_scale_factor": None},
    )

    monkeypatch.setattr("verl.trainer.distillation.losses.ppo_loss", lambda *args, **kwargs: (0.0, {}))

    total_loss, metrics = distillation_ppo_loss(
        config=actor_config,
        distillation_config=distillation_config,
        model_output=model_output,
        data=data,
    )

    # reverse KL mean over valid response tokens: (2.3 + 0.1) / 2 = 1.2
    # masked forward KL mean over valid response tokens: (0.0 + 0.4) / 2 = 0.2
    # total = 1.2 + 2.5 * 0.2 = 1.7
    torch.testing.assert_close(total_loss, torch.tensor(1.7, dtype=torch.float32))
    assert metrics["distillation/eopd_supervised_fkl_coef"] == 2.5
