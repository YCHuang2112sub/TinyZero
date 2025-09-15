# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023 The vLLM team.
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
# Adapted for vLLM 0.10.2

from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from transformers import PretrainedConfig, PreTrainedTokenizer, PreTrainedTokenizerFast
from verl.workers.rollout.tokenizer import HybridEngineBaseTokenizer
from vllm import LLM as vLLM_LLM
from vllm.outputs import RequestOutput
from vllm.utils import Counter

from .arg_utils import EngineArgs
from .llm_engine_sp import LLMEngine


class LLM(vLLM_LLM):
    """An LLM for generating texts from given prompts and sampling parameters.

    This class includes a tokenizer, a language model (possibly distributed
    across multiple GPUs), and GPU memory space allocated for intermediate
    states (aka KV cache). Given a batch of prompts and sampling parameters,
    this class generates texts from the model, using an intelligent batching
    mechanism and efficient memory management.

    NOTE: This class is intended to be used for offline inference. For online
    serving, use the `AsyncLLMEngine` class instead.
    NOTE: For the comprehensive list of arguments, see `EngineArgs`.
    """

    def __init__(
        self,
        model: Optional[Union[nn.Module, dict, str]] = None,
        tokenizer: Optional[Union[PreTrainedTokenizer, PreTrainedTokenizerFast, HybridEngineBaseTokenizer,
                                  str]] = None,
        tokenizer_mode: str = "auto",
        trust_remote_code: bool = False,
        tensor_parallel_size: int = 1,
        dtype: str = "auto",
        quantization: Optional[str] = None,
        revision: Optional[str] = None,
        tokenizer_revision: Optional[str] = None,
        seed: int = 0,
        gpu_memory_utilization: float = 0.9,
        swap_space: int = 4,
        cpu_offload_gb: float = 0,
        enforce_eager: Optional[bool] = None,
        max_seq_len_to_capture: int = 8192,
        disable_custom_all_reduce: bool = False,
        **kwargs,
    ) -> None:
        if "disable_log_stats" not in kwargs:
            kwargs["disable_log_stats"] = True
        if enforce_eager is not None:
            kwargs["enforce_eager"] = enforce_eager
        else:
            kwargs.setdefault("enforce_eager", False)

        super_kwargs = {}
        # Map old arguments to new ones for vLLM 0.10.2
        if model is not None:
            if isinstance(model, str):
                super_kwargs["model"] = model
            elif isinstance(model, nn.Module):
                # For nn.Module, we'll need to handle this specially
                super_kwargs["model"] = getattr(model, 'config', PretrainedConfig()).name_or_path
                if not super_kwargs["model"]:
                    super_kwargs["model"] = "custom"

        if tokenizer is not None:
            if isinstance(tokenizer, str):
                super_kwargs["tokenizer"] = tokenizer
            elif isinstance(tokenizer, (PreTrainedTokenizer, PreTrainedTokenizerFast)):
                super_kwargs["tokenizer"] = tokenizer
            elif isinstance(tokenizer, HybridEngineBaseTokenizer):
                super_kwargs["tokenizer"] = tokenizer.tokenizer

        super_kwargs["tokenizer_mode"] = tokenizer_mode
        super_kwargs["trust_remote_code"] = trust_remote_code
        super_kwargs["tensor_parallel_size"] = tensor_parallel_size
        super_kwargs["dtype"] = dtype
        super_kwargs["quantization"] = quantization
        super_kwargs["revision"] = revision
        super_kwargs["tokenizer_revision"] = tokenizer_revision
        super_kwargs["seed"] = seed
        super_kwargs["gpu_memory_utilization"] = gpu_memory_utilization
        super_kwargs["swap_space"] = swap_space
        super_kwargs["cpu_offload_gb"] = cpu_offload_gb
        super_kwargs["max_seq_len_to_capture"] = max_seq_len_to_capture
        super_kwargs["disable_custom_all_reduce"] = disable_custom_all_reduce

        # Add any additional kwargs that might be needed
        super_kwargs.update(kwargs)

        # Initialize the parent class
        super().__init__(**super_kwargs)

    @classmethod
    def from_engine_args(cls, engine_args: EngineArgs) -> "LLM":
        """Creates an LLM instance from the engine arguments."""
        # Create a new LLM instance from EngineArgs
        engine_args_dict = engine_args.to_dict() if hasattr(engine_args, 'to_dict') else vars(engine_args)
        return cls(**engine_args_dict)


__all__ = ['LLM', 'LLMEngine']