# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

from vllm.engine.llm_engine import LLMEngine as vLLMEngine


class LLMEngine(vLLMEngine):
    """LLMEngine wrapper for vLLM 0.10.2 compatibility."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @classmethod
    def from_engine_args(cls, engine_args):
        """Create an LLMEngine from the engine arguments."""
        # Convert engine args to dict and create engine
        engine_args_dict = engine_args.to_dict() if hasattr(engine_args, 'to_dict') else vars(engine_args)
        return cls(**engine_args_dict)