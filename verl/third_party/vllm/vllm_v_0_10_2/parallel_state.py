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

# Import from vLLM's distributed utilities
try:
    from vllm.distributed import (
        get_tensor_model_parallel_world_size,
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_group,
        init_distributed_environment,
        destroy_model_parallel,
    )
except ImportError:
    # Fallback for older vLLM API
    from vllm.distributed.parallel_state import (
        get_tensor_model_parallel_world_size,
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_group,
        init_distributed_environment,
        destroy_model_parallel,
    )

# Export the functions
__all__ = [
    'get_tensor_model_parallel_world_size',
    'get_tensor_model_parallel_rank',
    'get_tensor_model_parallel_group',
    'init_distributed_environment',
    'destroy_model_parallel',
]