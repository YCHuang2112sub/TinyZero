# vLLM 0.10.2 Support for TinyZero

This fork of TinyZero has been updated to support vLLM 0.10.2, which provides better support for Qwen3 models.

## Changes Made

### 1. Updated vLLM Version
- Updated from vLLM 0.6.3 to vLLM 0.10.2
- Updated transformers requirement to >=4.55.2 for compatibility

### 2. Added vLLM 0.10.2 Compatibility Layer
Created new compatibility modules in `verl/third_party/vllm/vllm_v_0_10_2/`:
- `__init__.py` - Module initialization
- `llm.py` - LLM class wrapper for vLLM 0.10.2 API
- `arg_utils.py` - Engine arguments handling
- `llm_engine_sp.py` - LLM Engine wrapper
- `parallel_state.py` - Distributed utilities wrapper
- Additional support files copied from vllm_v_0_6_3

### 3. Updated Main vLLM Loader
Modified `verl/third_party/vllm/__init__.py` to detect and load vLLM 0.10.2

### 4. Memory Optimization Script
Added `scripts/train_tiny_zero_low_mem.sh` with reduced memory settings for training:
- Reduced batch sizes
- Lower GPU memory utilization (0.25)
- Smaller micro batch sizes
- Limited max sequences and tokens

## Installation

```bash
pip install -r requirements.txt
```

## Running Training with Qwen3

Set environment variables:
```bash
export N_GPUS=2
export BASE_MODEL="Qwen/Qwen3-4B-Instruct-2507"
export DATA_DIR="./data"
export ROLLOUT_TP_SIZE=2
export EXPERIMENT_NAME=countdown-qwen3-4b-instruct
export VLLM_ATTENTION_BACKEND=XFORMERS
export TRANSFORMERS_NO_TORCHVISION=1
```

Run training:
```bash
# Standard memory settings
bash ./scripts/train_tiny_zero.sh

# Or with reduced memory settings
bash ./scripts/train_tiny_zero_low_mem.sh
```

## Known Issues
- High memory usage with default settings may cause OOM errors
- Use the low memory script for systems with limited GPU memory
- NCCL timeouts may occur with very large batch sizes

## Compatibility
- Python 3.11+
- CUDA 12.x
- PyTorch 2.8.0
- vLLM 0.10.2
- Transformers 4.55.2+