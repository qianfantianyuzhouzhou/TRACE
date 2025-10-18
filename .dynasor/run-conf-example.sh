#!/usr/bin/env bash

# Get the directory containing this script
SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"

# Create output directory if it doesn't exist
OUTPUT_DIR="/data/huangjiameng/dynasor-printconf-output"
mkdir -p "${OUTPUT_DIR}"

check_gpu_availability() {
    local gpu_id=$1
    # 定义一个内存使用阈值 (MB)
    # 如果 GPU 内存使用超过此值，则认为该 GPU 正在被占用。
    # 您可以根据实际情况调整这个阈值。例如，如果只想排除有大型模型加载的 GPU，可以设置得更高。
    local memory_threshold=500 
    
    echo "Checking availability for GPU $gpu_id..."
    while true; do
        # 获取指定 GPU 的内存使用情况 (MB)
        # 使用 -i 选项指定 GPU 索引
        # 2>/dev/null 用于抑制错误信息，例如 GPU ID 无效的情况
        local gpu_memory_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu_id" 2>/dev/null)
        
        # 检查 nvidia-smi 命令是否成功执行，以及是否获取到有效的数字值
        # 如果获取到的值为空或不是数字，说明命令可能失败或输出不符合预期
        if [[ -z "$gpu_memory_used" || ! "$gpu_memory_used" =~ ^[0-9]+$ ]]; then
            echo "Warning: Unable to get valid memory usage for GPU $gpu_id. Retrying in 10 seconds."
            sleep 10
            continue
        fi

        # 判断 GPU 内存使用是否超过阈值
        if (( gpu_memory_used > memory_threshold )); then
            echo "GPU $gpu_id is currently in use (Memory: ${gpu_memory_used}MB > ${memory_threshold}MB threshold). Waiting for 10 seconds..."
            sleep 300
        else
            echo "GPU $gpu_id is free (Memory: ${gpu_memory_used}MB <= ${memory_threshold}MB threshold)."
            break # GPU 空闲，跳出循环
        fi
    done
}

check_gpu_availability 0
check_gpu_availability 1

# Run the token deprivation experiment
set -x
CUDA_VISIBLE_DEVICES=0,1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V1=0  python "${SCRIPT_DIR}/run-local-conf-new.py" \
    --model "/data/huangjiameng/checkpoints/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" \
    --dataset "aime24" \
    --step 128 \
    --max-tokens 16384 \
    --start 0 \
    --end 30 \
    --num-trials 1 \
    --output "${OUTPUT_DIR}/aime24_step128_max16384_trials1" \
    --probe-tokens 20 \
    --probe "... Oh, I suddenly got the answer to the whole problem, **Final Answer**\n\n\\[ \\boxed{" \
    "$@" &

check_gpu_availability 2
check_gpu_availability 3

CUDA_VISIBLE_DEVICES=2,3 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V1=0  python "${SCRIPT_DIR}/run-local-conf-new.py" \
    --model "/data/huangjiameng/checkpoints/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" \
    --dataset "math500" \
    --step 128 \
    --max-tokens 16384 \
    --start 0 \
    --end 150 \
    --num-trials 1 \
    --output "${OUTPUT_DIR}/math500_step128_max16384_trials1" \
    --probe-tokens 20 \
    --probe "... Oh, I suddenly got the answer to the whole problem, **Final Answer**\n\n\\[ \\boxed{" \
    "$@" &

check_gpu_availability 4
check_gpu_availability 5

CUDA_VISIBLE_DEVICES=4,5 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V1=0  python "${SCRIPT_DIR}/run-local-conf-new.py" \
    --model "/data/huangjiameng/checkpoints/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" \
    --dataset "math500" \
    --step 128 \
    --max-tokens 16384 \
    --start 150 \
    --end 300 \
    --num-trials 1 \
    --output "${OUTPUT_DIR}/math500_step128_max16384_trials1" \
    --probe-tokens 20 \
    --probe "... Oh, I suddenly got the answer to the whole problem, **Final Answer**\n\n\\[ \\boxed{" \
    "$@" &

check_gpu_availability 6
check_gpu_availability 7

CUDA_VISIBLE_DEVICES=6,7 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V1=0  python "${SCRIPT_DIR}/run-local-conf-new.py" \
    --model "/data/huangjiameng/checkpoints/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" \
    --dataset "math500" \
    --step 128 \
    --max-tokens 16384 \
    --start 300 \
    --end 450 \
    --num-trials 1 \
    --output "${OUTPUT_DIR}/math500_step128_max16384_trials1" \
    --probe-tokens 20 \
    --probe "... Oh, I suddenly got the answer to the whole problem, **Final Answer**\n\n\\[ \\boxed{" \
    "$@" &

sleep 300

check_gpu_availability 0
check_gpu_availability 1

CUDA_VISIBLE_DEVICES=0,1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V1=0  python "${SCRIPT_DIR}/run-local-conf-new.py" \
    --model "/data/huangjiameng/checkpoints/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" \
    --dataset "amc23" \
    --step 128 \
    --max-tokens 16384 \
    --start 0 \
    --end 40 \
    --num-trials 1 \
    --output "${OUTPUT_DIR}/amc23_step128_max16384_trials1" \
    --probe-tokens 20 \
    --probe "... Oh, I suddenly got the answer to the whole problem, **Final Answer**\n\n\\[ \\boxed{" \
    "$@" &

sleep 300

check_gpu_availability 0
check_gpu_availability 1

CUDA_VISIBLE_DEVICES=0,1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V1=0  python "${SCRIPT_DIR}/run-local-conf-new.py" \
    --model "/data/huangjiameng/checkpoints/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" \
    --dataset "math500" \
    --step 128 \
    --max-tokens 16384 \
    --start 450 \
    --end 500 \
    --num-trials 1 \
    --output "${OUTPUT_DIR}/math500_step128_max16384_trials1" \
    --probe-tokens 20 \
    --probe "... Oh, I suddenly got the answer to the whole problem, **Final Answer**\n\n\\[ \\boxed{" \
    "$@" &

set +x

# CUDA_VISIBLE_DEVICES=0,1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V1=0  python "benchmark/TokenDeprivation/run-local-conf-new.py" \
#     --model "/data/huangjiameng/checkpoints/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" --dataset "aime24" --step 32 --max-tokens 32 --start 0 --end 1 --num-trials 1 \
#     --output "/data/huangjiameng/dynasor-temp" \
#     --probe-tokens 20 \
#     --probe "... Oh, I suddenly got the answer to the whole problem, **Final Answer**\n\n\\[ \\boxed{" \
#     "$@" &