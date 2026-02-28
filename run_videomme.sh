#!/bin/bash

# 1. 环境变量设置
export HF_ENDPOINT=https://hf-mirror.com
export PYTHONUNBUFFERED=1

# 2. 显卡与分布式配置
# 这里的 6 代表你用的进程数，0,1,2,3,4,5 代表物理卡号
GPUS=0,1,2,3,4,5
NUM_GPUS=6
PORT=29522

# 3. 运行命令 (以 VideoMME 建图为例)
CUDA_VISIBLE_DEVICES=$GPUS torchrun \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr=127.0.0.1 \
    --nproc_per_node=$NUM_GPUS \
    --master_port=$PORT \
    -m vgent_graph \
    --model_name qwenvl25_7b \
    --task videomme \
    --data_path ./data/VideoMME \
    --graph_path ./graphs