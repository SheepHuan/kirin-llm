#!/bin/bash
set -e
export WANDB_DISABLED=true
export HF_DATASETS_OFFLINE=0
export PYTHONPATH=/root/code/kirin-llm/ddk/tools/tools_dopt:$PYTHONPATH
# 设置为cuda或npu模式
# cuda模式
export DEVICE=cuda
export CUDA_VISIBLE_DEVICES=0,1
# npu模式
# export DEVICE=npu
# export ASCEND_RT_VISIBLE_DEVICES=2,3
ROOT='/root/code/kirin-llm/qwen2'
testcase='qwen2-1_5b'
RUN_FILE=${ROOT}/demo.py
output_dir=${ROOT}/${testcase}/train_output
mkdir -p ${output_dir}
model_path=/root/code/kirin-llm/models/Qwen2.5-1.5B-Instruct
dopt_config=./${testcase}/dopt_config.json
quant_stage=$1
group_size=128
act_bits=16
w_bits=4
python -u \
    ${RUN_FILE} --model-path $model_path \
    --dopt-config $dopt_config \
    --optimize-config ${ROOT}/config.yaml \
    --quant-stage $quant_stage \
    --group-size $group_size \
    --act-bits $act_bits \
    --w-bits $w_bits \
    --output-dir ${output_dir} 2>&1 | tee ${output_dir}/logs.log