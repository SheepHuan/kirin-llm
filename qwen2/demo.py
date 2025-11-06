import os
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.append('/root/code/kirin-llm/ddk/tools/tools_dopt/dopt_pytorch_py3')
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
def get_quanted_model(base_model, dopt_config, quanted_ckpt):
    """
    加载量化模型核心函数
    :param base_model: 原始HF模型对象
    :param dopt_config: 量化配置文件路径（dopt_config.json）
    :param quanted_ckpt: 量化权重路径（trained.pth）
    :return: 量化后的模型
    """
    from dopt.dopt_llm.do_opt import(
        optimize_model,
        set_quant_state,
        set_calibrate_state,
        set_run_mode,
    )
    # 模型量化优化（根据配置文件应用4bit量化策略）
    model = optimize_model(base_model, dopt_config)
    # 加载量化权重（强制CPU加载避免显存冲突）
    model.load_state_dict(torch.load(quanted_ckpt, map_location=torch.device('cpu')), strict=True)
    # 设置量化状态
    set_quant_state(model, weight_state=True, input_state=True)  # 启用权重和激活量化
    set_calibrate_state(model, False)  # 关闭校准模式
    set_run_mode(model, "hardware")   # 设置为硬件推理模式
    model.eval()
    return model
def generate(prompt = "Give me a short introduction to large language model."):
    """
    量化模型推理函数
    :param prompt: 输入文本（默认示例prompt）
    :return: 模型生成的响应
    """
    # 构建Qwen2专用对话模板
    messages = [
        {"role": "system", "content": "You are Qwen, created by Alibaba Cloud..."},
        {"role": "user", "content": prompt}
    ]
    # 应用模板并tokenize
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    # 执行生成
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=512,  # 控制最大生成长度
    )
    # 后处理：去除输入部分
    generated_ids = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
if __name__ == '__main__':
    # === 1. 加载原始模型 ===
    model_name = "/root/code/kirin-llm/models/Qwen2.5-1.5B-Instruct"  # 需替换为实际模型路径
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,  # 半精度加载
        device_map="cpu"           # 自动分配GPU
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # === 2. 加载量化模型 ===
    quant_res_root = '/root/code/kirin-llm/qwen2/qwen2-1_5b'  # 量化结果目录
    dopt_config = f"{quant_res_root}/dopt_config.json"    # 阶段一生成的配置文件
    quanted_ckpt = f"{quant_res_root}/train_output/trained.pth"  # 阶段二生成的权重
    model = get_quanted_model(
        model,
        dopt_config,  # 需确保已正确配置量化参数
        quanted_ckpt   # 需与当前模型架构匹配
    )
    # === 3. 执行推理测试 ===
    prompt = "who are you?"
    response = generate(prompt)
    print("量化模型推理结果：", response)
    """
    预期输出示例：
    "Hi, I am Qwen, ..."
    """