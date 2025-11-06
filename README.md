# CANNKit大语言模型轻量化

1. 量化文档：https://developer.huawei.com/consumer/cn/doc/harmonyos-guides/cannkit-large-language-model
2. DDK下载：https://developer.huawei.com/consumer/cn/doc/hiai-Library/tools-download-0000001060044334

```bash
pip install modelscope
modelscope download --model Qwen/Qwen2.5-7B-Instruct --local_dir models/Qwen2.5-7B-Instruct

export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download --resume-download Dream-org/Dream-v0-Instruct-7B --local-dir models/Dream-v0-Instruct-7B
```


```bash

```