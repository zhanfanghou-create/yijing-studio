# deploy/vdn —— VDN-H3 官方推理层的 vendored 副本

## 来源

- 上游：https://github.com/OpenVDN/vdn-minimax-h3
- 分支：`main`，拉取时间 2026-11-29
- 内容：`src/**/*.py`（73 个）+ `configs/**/*.yaml` + `LICENSE`
- 许可：**Apache License 2.0**（见同目录 `LICENSE`，原样保留）
- 权重另计：`OpenVDN/vdn-minimax-h3` 的 `ckpts/` 是 **MiniMax H3 Community License**，
  有地域与用途限制，与代码许可不是一回事。

## 与上游的差异

**代码一行未改。** 只做了三件事：

1. 从仓库里剔掉了权重、示例媒体、训练脚本的 `__init__` 空壳（保留下来的 `src/training/`
   仅为满足 `src/models/*` 的 import 关系）。
2. 文件名里的 `/` 落盘成真实目录，未重命名任何模块。
3. 本文件。

所以升级上游时按路径整目录覆盖即可，不需要 merge。

## 入口

```bash
# 1) 文本编码（独立进程，跑完即退出 —— 这是「小显存也能跑」的关键）
python src/inference/encode_prompt.py --prompt "..." --out prompt.pt --model_root <MiniMax-H3 快照>

# 2) 渲染（DiT + VAE）
python src/inference/infer.py --config configs/inference/8nfe.yaml \
    checkpoint=<stage-dmd-step-250> base_source=<h3-base> \
    render.prompt_file=prompt.pt render.out=out.mp4
```

## 三条必须先知道的硬约束

1. **分辨率写死在 `src/inference/render.py:26`**：`LATENT_H, LATENT_W = 48, 84`
   → 768×1344（16 倍空间 VAE）。配置里没有 width/height 字段。
   要出别的画幅只能改这两个常量（或在调用前覆盖模块属性）。

2. **文本编码器是 bf16 的 `Qwen3VLForConditionalGeneration`**（`encode_prompt.py:82`），
   来自 `MiniMaxAI/MiniMax-H3` 的 `text_encoder/`。这套是 **60 GB 级**，
   所以官方的编码步骤要 ≥64 GB 内存。
   参考项目 FreeVideo 能做到「8 GB 显存 / 16 GB 内存」是因为它换成了
   `t8star/Vdn-Minimax-H3-Comfy` 的 **NVFP4 AWQ 15.69 GB** 编码器 —— 那是另一份权重，
   且它的加载代码不在本目录（在 FreeVideo 的 ComfyUI 桥里）。

3. **`infer.py` 一次性 `transformer.to(device)`**（`assemble.py:126`），没有 offload。
   33 GB 的 bf16 主干要求整卡放下。要小卡跑得自己挂 `transformer_blocks` 的
   pre-forward hook 做分块换入 —— 原理与我们 `deploy/block_stream.py` 相同。

## 依赖（本机 `.venv` 里缺的）

已装：`torch 2.6.0+cu124` / `diffusers 0.42.1` / `transformers 5.22.2` / `accelerate 1.15.0` /
`safetensors 0.8.0` / `numpy 2.5.4` / `huggingface_hub 2.4.0`

**缺**：`omegaconf`（配置层硬依赖）、`peft`（LoRA 合并）、`torchao`（fp8 量化）、
`triton`（`inference_kernels: true` 时用到；Windows 上要 `triton-windows`）

只跑 `8nfe.yaml`（rung 0，`inference_kernels: false`）不需要 triton。
