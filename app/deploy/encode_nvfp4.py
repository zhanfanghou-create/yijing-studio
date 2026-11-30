"""用 NVFP4 量化的 Qwen3-VL-32B 编码提示词（15.69 GB，代替 62 GB 的 bf16 编码器）。

为什么不用官方的 `encode_prompt.py`
===================================

官方那份 `text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(...)`
一次把 62 GB 权重读进内存并 `.to(device)`。参考项目的 8 GB 显存 / 16 GB 内存
门槛靠两件事撑着，这是其中一件（另一件是主干按块流式）：
换用 NVFP4 权重后文件只有 15.69 GB，逐层反量化 → 前向 → 丢回 meta。

实测机制（本机验证，非估算）
----------------------------

`accelerate.init_empty_weights()` 让全部 108 个参数挂在 meta 上（零内存），
然后给每个 decoder layer 挂一对 hook：

  forward_pre_hook  → `layer.to_empty()` 分配 → 从 NVFP4 反量化填入 → `.to(dev)`
  forward_hook      → `layer.to("meta")` 释放

跑 6 层的小模型验证：**峰值同时实化 1 层**，跑完全部回 meta，RSS 稳定。
真实 50 层的峰值 = 一层 bf16（约 0.97 GB）+ 上一层的释放延迟，
加上 mmap 的 15.69 GB 页缓存 —— 32 GB 内存的机器可以跑。

两处非标准的地方（都不是从文档抄的，是数据判定出来的）
=====================================================

1. **权重是 `W_bf / r`，norm 是 `ln_bf × r`。**
   q/k/v/gate/up 没有 `pre_quant_scale`，它们的通道缩放被折进了
   `input_layernorm` / `post_attention_layernorm` 的 gamma。
   因为 `LayerNorm(x, γ·r) = LayerNorm(x, γ)·r`，而权重正好是 `W/r`，
   相乘还原 —— 所以**直接用 NV 自带的 norm，不要乘任何通道 scale**。

2. **o_proj / down_proj 有 `pre_quant_scale`，要在激活侧乘。**
   用 forward_pre_hook 把输入改成 `x * pqs`，权重保持原样。

层数：文件里只有 50 层（上游 bf16 是 64 层）。H3 只要
`hidden_states[50]`，即第 50 层输出，所以 t8star 裁剪掉了后 14 层。
这里按文件实际层数构建，并断言层数一致 —— 少于 51 层（50 层 + embedding）
就拿不到第 50 层，会静默取到最后但语义不同。

首尾帧 / 参考图（2026-11-30 补）
==============================

之前以为「首尾帧要 bf16 编码器，与 NVFP4 的 16 GB 路线冲突」，**这个结论是错的**。
按 safetensors 头部逐张量核对（头部声明末端与文件字节差 0，不是猜的）：

    visual.*（27 个 blocks + deepstack mergers + patch_embed + pos_embed）
    1.191 GB，**原样 BF16**，就在这份 15.69 GB 的文件里

t8star 只量化了语言层。所以带图请求只需要多实化 1.19 GB 的视觉塔，
语言层照旧逐层搬运 —— 内存线不动，纯文生视频也完全不碰视觉塔。

视觉塔之后还要 VAE（约 250 MB）把图压成 `condition_latents`，那是
`vdn_keyframes.encode_latents` 的事，与编码器无关。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nvfp4_dequant as nq   # noqa: E402

TEXT_ENCODER_LAYER = 50   # 与 vdn/src/inference/encode_prompt.py 保持一致
TEXT_TAG = 1


def _rss_mb() -> float:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e6
    except Exception:
        return -1.0


def detect_layers(nv: nq.NVFP4File) -> tuple[int, str]:
    """从文件里数出文本层数与前缀（`model.layers.`）。"""
    import re
    best_n, prefix = 0, ""
    seen: dict[str, int] = {}
    for k in nv.keys:
        m = re.match(r"^(.*?)layers\.(\d+)\.", k)
        if m:
            seen[m.group(1)] = max(seen.get(m.group(1), -1), int(m.group(2)))
    if not seen:
        raise RuntimeError("NVFP4 文件里没找到任何 `...layers.N.` —— 不是文本编码器？")
    for p, n in seen.items():
        if n >= best_n:
            best_n, prefix = n, p
    return best_n + 1, prefix


def build_config(model_root: Path, layers: int):
    """读上游 `text_encoder/config.json`，把层数改成文件里的实际值。

    不直接 `from_pretrained` —— 那会把 62 GB bf16 拉回来，正是我们要避开的。
    """
    from transformers import Qwen3VLConfig

    cfg_path = model_root / "text_encoder" / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"缺 {cfg_path}。构建模型架构需要它（几 KB），"
            "从 MiniMaxAI/MiniMax-H3 的 text_encoder/ 取。"
        )
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    tc = dict(raw.get("text_config") or {})
    have = int(tc.get("num_hidden_layers") or 0)
    if have and have != layers:
        print(f"  config 写 {have} 层，权重文件里 {layers} 层 → 按文件（H3 只需第 "
              f"{TEXT_ENCODER_LAYER} 层，上游裁掉了后 {have - layers} 层）", flush=True)
    tc["num_hidden_layers"] = layers
    # layer_types 要跟着层数截断，否则 transformers 会因为长度不符报错
    lt = tc.get("layer_types")
    if isinstance(lt, list) and len(lt) != layers:
        tc["layer_types"] = lt[:layers]
    raw["text_config"] = tc
    cfg = Qwen3VLConfig(**{k: v for k, v in raw.items() if not k.startswith("_")})
    return cfg


def _fill_linear(mod: torch.nn.Module, w: torch.Tensor) -> None:
    if mod.weight.shape != w.shape:
        raise RuntimeError(f"形状不符：模块 {tuple(mod.weight.shape)} vs 权重 {tuple(w.shape)}")
    mod.weight.data = w.to(mod.weight.dtype)


def _fill_param(mod: torch.nn.Module, w: torch.Tensor) -> None:
    if mod.weight.shape != w.shape:
        raise RuntimeError(f"形状不符：{tuple(mod.weight.shape)} vs {tuple(w.shape)}")
    mod.weight.data = w.to(mod.weight.dtype)


NORM_KEYS = (
    ("input_layernorm", "input_layernorm.weight"),
    ("post_attention_layernorm", "post_attention_layernorm.weight"),
    ("self_attn.q_norm", "self_attn.q_norm.weight"),
    ("self_attn.k_norm", "self_attn.k_norm.weight"),
)
QUANT_KEYS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
    "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)
AWQ_KEYS = ("self_attn.o_proj", "mlp.down_proj")   # 有 pre_quant_scale 的两个


def _submodule(layer: torch.nn.Module, dotted: str) -> torch.nn.Module:
    holder, attr = layer, dotted
    if "." in dotted:
        name, attr = dotted.rsplit(".", 1)
        holder = getattr(layer, name)
    return getattr(holder, attr)


def _non_persistent_buffers(module: torch.nn.Module) -> set[str]:
    """模块树里所有**非持久缓冲**的全名（`rotary_pos_emb.inv_freq` 这类）。

    它们不进 checkpoint（`persistent=False`），所以 NVFP4 文件里必然没有 ——
    把它们当成「文件缺张量」来报错，就会误判成「这份权重不含视觉塔」。
    反过来，`init_empty_weights()` 会把它们在 `__init__` 里算好的值一起挪到 meta，
    于是值也丢了，之后必须重算（见 `fill_visual` 末尾）。
    """
    out: set[str] = set()
    for name, mod in module.named_modules():
        for buf in getattr(mod, "_non_persistent_buffers_set", ()) or ():
            out.add(f"{name}.{buf}" if name else buf)
    return out


def fill_visual(visual: torch.nn.Module, nv: "nq.NVFP4File", dtype: torch.dtype) -> float:
    """把视觉塔（VLM 的 ViT）从 NVFP4 文件里实化进 `visual` 模块。

    视觉塔在文件里是**原样 BF16**，没有量化 —— t8star 只量化了语言层。
    所以这里不需要反量化，只需要「从 meta 上搬下来」：

        visual.blocks.0..26（27 块） / visual.deepstack_merger_list.0..2
        visual.merger / visual.patch_embed / visual.pos_embed

    合计 1.191 GB（实测：文件里 `visual.*` 的 data_offsets 之和）。
    这笔内存**只有在带图的请求里才花** —— 纯文生视频不碰它，
    所以 16 GB 的内存线没有被它抬高。

    按 `named_parameters` + `named_buffers` 逐个填，不写死清单：
    transformers 换版本时视觉塔的子模块名会变，写死清单会静默漏填，
    而漏填的后果是前向在 meta 上炸或者拿未初始化内存当权重（「能跑但不对」）。

    两处必须特殊处理，否则会「跑得通但结果是歪的」：

      1. **非持久缓冲**（`rotary_pos_emb.inv_freq` / `original_inv_freq`）不在文件里。
         不填 → 留在 meta 上直接报错；`to_empty` 分到空内存 → 拿到垃圾值，
         RoPE 频率全错，出片结构崩坏而**没有任何报错**。
         做法：重建这类模块（它们没有参数，重跑 `__init__` 最忠实）。
      2. 参数值一律按文件写，dtype 用调用方给的（bf16），
         不要因为模型默认是 fp32 就让视觉塔翻倍占内存。
    """
    if visual is None:
        raise RuntimeError(
            "模型没有 visual 子模块 —— 这份 config 不是 Qwen3-VL？"
            "首尾帧/参考图需要视觉塔。"
        )
    visual.to_empty(device="cpu")
    npb = _non_persistent_buffers(visual)

    total = 0
    with torch.no_grad():
        for name, p in list(visual.named_parameters()):
            key = f"visual.{name}"
            if not nv.has(key):
                raise RuntimeError(
                    f"NVFP4 文件里没有 `{key}` —— 这份量化权重不含视觉塔，"
                    "只能做文生视频（不带图）。"
                )
            w = nv.get(key)
            if tuple(p.shape) != tuple(w.shape):
                raise RuntimeError(
                    f"visual 形状不符 {name}: 模型 {tuple(p.shape)} vs 文件 {tuple(w.shape)}")
            p.data = w.to(dtype)
            total += p.numel() * p.element_size()
        for name, b in list(visual.named_buffers()):
            if name in npb:
                continue
            key = f"visual.{name}"
            if not nv.has(key):
                raise RuntimeError(f"NVFP4 文件里没有持久缓冲 `{key}`")
            w = nv.get(key)
            if tuple(b.shape) != tuple(w.shape):
                raise RuntimeError(f"visual 缓冲形状不符 {name}")
            b.copy_(w.to(b.dtype))
            total += b.numel() * b.element_size()

    # ---- 重建非持久缓冲（值要重算，不能留空）----
    rebuilt = []
    for name, mod in visual.named_modules():
        if not (getattr(mod, "_non_persistent_buffers_set", ()) or ()):
            continue
        if any(True for _ in mod.parameters(recurse=False)) or list(mod.children()):
            raise RuntimeError(
                f"视觉塔的 `{name or '<root>'}` 同时带非持久缓冲与参数，"
                "无法安全重建 —— 需要在 fill_visual 里单独处理这一层。")
        cfg = getattr(mod, "config", None)
        if cfg is None:
            raise RuntimeError(
                f"视觉塔的 `{name}` 有非持久缓冲但没有 `config`，"
                "无法重算其值（例如 RoPE 的 inv_freq）—— 请扩展 fill_visual。")
        type(mod).__init__(mod, cfg)
        rebuilt.append(name)

    stuck_p = [n for n, p in visual.named_parameters() if p.device.type == "meta"]
    stuck_b = [n for n, b in visual.named_buffers() if b.device.type == "meta"]
    if stuck_p or stuck_b:
        raise RuntimeError(
            f"视觉塔还有 {len(stuck_p) + len(stuck_b)} 个张量在 meta 上："
            f"{(stuck_p + stuck_b)[:6]}")
    return total / 1e9


def fill_layer(layer: torch.nn.Module, nv: "nq.NVFP4File", base: str,
               dtype: torch.dtype) -> None:
    """把一层的 11 个参数从 NVFP4 反量化后填进去。

    `base` 形如 `model.layers.7.`（带尾点）。

    填完立刻断言没有参数还留在 meta —— 漏填一个（比如某个新版本的
    transformers 多了一个 bias）的后果是前向在 meta 上报错，
    或者更糟：`to_empty` 分到的未初始化内存被当成权重用，
    结果「能跑但不对」，而且差值不会指向这里。
    """
    with torch.no_grad():
        for sub, key in NORM_KEYS:
            m = _submodule(layer, sub)
            w = nv.get(base + key).to(dtype)
            if m.weight.shape != w.shape:
                raise RuntimeError(
                    f"{base}{key} 形状 {tuple(m.weight.shape)} vs {tuple(w.shape)}")
            m.weight.data = w
        for sub in QUANT_KEYS:
            _fill_linear(_submodule(layer, sub),
                         nv.dequant_linear(base + sub + ".weight", dtype))
    stuck = [n for n, p in layer.named_parameters() if p.device.type == "meta"]
    if stuck:
        raise RuntimeError(
            f"{base} 有 {len(stuck)} 个参数没被填（仍在 meta）：{stuck[:6]}。"
            "这个 transformers 版本的 layer 结构变了，fill_layer 需要跟着改。")


def fill_embed(lm: torch.nn.Module, nv: "nq.NVFP4File", prefix: str,
               dtype: torch.dtype) -> None:
    with torch.no_grad():
        wi = nv.get(f"{prefix}embed_tokens.weight")
        sc = nv.get(f"{prefix}embed_tokens.weight_scale")
        _fill_param(lm.embed_tokens, nq.dequant_int8(wi, sc, dtype))
        del wi, sc


def fill_final_norm(lm: torch.nn.Module, nv: "nq.NVFP4File", prefix: str,
                    dtype: torch.dtype, warn=None) -> str:
    """实化 `language_model.norm`，返回来源标记。

    **NVFP4 文件里没有这个张量** —— t8star 的转出只保留到第 50 层，
    而 H3 取的是 `hidden_states[50]`（第 50 层输出，norm **之前**），
    所以 final norm 对结果没有影响。但 `Qwen3VLModel.forward` 结尾仍会调它，
    参数留在 meta 上会直接 `RuntimeError: Tensor on device cpu is not on the
    expected device meta`。

    所以：① 文件里有就用文件的；② 否则填 1.0（RMSNorm 的自然初始化）。
    填 1.0 不会污染结果，因为调用方取的是 `hidden_states[TEXT_ENCODER_LAYER]`，
    在 norm 之前就捕获了。**如果哪天改成用 `last_hidden_state`，这里必须换成真权重。**
    """
    norm = getattr(lm, "norm", None)
    if norm is None or getattr(norm, "weight", None) is None:
        return "absent"
    key = f"{prefix}norm.weight"
    norm.to_empty(device="cpu")
    if nv.has(key):
        with torch.no_grad():
            norm.weight.data = nv.get(key).to(dtype)
        return "file"
    with torch.no_grad():
        norm.weight.data = torch.ones_like(norm.weight, dtype=dtype)
    if warn:
        warn(f"  NVFP4 无 final norm，填 1.0 占位（只取 hidden_states[{TEXT_ENCODER_LAYER}]，"
             f"在 norm 之前，不影响结果")
    return "ones"


def attach_awq_hooks(lm: torch.nn.Module, nv: "nq.NVFP4File", prefix: str,
                     layers: int, device: str) -> int:
    """给 o_proj / down_proj 挂「输入乘 pre_quant_scale」的 pre-hook。

    这两个层的权重是 `W_bf / s`，输入是 attention 输出 / mlp 中间结果 ——
    没有 norm 可以折，所以缩放放在激活侧。返回挂上的个数。
    """
    all_keys = set(nv.keys)
    n = 0
    for i, layer in enumerate(lm.layers[:layers]):
        for sub in AWQ_KEYS:
            pk = f"{prefix}layers.{i}.{sub}.pre_quant_scale"
            if pk not in all_keys:
                continue
            pqs = nv.get(pk).float().to(device)
            _submodule(layer, sub).register_forward_pre_hook(_make_scale_hook(pqs))
            n += 1
    return n


def _make_scale_hook(pqs: torch.Tensor):
    def _scale(_m, a):
        return (a[0] * pqs.to(a[0].dtype),) + tuple(a[1:])
    return _scale


def encode_token_ids(
    model_root: Path,
    nvfp4_path: str,
    token_ids: list[int],
    mm_token_type_ids: list[list[int]] | None = None,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    verbose: bool = True,
    capture_all: list[torch.Tensor] | None = None,
    vision: dict | None = None,
) -> torch.Tensor:
    """跑一遍编码，返回 `hidden_states[TEXT_ENCODER_LAYER]`，形状 (L, 5120)。

    抽成独立函数是为了能在没有真权重的情况下做等价性验证：
    用同一份「量化后的小模型」，比对「全量加载」与「meta + 逐层实化」
    两条路径的输出是否逐元素相等。这是唯一能证明搬运没弄坏结果的判据。

    `vision` 传入 `{"pixel_values":…, "image_grid_thw":…}` 时走多模态前向
    （首尾帧 / 参考图）：视觉塔会被实化并上卡，语言层仍是逐层搬运。
    **不传时完全不碰视觉塔** —— 纯文生视频不该为它付 1.19 GB。

    `capture_all` 传入一个 list 时，会把每一层的输出依次 append 进去
    （调试用：能定位到是从第几层开始分叉的）。
    """
    log = print if verbose else (lambda *a, **k: None)

    if device.startswith("cuda") and not torch.cuda.is_available():
        log("  CUDA 不可用，退回 CPU（慢，但能跑）")
        device = "cpu"

    nv = nq.NVFP4File(nvfp4_path)
    layers, prefix = detect_layers(nv)
    log(f"NVFP4: {len(nv.keys)} 张量 / {layers} 层 / 前缀 `{prefix}`")
    if layers < TEXT_ENCODER_LAYER:
        raise RuntimeError(
            f"只有 {layers} 层，拿不到第 {TEXT_ENCODER_LAYER} 层输出。"
            f"H3 取的是 hidden_states[{TEXT_ENCODER_LAYER}]，层数不够时语义完全不同。"
        )

    from accelerate import init_empty_weights
    from transformers import Qwen3VLForConditionalGeneration

    cfg = build_config(model_root, layers)
    with init_empty_weights():
        model = Qwen3VLForConditionalGeneration(cfg)
    lm = model.model.language_model
    if len(lm.layers) != layers:
        raise RuntimeError(f"模型建了 {len(lm.layers)} 层，权重是 {layers} 层")

    # ---- embed_tokens（int8 per-row）----
    lm.embed_tokens.to_empty(device="cpu")
    fill_embed(lm, nv, prefix, dtype)
    lm.embed_tokens.to(device)

    # ---- final norm：只是让 forward 能跑完，结果不经过它 ----
    fill_final_norm(lm, nv, prefix, dtype, warn=log)

    # ---- 视觉塔：只有带图时才实化 ----
    if vision:
        visual = getattr(model.model, "visual", None)
        gb = fill_visual(visual, nv, dtype)
        visual.to(device)
        log(f"  视觉塔 {gb:.2f} GB 已上卡（首尾帧 / 参考图）")

    captured: dict[str, torch.Tensor | None] = {"last": None}
    movers = {"peak": 0, "live": 0, "sec": 0.0}
    all_keys = set(nv.keys)

    def make_hooks(idx: int, is_last: bool):
        base = f"{prefix}layers.{idx}."

        def pre(mod, _args):
            t0 = time.time()
            mod.to_empty(device="cpu")
            movers["live"] += 1
            movers["peak"] = max(movers["peak"], movers["live"])
            fill_layer(mod, nv, base, dtype)
            mod.to(device)
            movers["sec"] += time.time() - t0

        def post(mod, _args, out):
            o = out[0] if isinstance(out, (tuple, list)) else out
            if capture_all is not None:
                capture_all.append(o.detach().clone())
            if is_last:
                captured["last"] = o.detach().clone()
            mod.to("meta")
            movers["live"] -= 1

        return pre, post

    for i, layer in enumerate(lm.layers):
        pre, post = make_hooks(i, i == layers - 1)
        layer.register_forward_pre_hook(pre)
        layer.register_forward_hook(post)
    attach_awq_hooks(lm, nv, prefix, layers, device)

    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    if mm_token_type_ids is None:
        mm_token_type_ids = [[0] * len(token_ids)]
    mm = torch.tensor(mm_token_type_ids, dtype=torch.long, device=device)

    t0 = time.time()
    # 多模态前向：视觉张量按上游的规矩分流 —— pixel_values 跟 dtype，
    # image_grid_thw 是整型索引，必须保持原类型（转 bf16 会让视觉塔直接索引失败）。
    vision_kwargs = {}
    if vision:
        for name, value in vision.items():
            vision_kwargs[name] = (
                value.to(device, dtype) if name.startswith("pixel_") else value.to(device)
            )
    with torch.no_grad():
        model.model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            mm_token_type_ids=mm,
            use_cache=False,
            output_hidden_states=False,   # 用 hook 抓最后一层，省 51 份 hidden
            **vision_kwargs,
        )
    log(f"  前向 {time.time() - t0:.0f}s（搬层 {movers['sec']:.0f}s / "
        f"峰值同时实化 {movers['peak']} 层 / RSS {_rss_mb():.0f} MB）")

    if captured["last"] is None:
        raise RuntimeError("没抓到最后一层输出 —— hook 没触发？")
    nv.close()
    # 返回内部计算精度；要不要转 bf16 由调用方定（encode_prompt.py 存的是 bf16，
    # 但这里提前转会让「逐层实化 vs 全量加载」的等价性比对失去精度）。
    return captured["last"][0].to(dtype).cpu()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-root", required=True,
                    help="含 processor/ 与 text_encoder/config.json 的目录")
    ap.add_argument("--nvfp4", required=True, help="NVFP4 单文件 safetensors")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bfloat16")
    # ---- 带图请求：首帧 / 尾帧 / 参考图 ----
    # 与上游 `encode_keyframes.py` 的参数同名，方便 worker 两条路径共用一套拼参数逻辑
    ap.add_argument("--first", help="首帧图路径（i2va / fl2va）")
    ap.add_argument("--last", help="尾帧图路径（l2va / fl2va）")
    ap.add_argument("--refs", nargs="+", metavar="IMAGE",
                    help="参考图，按提示词里的 <Picture i> 顺序（ref2va）")
    ap.add_argument("--ref-size", type=int, default=None,
                    help="参考图短边，默认 "
                         "vdn_keyframes.REFERENCE_SHORT_EDGE")
    ap.add_argument("--vae-root", default=None,
                    help="含 vae/ 的目录（默认取 --model-root 的上一级 / 本身）")
    args = ap.parse_args()

    t_start = time.time()
    model_root = Path(args.model_root)
    dt = getattr(torch, args.dtype)

    import vdn_keyframes as kf

    # 首尾帧与参考图互斥：同时给两个会让 anchors 语义不清，
    # 上游也是 `if bool(refs) == bool(first or last): error`
    has_keyframes = bool(args.first or args.last)
    if bool(args.refs) == has_keyframes:
        ap.error("给 --first/--last，或给 --refs（两者互斥；都不给就是纯文生视频）")

    from transformers import Qwen3VLProcessor
    processor = Qwen3VLProcessor.from_pretrained(str(model_root), subfolder="processor")

    if args.refs:
        from PIL import Image
        anchors = [kf.REFERENCE_ANCHOR] * len(args.refs)
        short_edge = args.ref_size or kf.REFERENCE_SHORT_EDGE
        images = kf.normalize_references(
            [Image.open(p) for p in args.refs], short_edge)
        # 参考图不绑定目标画布：上游固定用 16:9 画布
        height, width = kf.resolve_canvas_size(16, 9)
        print(f"ref2va: 画布 {width}x{height}；参考图 "
              f"{[f'{i.size[0]}x{i.size[1]}' for i in images]}", flush=True)
        prompt = args.prompt
    else:
        from PIL import Image
        pairs = [(a, p) for a, p in (("first", args.first), ("last", args.last)) if p]
        anchors = [a for a, _ in pairs]
        mode = kf.conditioning_mode(anchors)
        # 缺模式说明行就补上 —— 那是模型协议，不是用户的提示词内容
        prompt, added = kf.ensure_instruction(args.prompt, anchors)
        if added:
            print(f"{mode}: 提示词首行没有模式说明行，已按模型协议补上", flush=True)
        images, height, width = kf.put_on_canvas([Image.open(p) for _, p in pairs])
        print(f"{mode}: 画布 {width}x{height}；关键帧 {anchors}", flush=True)

    token_ids, token_tags, vision = kf.build_presentation(processor, prompt, images)
    mm = processor.create_mm_token_type_ids([token_ids])

    embeds = encode_token_ids(model_root, args.nvfp4, token_ids, mm,
                              device=args.device, dtype=dt, vision=vision)
    embeds = embeds.to(torch.bfloat16)

    expected = len(token_ids)
    if embeds.shape[0] != expected:
        raise RuntimeError(
            f"embeds 长度 {embeds.shape[0]} != token 数 {expected} —— "
            "带图请求里视觉块没被正确展开，下游打包布局会错位")

    # ---- VAE：把每张图压成 condition_latents ----
    # 单独一步是因为它需要 vae/ 权重（约 250 MB），和文本编码器不是一份文件。
    vae_root = args.vae_root
    if vae_root is None:
        for cand in (model_root, model_root.parent, model_root.parent / "h3-base"):
            if (Path(cand) / "vae").is_dir():
                vae_root = str(cand)
                break
    if not vae_root:
        raise RuntimeError(
            "找不到 vae/ —— 首尾帧要它把图压成 condition_latents。"
            "用 --vae-root 指向含 vae/ 的目录（通常是 h3-base/）。")
    from diffusers import AutoencoderKLMiniMaxH3
    vae = AutoencoderKLMiniMaxH3.from_pretrained(Path(vae_root) / "vae").to(args.device)
    vae.eval()
    condition_latents = kf.encode_latents(vae, images, args.device)
    del vae
    torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    payload = {
        "prompt": prompt,   # 已按协议补过说明行的那份（缓存与复用以此为准）
        "prompt_embeds": embeds,
        "text_token_tags": torch.tensor(token_tags, dtype=torch.long),
        "keyframe_anchors": anchors,
        "condition_latents": condition_latents,
        "height": height,
        "width": width,
    }
    if args.refs:
        payload["reference_size"] = args.ref_size or kf.REFERENCE_SHORT_EDGE
    torch.save(payload, args.out)

    vision_rows = token_tags.count(kf.VIDEO_TAG)
    print(f"写出 {args.out}: {expected} token（{vision_rows} 行视觉） / "
          f"{len(images)} 张图 {[tuple(c.shape) for c in condition_latents]} / "
          f"anchors {anchors} / 总 {time.time() - t_start:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
