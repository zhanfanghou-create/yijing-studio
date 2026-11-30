"""把「首帧 / 尾帧 / 参考图 + 提示词」变成 prompt 缓存里那部分额外内容。

为什么单独一个文件
==================

`encode_nvfp4.py` 的职责是「怎么在 16 GB 内存里跑完 32B 文本编码器」，
和「一张图该缩到多大、提示词怎么编号」没有关系。混在一起，改画布规则要去读
逐层实化的 hook，改 hook 又要小心别碰画布常量。

这里只放两类东西：

  · **纯逻辑**（不 import torch 也能跑）：`resolve_canvas_size`、
    `put_on_canvas`、`normalize_references`、`build_presentation`、
    `conditioning_mode`；
  · **一段 VAE 编码**：`encode_latents`（唯一需要真权重的地方）。

上游对应实现
------------

`deploy/vdn/src/inference/encode_keyframes.py`（Apache 2.0，见 NOTICE-yj.md）里的
`MiniMaxH3ResizeStep` / `MiniMaxH3FL2VATextEncoderStep` /
`MiniMaxH3Ref2VASetupStep` 三段的复刻。**语义必须逐字对齐** —— 首帧拉伸、
后续帧 cover-crop、`"<Picture i>: " + 视觉块` 的编号方式、每个参考图按自身
长宽比放到短边 —— 这些不是我们的偏好，是模型训练时的呈现方式，错一处
condition_latents 就对不上，出片会「能跑但不像你给的那张图」。

`resolve_canvas_size` 为什么自己写一份
--------------------------------------

diffusers 的 `modular_pipeline.resolve_canvas_size` 会拖进整条 modular pipeline 的
import 链；而规则本身只有十几行。自己写一份，再用闸门
（`agent_scratch/_keyframes_check.py`）逐尺寸比对两边结果 —— 比在编码器子进程里
import 半条 pipeline 划算得多。**改这里必须让那个闸门仍然全绿。**
"""

from __future__ import annotations

from typing import Iterable, Sequence

# ---- 画布常量：与上游 MiniMaxH3Components 的默认值一致 -------------------
CANVAS_MULTIPLE = 32
CANVAS_SHORT_EDGE = 768
CANVAS_MAX_PIXELS = 768 * 1344
MIN_ASPECT_RATIO = 1 / 4
MAX_ASPECT_RATIO = 4

# ---- 词表标记：视觉行在 text_token_tags 里是 0，文字是 1 -------------------
VIDEO_TAG, TEXT_TAG = 0, 1

# ---- VAE 的像素约定：与 deploy/vdn/src/inference/render.py 同名常量一致 ----
# 闸门 `_keyframes_check.py` 会读那个文件核对这三个数，改一处必须改两处。
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)
KEYFRAME_ENCODE_SEED = 42

# 参考图默认短边（上游 `--ref_size` 的默认值；发布版 Ref2VA 配方是 2048）
REFERENCE_SHORT_EDGE = 768

# 参考图在 prompt_cache 里的锚点名，与 `src/inference/utils/prompt_cache.py` 同值
REFERENCE_ANCHOR = "ref"

# anchor 组合 → 条件模式。与 vendored 的 `KEYFRAME_MODES` 同值（闸门比对）
KEYFRAME_MODES = {
    ("first",): "i2va",
    ("last",): "l2va",
    ("first", "last"): "fl2va",
}

# anchor 组合 → (提示词首行必须包含的子串, 首行的完整模板)。
# MiniMax-H3 要求提示词第一行说明这一条属于哪种参考模式；缺了不会崩，
# 但条件强度会弱 —— 所以 `check_instruction` 只告警、不拒绝。
KEYFRAME_INSTRUCTIONS = {
    ("first",): (
        "is fully referenced",
        "For the target video, at 0.00 seconds into the target video, "
        "<Picture 1> (from [Shot 1]) is fully referenced.",
    ),
    ("last",): (
        "How the reference pictures align",
        "How the reference pictures align with the target video \u2014 <Picture 1> "
        "(from [Shot N]) aligns with the S.SS-second mark of the target video.",
    ),
    ("first", "last"): (
        "How the reference pictures align",
        "How the reference pictures align with the target video \u2014 Picture 1 "
        "(from Shot 1) aligns with the 0.00-second mark of the target video; "
        "Picture 2 (from Shot N) aligns with the S.SS-second mark of the "
        "target video.",
    ),
}


def conditioning_mode(anchors: Sequence[str]) -> str:
    """anchors → i2va / l2va / fl2va / ref2va。

    与 `prompt_cache.conditioning_mode` 同语义：全是 `ref` 就是 ref2va，
    否则按 first/last 的组合查表。未知组合直接抛 —— 猜一个模式比报错更糟，
    因为下游 `generate_latents` 会按模式选完全不同的打包布局。
    """
    anchors = tuple(anchors)
    if anchors and all(a == REFERENCE_ANCHOR for a in anchors):
        return "ref2va"
    try:
        return KEYFRAME_MODES[anchors]
    except KeyError:
        raise ValueError(f"不支持的 anchor 组合：{anchors}") from None


def resolve_canvas_size(
    aspect_width: float,
    aspect_height: float,
    canvas_multiple: int = CANVAS_MULTIPLE,
    short_edge: int = CANVAS_SHORT_EDGE,
    max_pixels: int = CANVAS_MAX_PIXELS,
    min_aspect_ratio: float = MIN_ASPECT_RATIO,
    max_aspect_ratio: float = MAX_ASPECT_RATIO,
) -> tuple[int, int]:
    """把长宽比折成 `(height, width)` 画布。**返回顺序是 (H, W)**，别写反。

    规则（与 diffusers 的同名函数逐字一致）：
      1. 短边先取 `short_edge`；
      2. 面积超过 `max_pixels` 时按面积等比缩；
      3. 两轴各自四舍五入到 `canvas_multiple` 的倍数，且不小于一个倍数。

    第 3 步让最终面积可能略高于预算 —— 这是官方行为，不要「修正」它。
    `round()` 是 Python 的银行家舍入（`round(14.5) == 14`），
    与上游用同一个 `round` 才能逐值相同。
    """
    if aspect_width <= 0 or aspect_height <= 0:
        raise ValueError(f"长宽比必须为正，收到 {aspect_width}:{aspect_height}")
    ratio = aspect_width / aspect_height
    if not min_aspect_ratio <= ratio <= max_aspect_ratio:
        raise ValueError(
            f"MiniMax-H3 只支持 1:{1 / min_aspect_ratio:g} 到 {max_aspect_ratio:g}:1，"
            f"收到 {aspect_width}:{aspect_height}（{ratio:g}）"
        )

    if ratio >= 1.0:
        width, height = short_edge * ratio, float(short_edge)
    else:
        width, height = float(short_edge), short_edge / ratio

    area = width * height
    if area > max_pixels:
        scale = (max_pixels / area) ** 0.5
        width, height = width * scale, height * scale

    m = canvas_multiple
    return max(m, round(height / m) * m), max(m, round(width / m) * m)


def put_on_canvas(images: Iterable):
    """首尾帧上画布：画布跟随**第一张**的长宽比；第一张拉伸，后续 cover-crop。

    返回 `(prepared, height, width)`。

    拉伸 vs 裁切是官方的不对称选择，不是笔误：第一张定义构图（拉伸代价小），
    尾帧只是「终点该长什么样」，裁掉边缘比压扁更接近原图观感。
    """
    from PIL import Image

    images = list(images)
    if not images:
        raise ValueError("没有关键帧")
    height, width = resolve_canvas_size(images[0].size[0], images[0].size[1])
    prepared = []
    for index, image in enumerate(images):
        image = image.convert("RGB")
        if image.size == (width, height):
            prepared.append(image)
        elif index == 0:
            prepared.append(image.resize((width, height), Image.Resampling.LANCZOS))
        else:
            scale = max(width / image.size[0], height / image.size[1])
            resized_size = (
                max(width, round(image.size[0] * scale)),
                max(height, round(image.size[1] * scale)),
            )
            left = max(0, (resized_size[0] - width) // 2)
            top = max(0, (resized_size[1] - height) // 2)
            resized = image.resize(resized_size, Image.Resampling.LANCZOS)
            prepared.append(resized.crop((left, top, left + width, top + height)))
    return prepared, height, width


def normalize_references(images: Iterable, short_edge: int = REFERENCE_SHORT_EDGE):
    """参考图各自缩到短边 `short_edge`，保持自身长宽比；不绑定目标画布。

    与首尾帧的规则不同：参考图**不能**统一下画布 —— 它表达的是「用这张脸的
    质感」，压成 16:9 就把构图信息毁了。上游 `MiniMaxH3Ref2VASetupStep` 同样是
    每张图按自己的比例放，再统一进 ref2va 布局。
    """
    from PIL import Image

    prepared = []
    for image in images:
        image = image.convert("RGB")
        width, height = image.size
        if width > MAX_ASPECT_RATIO * height or height > MAX_ASPECT_RATIO * width:
            raise ValueError(
                f"参考图必须落在 1:{MAX_ASPECT_RATIO:g} 到 {MAX_ASPECT_RATIO:g}:1 之间，"
                f"收到 {width}x{height}"
            )
        scale = short_edge / min(width, height)
        target = tuple(
            max(CANVAS_MULTIPLE, round(side * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            for side in (width, height)
        )
        prepared.append(
            image if image.size == target else image.resize(target, Image.Resampling.LANCZOS)
        )
    return prepared


def build_presentation(processor, prompt: str, images: Sequence):
    """拼 token 序列：每张图 `"<Picture i>: " + 视觉块`，然后提示词原文。

    返回 `(token_ids, token_tags, vision_inputs)`。

    `vision_inputs` 就是处理器给出的 `pixel_values` / `image_grid_thw`，
    要原样喂给文本编码器的多模态前向 —— **不要**在这里改形状或精度，
    视觉塔的 patch 展开依赖它们。
    """
    tokenizer = processor.tokenizer
    vision = processor.image_processor(images=list(images), return_tensors="pt")
    image_grid_thw = vision["image_grid_thw"]
    vision_inputs = {
        "pixel_values": vision["pixel_values"],
        "image_grid_thw": image_grid_thw,
    }

    merge_size = processor.image_processor.merge_size ** 2
    v_start = tokenizer.convert_tokens_to_ids("<|vision_start|>")
    v_pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    v_end = tokenizer.convert_tokens_to_ids("<|vision_end|>")

    token_ids: list[int] = []
    token_tags: list[int] = []
    for index in range(len(images)):
        num_image_tokens = int(image_grid_thw[index].prod()) // merge_size
        label_ids = tokenizer(f"<Picture {index + 1}>: ", add_special_tokens=False)["input_ids"]
        vision_ids = [v_start] + [v_pad] * num_image_tokens + [v_end]
        token_ids += label_ids + vision_ids
        token_tags += [TEXT_TAG] * len(label_ids) + [VIDEO_TAG] * len(vision_ids)

    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    token_ids += prompt_ids
    token_tags += [TEXT_TAG] * len(prompt_ids)
    return token_ids, token_tags, vision_inputs


def check_instruction(prompt: str, anchors: Sequence[str]) -> tuple[str, str | None]:
    """检查提示词首行有没有写这一模式的说明行。返回 `(mode, warning)`。

    **只告警不拒绝**：这是子串检查，而提示词是自由文本 —— 拒掉一句写得对但
    措辞不同的提示词，比放过去更糟。警告要带上完整模板，用户才知道怎么改。
    """
    mode = conditioning_mode(anchors)
    marker, template = KEYFRAME_INSTRUCTIONS[tuple(anchors)]
    opening = next((ln for ln in prompt.splitlines() if ln.strip()), "")
    if marker.lower() not in opening.lower():
        return mode, (
            f"{mode} 模式，但提示词首行没有该模式的说明行。MiniMax-H3 期望它是第一行：\n"
            f"    {template}\n按原样编码。"
        )
    return mode, None


def ensure_instruction(prompt: str, anchors: Sequence[str]) -> tuple[str, bool]:
    """缺模式说明行就**补在最前面**。返回 `(prompt, added)`。

    为什么是补而不是只告警：这行不是「用户的提示词内容」，是模型协议的一部分 ——
    MiniMax-H3 训练时每条 fl2va 样本的首行都是这句固定英文。我们的用户写中文提示词，
    永远不会自己补，而缺了它条件强度会明显变弱（模型把它当成普通描述文本，
    而不是「<Picture 1> 对齐到第 0.00 秒」这个指令）。

    补之前用 `check_instruction` 的同一条子串判据，所以已经写了的用户不会被追加两遍。
    """
    _mode, warning = check_instruction(prompt, anchors)
    if warning is None:
        return prompt, False
    _marker, template = KEYFRAME_INSTRUCTIONS[tuple(anchors)]
    return f"{template}\n{prompt}", True


def encode_latents(vae, images: Sequence, device: str = "cuda:0"):
    """VAE 把每张图压成 `condition_latents` 的一项（fp32、已按 latents_mean/std 归一）。

    必须用 diffusers 的 `encode_vae_condition` 而不是自己写 `vae.encode(...).sample()`：
    它额外做了三件「看起来无所谓、实际决定像不像」的事 ——
    ImageNet 归一化、固定种子 42 采样后验、采样结果先 round 到 fp16 再归一化。
    """
    import numpy as np
    import torch
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition

    latents = []
    with torch.no_grad():
        for image in images:
            pixels = (
                torch.from_numpy(np.array(image.convert("RGB")))
                .to(device)
                .permute(2, 0, 1)[None, :, None]
            )
            latents.append(
                encode_vae_condition(vae, pixels, PIXEL_MEAN, PIXEL_STD, KEYFRAME_ENCODE_SEED)
            )
    return latents
