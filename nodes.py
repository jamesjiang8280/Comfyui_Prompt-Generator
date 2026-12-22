"""提示词格式生成器节点。

输入：参考图片（可选）+ 创意文字 + 可编辑的系统提示词模板
输出：一条符合该模板格式的提示词字符串

模型来源：
1. 本地·GGUF 进程内拉起 llama.cpp：节点自己启动 llama-server 跑磁盘上的 *.gguf，
   带 mmproj 的模型可读图（Windows / NVIDIA 默认走这条，不需要 LM Studio 常驻）
2. 本地·MLX 进程内加载：Apple Silicon 上直接加载 MLX 权重
3. 线上/接口：任意 OpenAI 兼容服务，模型清单走 /v1/models 真实拉取
"""

import base64
import io
import os
import re
import time

import numpy as np
from PIL import Image

from . import local_gguf, local_mlx
from .providers import (
    PROVIDERS,
    api_choices,
    chat_completion,
    default_local_model,
    default_model_for,
    default_provider,
    list_models,
    local_choices,
    local_value,
    provider_key,
    provider_label,
    resolve_api_key,
    resolve_base_url,
)
from .templates_loader import CUSTOM_PRESET, find_preset, preset_names

CATEGORY = "Prompt/提示词"

_FENCE_RE = re.compile(r"^\s*```[a-zA-Z]*\s*|\s*```\s*$")
_LABEL_RE = re.compile(
    r"^\s*(?:最终)?(?:提示词|提示语|正向提示词|prompt|output)\s*[:：]\s*", re.IGNORECASE
)


def _log(msg: str) -> None:
    print(f"[PromptFormat] {msg}", flush=True)


def _is_path_like(value: str) -> bool:
    v = (value or "").strip()
    return (
        v.startswith("/")
        or v.startswith("~")
        or v.startswith("./")
        or v.startswith("../")
        or bool(re.match(r"^[A-Za-z]:[\\/]", v))
    )


def _images_to_pil(image, max_side: int = 1024, max_images: int = 1):
    """ComfyUI IMAGE 张量 -> PIL 列表。"""
    if image is None:
        return []
    arr = image.detach().cpu().float().numpy() if hasattr(image, "detach") else np.asarray(image)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.ndim == 3:
        arr = arr[None, ...]
    total = min(int(arr.shape[0]), max(1, int(max_images)))
    out = []
    for i in range(total):
        frame = arr[i]
        if frame.dtype != np.uint8:
            frame = (np.clip(frame, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        if frame.ndim == 3 and frame.shape[-1] == 4:
            frame = frame[:, :, :3]
        elif frame.ndim == 2:
            frame = np.repeat(frame[:, :, None], 3, axis=-1)
        img = Image.fromarray(frame, "RGB")
        if max_side and max(img.size) > int(max_side):
            img = img.copy()
            img.thumbnail((int(max_side), int(max_side)), Image.LANCZOS)
        out.append(img)
    return out


def _pil_to_data_urls(images):
    urls = []
    for img in images:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=92)
        urls.append("data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"))
    return urls


def _clean_output(text: str, one_line: bool = True) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    if text.startswith("```"):
        text = _FENCE_RE.sub("", text).strip()
    prev = None
    while prev != text:
        prev = text
        text = _LABEL_RE.sub("", text).strip()
    pairs = [('"', '"'), ("'", "'"), ("“", "”"), ("「", "」"), ("『", "』"), ("《", "》")]
    for left, right in pairs:
        if len(text) >= 2 and text.startswith(left) and text.endswith(right):
            text = text[len(left) : -len(right)].strip()
    if one_line:
        text = re.sub(r"\s*\n+\s*", " ", text)
        text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _compose_user_text(creative: str, has_image: bool) -> str:
    if creative and has_image:
        return (
            f"创意文字：{creative}\n\n"
            "请先读参考图的视觉信息，再结合上面的创意文字，严格按系统提示的格式要求输出提示词。"
        )
    if creative:
        return f"创意文字：{creative}\n\n请严格按系统提示的格式要求输出提示词。"
    if has_image:
        return "请根据参考图，严格按系统提示的格式要求输出提示词。"
    raise RuntimeError("参考图和创意文字至少要有一样")


class PromptFormatGenerator:
    """图片 + 创意文字 -> 按模板格式化的提示词。"""

    @classmethod
    def INPUT_TYPES(cls):
        locals_ = local_choices()
        apis = api_choices()
        providers = [PROVIDERS[k]["name"] for k in PROVIDERS]
        presets = preset_names()
        return {
            "required": {
                "provider": (
                    providers,
                    {
                        "default": default_provider(),
                        "tooltip": "GGUF/MLX = 节点内直接加载本地权重；线上/接口 = 走 HTTP",
                    },
                ),
                "model_local": (
                    locals_,
                    {
                        "default": default_local_model(locals_),
                        "tooltip": "provider 为本地时使用。[视觉] 可读图，[纯文本] 只能吃创意文字。"
                        "扫 F:\\LLM models 与 PROMPT_GGUF_MODEL_DIRS，刷新节点定义(R)重扫",
                    },
                ),
                "model_api": (
                    apis,
                    {
                        "default": default_model_for("dashscope", apis),
                        "tooltip": "走 HTTP 的 provider 使用。点节点上的「刷新模型清单」可按当前服务重新拉取",
                    },
                ),
                "model_override": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "手填优先生效：本地填 *.gguf 文件路径（或 MLX 目录），接口填模型 id",
                    },
                ),
                "preset": (
                    presets,
                    {"default": presets[0], "tooltip": "选任一内置预设就用它的内置正文，下方模板框会被忽略；只有选「自定义」才读模板框"},
                ),
                "template_text": (
                    "STRING",
                    {"default": "", "multiline": True, "tooltip": "只在 preset 选「自定义」时生效；选内置预设时这里的内容一律忽略"},
                ),
                "creative_text": (
                    "STRING",
                    {"default": "", "multiline": True, "tooltip": "创意文字：画面内容、风格、情绪、要改的地方"},
                ),
                "base_url": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "仅 HTTP 类 provider 需要。留空用默认地址，如 http://127.0.0.1:1234/v1",
                    },
                ),
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "仅 HTTP 类 provider 需要。留空读环境变量，如 DASHSCOPE_API_KEY",
                    },
                ),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
                "max_tokens": (
                    "INT",
                    {
                        "default": 640,
                        "min": 32,
                        "max": 8192,
                        "step": 32,
                        "tooltip": "出词预算。Z-Image 长描述（150–280 词）建议 ≥640；"
                        "思考型模型（Qwen3.5/Gemma4）会自动加预算重跑",
                    },
                ),
                "repetition_penalty": (
                    "FLOAT",
                    {"default": 1.05, "min": 1.0, "max": 1.5, "step": 0.01, "tooltip": "本地生效，1.05 左右比较稳"},
                ),
                "seed": (
                    "INT",
                    {"default": -1, "min": -1, "max": 2**31 - 1, "tooltip": "仅本地生效；-1 为每次随机"},
                ),
                "keep_loaded": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "本地模型跑完是否常驻。9B-Q6 + mmproj 约占 9GB 显存，"
                        "和绘图同时跑容易吃紧，默认关",
                    },
                ),
                "timeout_sec": (
                    "INT",
                    {"default": 180, "min": 10, "max": 900, "step": 10, "tooltip": "仅 HTTP 类 provider 生效"},
                ),
                "image_max_side": (
                    "INT",
                    {"default": 1024, "min": 256, "max": 2048, "step": 64, "tooltip": "送模型前把图片长边缩到这个值"},
                ),
                "max_images": ("INT", {"default": 1, "min": 1, "max": 4, "step": 1, "tooltip": "多图输入时最多送几张"}),
                "one_line": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "把输出压成单行。用内置预设时跟预设走（多镜头序列会自动保留换行），"
                        "只有自定义模板时才由这个开关决定",
                    },
                ),
                "retry": ("INT", {"default": 1, "min": 0, "max": 3, "step": 1, "tooltip": "失败重试次数"}),
                # 新增控件放最后，老工作流的 widgets_values 位置不会错位
                "ctx_size": (
                    "INT",
                    {"default": 8192, "min": 2048, "max": 32768, "step": 1024, "tooltip": "仅 GGUF：llama-server 上下文长度"},
                ),
                "gpu_layers": (
                    "INT",
                    {"default": 99, "min": 0, "max": 200, "step": 1, "tooltip": "仅 GGUF：offload 到显卡的层数，99=全放显卡"},
                ),
                "server_extra_args": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "仅 GGUF：附加给 llama-server 的参数，如 -fa --cache-type-k q8_0",
                    },
                ),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "参考图，可不接；接了就以图为主视觉来源"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "generate"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def generate(
        self,
        provider,
        model_local,
        model_api,
        model_override,
        preset,
        template_text,
        creative_text,
        base_url,
        api_key,
        temperature,
        max_tokens,
        repetition_penalty,
        seed,
        keep_loaded,
        ctx_size,
        gpu_layers,
        server_extra_args,
        timeout_sec,
        image_max_side,
        max_images,
        one_line,
        retry,
        image=None,
    ):
        key = provider_key(provider)
        preset_info = find_preset(preset)
        template_given = (template_text or "").strip()
        # 语义：只有选「自定义」才读模板框，其它预设一律用内置正文，模板框内容直接忽略。
        # 这样老工作流里残留的旧模板、别家预设正文都不会再顶掉当前预设。
        if preset == CUSTOM_PRESET:
            system_text = template_given
            if not system_text:
                raise RuntimeError(
                    "选了「自定义」但模板框是空的：请在 template_text 里填写模板，"
                    "或把 preset 换成任一内置预设（内置预设不看模板框）"
                )
        else:
            system_text = (preset_info.get("system") or "").strip()
            if not system_text:
                raise RuntimeError(f"预设「{preset}」的正文为空，请换一个预设或在 templates.json 里补上")
            if isinstance(preset_info.get("one_line"), bool):
                # 用预设正文时，段落/单行由预设决定（多镜头序列必须保留换行）
                one_line = preset_info["one_line"]
            if template_given:
                _log(
                    f"提示：模板框里的 {len(template_given)} 字已被忽略（只有选「{CUSTOM_PRESET}」时才使用），"
                    f"本次按预设「{preset}」的正文执行"
                )

        override = (model_override or "").strip()
        images = _images_to_pil(image, image_max_side, max_images)
        if not images and "Qwen-Image" in preset:
            _log("⚠ 这套预设是改图用的，但当前没有接图：模型容易写出「图中…」这类指代，建议接上 IMAGE 或换预设")
        user_text = _compose_user_text((creative_text or "").strip(), bool(images))

        kind = PROVIDERS.get(key, {}).get("kind")
        if kind == "gguf":
            cleaned = self._run_gguf(
                override, model_local, system_text, user_text, images,
                temperature, max_tokens, repetition_penalty, seed, keep_loaded,
                ctx_size, gpu_layers, server_extra_args, timeout_sec, retry,
                one_line,
            )
        elif kind == "mlx":
            cleaned = self._run_local(
                key, override, model_local, system_text, user_text, images,
                temperature, max_tokens, repetition_penalty, seed, keep_loaded,
                one_line,
            )
        else:
            cleaned = self._run_api(
                key, override, model_api, system_text, user_text, images,
                base_url, api_key, temperature, max_tokens, timeout_sec, retry,
                one_line,
            )

        if not cleaned:
            raise RuntimeError("模型返回了空内容")
        _log(f"输出（{len(cleaned)} 字符）：{cleaned[:160]}")
        return {"ui": {"text": [cleaned]}, "result": (cleaned,)}

    # ---------- 本地 GGUF（llama.cpp 子进程） ----------

    def _run_gguf(
        self, override, model_local, system_text, user_text, images,
        temperature, max_tokens, repetition_penalty, seed, keep_loaded,
        ctx_size, gpu_layers, server_extra_args, timeout_sec, retry,
        one_line=True,
    ):
        target = override or local_value(model_local)
        if not target or target.startswith("（"):
            raise RuntimeError(
                "没有可用的本地 GGUF 模型：请在下拉框选一个 [视觉]/[纯文本] 项，"
                "或在 model_override 填 *.gguf 的绝对路径"
            )
        info = local_gguf.find_model(target)
        if not info:
            raise RuntimeError(
                f"找不到本地 GGUF 模型：{target}\n"
                "扫描目录为 F:\\LLM models 与 ~/.lmstudio/models，"
                "可用环境变量 PROMPT_GGUF_MODEL_DIRS 追加"
            )
        if images and not info.get("vision"):
            raise RuntimeError(
                f"{info['name']} 所在目录没有 mmproj 视觉投影，读不了图。"
                "请换带「[视觉]」标记的模型，或断开 image 输入。"
            )
        if not local_gguf.find_server_binary():
            raise RuntimeError(
                "未找到 llama-server.exe：设置环境变量 PROMPT_LLAMA_SERVER 指向它，"
                "或把 llama.cpp 发布包解到 C:\\llama.cpp"
            )

        _log(
            f"本地 GGUF 推理 model={info['path']} mmproj={'有' if info['vision'] else '无'} "
            f"images={len(images)} ctx={ctx_size} ngl={gpu_layers} keep_loaded={keep_loaded}"
        )
        last_err = None
        for attempt in range(int(retry) + 1):
            try:
                text, stats = local_gguf.generate(
                    info["path"],
                    system_text,
                    user_text,
                    images=images,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    repeat_penalty=repetition_penalty,
                    seed=None if int(seed) < 0 else int(seed),
                    keep_loaded=keep_loaded,
                    n_gpu_layers=int(gpu_layers),
                    ctx_size=int(ctx_size),
                    extra_args=server_extra_args or "",
                    startup_timeout=max(120, int(timeout_sec) * 2),
                    request_timeout=max(120, int(timeout_sec)),
                )
                _log(
                    f"GGUF 完成 load={stats.get('load_s')}s gen={stats.get('gen_s')}s "
                    f"port={stats.get('port')} usage={stats.get('usage')}"
                )
                return _clean_output(text, one_line=one_line)
            except Exception as e:  # noqa: BLE001
                last_err = e
                _log(f"第 {attempt + 1} 次 GGUF 调用失败：{e}")
                if attempt < int(retry):
                    time.sleep(1.0)
        raise RuntimeError(f"本地 GGUF 提示词生成失败（{info['name']}）：{last_err}")

    # ---------- 本地 MLX ----------

    def _run_local(
        self, key, override, model_local, system_text, user_text, images,
        temperature, max_tokens, repetition_penalty, seed, keep_loaded,
        one_line=True,
    ):
        if not local_mlx.available():
            raise RuntimeError(
                "本地推理不可用：" + (local_mlx.unavailable_reason() or "未知原因")
                + "\n请在本机执行（ComfyUI 的 venv）：pip install mlx mlx-metal mlx-vlm"
            )
        target = override or (model_local if _is_path_like(model_local) or os.path.isdir(str(model_local)) else "")
        if not target:
            raise RuntimeError(
                f"没有可用的本地模型：下拉为 {model_local!r}，请在 model_override 填模型目录绝对路径，"
                "或设置环境变量 PROMPT_MLX_MODEL_DIRS"
            )
        path = local_mlx.resolve_model_path(target)
        if not path:
            raise RuntimeError(f"找不到本地模型目录：{target}")

        _log(f"本地 MLX 推理 model={path} images={len(images)} preset_chars={len(system_text)}")
        t0 = time.time()
        try:
            text, stats = local_mlx.generate(
                path,
                system_text,
                user_text,
                images=images,
                temperature=temperature,
                max_tokens=max_tokens,
                repetition_penalty=repetition_penalty,
                seed=None if int(seed) < 0 else int(seed),
            )
        finally:
            if not keep_loaded:
                local_mlx.unload(path)
        _log(f"本地生成完成 {time.time() - t0:.1f}s peak_mem={stats.get('peak_mem_gb')}GB keep_loaded={keep_loaded}")
        return _clean_output(text, one_line=one_line)

    # ---------- HTTP 类 ----------

    def _run_api(
        self, key, override, model_api, system_text, user_text, images,
        base_url, api_key, temperature, max_tokens, timeout_sec, retry,
        one_line=True,
    ):
        resolved_model = override or (model_api or "").strip()
        resolved_base = resolve_base_url(key, base_url)
        resolved_key = resolve_api_key(key, api_key)
        if not resolved_base:
            raise RuntimeError(f"{provider_label(key)} 需要填写 base_url")

        user_content = [{"type": "text", "text": user_text}]
        for url in _pil_to_data_urls(images):
            user_content.append({"type": "image_url", "image_url": {"url": url}})

        messages = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_content},
        ]
        _log(
            f"HTTP provider={key} model={resolved_model} base={resolved_base} "
            f"images={len(images)} key={'yes' if resolved_key else 'no'}"
        )

        last_err = None
        text = ""
        for attempt in range(int(retry) + 1):
            try:
                text, usage = chat_completion(
                    resolved_base, resolved_key, resolved_model, messages,
                    temperature=temperature, max_tokens=max_tokens, timeout=timeout_sec,
                )
                _log(f"ok usage={usage}")
                break
            except Exception as e:
                last_err = e
                _log(f"第 {attempt + 1} 次调用失败：{e}")
                if attempt < int(retry):
                    time.sleep(1.0)
        if not text:
            hint = PROVIDERS.get(key, {}).get("hint", "")
            raise RuntimeError(
                f"提示词生成失败（{provider_label(key)} / {resolved_model}）：{last_err}"
                + (f"\n提示：{hint}" if hint else "")
            )
        return _clean_output(text, one_line=one_line)


class PromptModelLister:
    """查接口模型清单：把 provider 的 /v1/models 打出来，并写入下拉框缓存。"""

    @classmethod
    def INPUT_TYPES(cls):
        providers = [PROVIDERS[k]["name"] for k in PROVIDERS if PROVIDERS[k].get("kind") == "api"]
        apis = api_choices()
        return {
            "required": {
                "provider": (providers, {"default": providers[0]}),
                "base_url": ("STRING", {"default": "", "multiline": False}),
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "timeout_sec": ("INT", {"default": 15, "min": 3, "max": 120, "step": 1}),
            }
        }

    RETURN_TYPES = ("STRING", "INT", "STRING")
    RETURN_NAMES = ("model_list", "count", "error")
    FUNCTION = "list_available"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def list_available(self, provider, base_url, api_key, timeout_sec):
        key = provider_key(provider)
        ids, err = list_models(key, base_url, api_key, timeout=int(timeout_sec))
        if ids:
            _log(f"{key} 拉到 {len(ids)} 个模型：{', '.join(ids)}")
            return {"ui": {"text": ["\n".join(ids)]}, "result": ("\n".join(ids), len(ids), "")}
        _log(f"{key} 拉取失败：{err}")
        return {"ui": {"text": [err or "拉取失败"]}, "result": ("", 0, err or "未知错误")}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")


class PromptModelUnload:
    """释放本地模型占用：GGUF 关掉 llama-server 子进程，MLX 清权重缓存（跑大模型前接一个）。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "target": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "留空释放全部已加载模型；填模型路径/名字只释放该模型",
                    },
                ),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    FUNCTION = "unload"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def unload(self, target=""):
        target = (target or "").strip()
        gguf_before = local_gguf.loaded_models()
        gguf_stopped = local_gguf.stop(target)
        parts = [f"GGUF 关停 {len(gguf_stopped)} 个 llama-server（原有 {len(gguf_before)} 个）"]
        if local_mlx.available():
            mlx_before = local_mlx.loaded_models()
            local_mlx.unload(target)
            mlx_after = local_mlx.loaded_models()
            parts.append(f"MLX 释放 {len(mlx_before) - len(mlx_after)} 个模型（仍有 {len(mlx_after)} 个）")
        else:
            parts.append("MLX 未安装，跳过")
        msg = "；".join(parts)
        _log(msg)
        return {"ui": {"text": [msg]}, "result": (msg,)}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")


NODE_CLASS_MAPPINGS = {
    "PromptFormatGenerator": PromptFormatGenerator,
    "PromptModelLister": PromptModelLister,
    "PromptModelUnload": PromptModelUnload,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PromptFormatGenerator": "提示词格式生成器 (图片+创意→提示词)",
    "PromptModelLister": "提示词模型清单查询",
    "PromptModelUnload": "释放本地提示词模型",
}
