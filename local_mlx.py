"""本地 MLX 模型：在 ComfyUI 进程内直接加载权重并推理，不依赖 LM Studio / Ollama 常驻。

适配 any MLX 格式的多模态模型目录（LM Studio 下载的 mlx 模型、mlx-community Hub 模型都行）。
依赖：mlx、mlx-metal（macOS 必要）、mlx-vlm。
"""

import os
import shutil
import tempfile
import threading

_MODEL_CACHE = {}
_CACHE_LOCK = threading.Lock()
_LOAD_LOCK = threading.Lock()

# 默认扫描目录：LM Studio 的模型库
DEFAULT_ROOTS = [
    os.path.expanduser("~/.lmstudio/models"),
    os.path.expanduser("~/Models"),
]

SKIP_DIRS = {"node_modules", "__pycache__", "huggingface", ".cache", ".git"}


def available() -> bool:
    """当前环境是否具备本地推理能力。"""
    try:
        import mlx.core  # noqa: F401
        import mlx_vlm  # noqa: F401

        return True
    except Exception:
        return False


def unavailable_reason() -> str:
    try:
        import mlx.core  # noqa: F401
    except Exception as e:
        return f"mlx 未就绪：{e}"
    try:
        import mlx_vlm  # noqa: F401
    except Exception as e:
        return f"mlx-vlm 未就绪：{e}"
    return ""


def scan_roots(extra: str = ""):
    roots = []
    env = os.environ.get("PROMPT_MLX_MODEL_DIRS", "")
    for chunk in env.split(os.pathsep):
        if chunk.strip():
            roots.append(os.path.expanduser(chunk.strip()))
    roots.extend(DEFAULT_ROOTS)
    if extra and extra.strip():
        roots.append(os.path.expanduser(extra.strip()))
    out = []
    for r in roots:
        r = os.path.abspath(r)
        if os.path.isdir(r) and r not in out:
            out.append(r)
    return out


def _looks_like_model(path: str) -> bool:
    if not os.path.isfile(os.path.join(path, "config.json")):
        return False
    try:
        names = os.listdir(path)
    except Exception:
        return False
    return any(n.endswith(".safetensors") for n in names)


def scan_models(extra_root: str = "", max_depth: int = 3):
    """返回本地可用的模型目录绝对路径列表（含 config.json + safetensors）。"""
    found = []
    for root in scan_roots(extra_root):
        base_depth = root.rstrip(os.sep).count(os.sep)
        for dirpath, dirnames, _ in os.walk(root):
            depth = dirpath.rstrip(os.sep).count(os.sep) - base_depth
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
            if depth >= max_depth:
                dirnames[:] = []
            if _looks_like_model(dirpath) and dirpath not in found:
                found.append(dirpath)
    found.sort()
    return found


def resolve_model_path(value: str) -> str:
    """把节点里的下拉值/手填值解析成真实目录。"""
    value = (value or "").strip().strip('"').strip("'")
    if not value:
        return ""
    if os.path.isdir(value):
        return os.path.abspath(value)
    # 允许填 ~ 开头，或只填模型目录名（在扫描结果里模糊匹配）
    expanded = os.path.abspath(os.path.expanduser(value))
    if os.path.isdir(expanded):
        return expanded
    matches = [p for p in scan_models() if os.path.basename(p) == value or value in p]
    if len(matches) == 1:
        return matches[0]
    if matches:
        return matches[0]
    return ""


def load_model(path: str):
    """加载并缓存 (model, processor, config)。同一路径只加载一次。"""
    from mlx_vlm import load
    from mlx_vlm.utils import load_config

    with _CACHE_LOCK:
        cached = _MODEL_CACHE.get(path)
    if cached is not None:
        return cached
    with _LOAD_LOCK:
        with _CACHE_LOCK:
            cached = _MODEL_CACHE.get(path)
        if cached is not None:
            return cached
        model, processor = load(path)
        config = load_config(path)
        entry = (model, processor, config)
        with _CACHE_LOCK:
            _MODEL_CACHE[path] = entry
        return entry


def loaded_models():
    with _CACHE_LOCK:
        return list(_MODEL_CACHE.keys())


def unload(path: str = ""):
    """释放模型缓存与 Metal 显存。"""
    import mlx.core as mx

    with _CACHE_LOCK:
        if path:
            _MODEL_CACHE.pop(path, None)
        else:
            _MODEL_CACHE.clear()
    for fn in (getattr(mx, "clear_cache", None),):
        if callable(fn):
            try:
                fn()
            except Exception:
                pass


def _pil_to_temp_files(images):
    if not images:
        return [], None
    tmpdir = tempfile.mkdtemp(prefix="pf_mlx_")
    paths = []
    for i, im in enumerate(images):
        p = os.path.join(tmpdir, f"ref_{i}.png")
        im.convert("RGB").save(p)
        paths.append(p)
    return paths, tmpdir


def generate(
    model_path,
    system_text,
    user_text,
    images=None,
    temperature=0.7,
    max_tokens=512,
    repetition_penalty=1.05,
    seed=None,
):
    """进程内生成，返回 (文本, 统计信息)。"""
    import mlx.core as mx
    from mlx_vlm import generate as vlm_generate
    from mlx_vlm.prompt_utils import apply_chat_template

    path = resolve_model_path(model_path)
    if not path:
        raise RuntimeError(f"找不到本地模型目录：{model_path!r}")

    images = images or []
    image_paths, tmpdir = _pil_to_temp_files(images)
    try:
        model, processor, config = load_model(path)
        prompt = apply_chat_template(
            processor,
            config,
            [
                {"role": "system", "content": system_text},
                {"role": "user", "content": user_text},
            ],
            num_images=len(image_paths),
        )
        if seed is not None:
            try:
                mx.random.seed(int(seed))
            except Exception:
                pass
        result = vlm_generate(
            model,
            processor,
            prompt,
            image=image_paths or None,
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            repetition_penalty=float(repetition_penalty),
            verbose=False,
        )
        text = result.text if hasattr(result, "text") else str(result)
        stats = {
            "model": path,
            "peak_mem_gb": round(mx.get_peak_memory() / 1024**3, 2),
        }
        return text.strip(), stats
    finally:
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)
