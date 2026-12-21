"""模型提供方适配层。

所有线上/本地服务统一走 OpenAI 兼容协议（/v1/models 取清单、/v1/chat/completions 对话），
厂商差异只体现在默认 base_url、密钥环境变量名和推荐模型清单上。
仅使用 Python 标准库，不引入第三方依赖。
"""

import json
import os
import threading
import urllib.error
import urllib.parse
import urllib.request

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH = os.path.join(PKG_DIR, "models_cache.json")

# 本地回环地址不走系统代理，避免公司代理把 127.0.0.1 也劫持走
_NO_PROXY_HOSTS = ("127.0.0.1", "localhost", "0.0.0.0", "[::1]")

PROVIDERS = {
    "local_gguf": {
        "name": "本地 · GGUF 进程内 llama.cpp",
        "base": "",
        "env": [],
        "models": [],
        "kind": "gguf",
        "hint": "节点内拉起 llama-server 跑磁盘上的 *.gguf（带 mmproj 的模型可读图），不需要 LM Studio 常驻",
    },
    "local_mlx": {
        "name": "本地 · MLX 进程内加载",
        "base": "",
        "env": [],
        "models": [],
        "kind": "mlx",
        "hint": "在 ComfyUI 进程内加载 MLX 权重，不需要常驻 LM Studio/Ollama",
    },
    "local_lmstudio": {
        "name": "本地 · LM Studio 接口",
        "base": "http://127.0.0.1:1234/v1",
        "env": [],
        "models": [],
        "kind": "api",
        "hint": "仅当 LM Studio 开着服务时可用；平时用上面的「MLX 进程内加载」",
    },
    "local_ollama": {
        "name": "本地 · Ollama 接口",
        "base": "http://127.0.0.1:11434/v1",
        "env": [],
        "models": [],
        "kind": "api",
        "hint": "Ollama 服务默认监听 11434，视觉模型需已 ollama pull",
    },
    "openai_compat": {
        "name": "线上 · OpenAI 兼容（自定义）",
        "base": "",
        "env": ["PROMPT_LLM_API_KEY", "OPENAI_API_KEY"],
        "models": ["gpt-4o", "gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini"],
        "kind": "api",
        "hint": "填任意兼容 /v1 的服务地址，例如中转站、vLLM、one-api",
    },
    "dashscope": {
        "name": "线上 · 阿里云百炼 DashScope",
        "base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "env": ["DASHSCOPE_API_KEY"],
        "models": ["qwen-vl-max-latest", "qwen-vl-plus-latest", "qwen3-vl-plus"],
        "kind": "api",
        "hint": "在百炼控制台创建 API-KEY，填到 api_key 或环境变量 DASHSCOPE_API_KEY",
    },
    "zhipu": {
        "name": "线上 · 智谱 BigModel",
        "base": "https://open.bigmodel.cn/api/paas/v4",
        "env": ["ZHIPU_API_KEY", "ZHIPUAI_API_KEY"],
        "models": ["glm-4.5v", "glm-4v-plus", "glm-4v"],
        "kind": "api",
        "hint": "智谱开放平台的 API Key，环境变量 ZHIPU_API_KEY",
    },
    "gemini": {
        "name": "线上 · Google Gemini",
        "base": "https://generativelanguage.googleapis.com/v1beta/openai",
        "env": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
        "models": ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
        "kind": "api",
        "hint": "走 Gemini 的 OpenAI 兼容端点，需要能访问 googleapis.com",
    },
    "siliconflow": {
        "name": "线上 · 硅基流动 SiliconFlow",
        "base": "https://api.siliconflow.cn/v1",
        "env": ["SILICONFLOW_API_KEY"],
        "models": [
            "Qwen/Qwen2.5-VL-72B-Instruct",
            "Qwen/Qwen2.5-VL-32B-Instruct",
        ],
        "kind": "api",
        "hint": "国内直连，视觉模型多，适合做批量出词",
    },
    "openrouter": {
        "name": "线上 · OpenRouter",
        "base": "https://openrouter.ai/api/v1",
        "env": ["OPENROUTER_API_KEY"],
        "models": [
            "google/gemini-2.5-flash",
            "qwen/qwen2.5-vl-72b-instruct",
        ],
        "kind": "api",
        "hint": "模型名带厂商前缀，如 google/gemini-2.5-flash",
    },
}

PROVIDER_KEYS = list(PROVIDERS.keys())
PROVIDER_NAMES = [PROVIDERS[k]["name"] for k in PROVIDER_KEYS]
_NAME_TO_KEY = {PROVIDERS[k]["name"]: k for k in PROVIDER_KEYS}
_KEY_TO_INDEX = {k: i for i, k in enumerate(PROVIDER_KEYS)}

_cache_lock = threading.Lock()


def provider_key(value: str) -> str:
    """接受显示名或内部 key，统一返回内部 key。"""
    value = (value or "").strip()
    if value in PROVIDERS:
        return value
    if value in _NAME_TO_KEY:
        return _NAME_TO_KEY[value]
    # 容错：允许直接用 base_url 之类的误填，回落到本机可用的本地后端
    return provider_key(default_provider())


def provider_label(key: str) -> str:
    return PROVIDERS.get(key, PROVIDERS["local_lmstudio"])["name"]


def resolve_base_url(key: str, override: str = "") -> str:
    override = (override or "").strip().rstrip("/")
    if override:
        # 允许用户只填 http://host:port，自动补 /v1
        if not override.endswith("/v1") and "/v1/" not in override:
            override = override + "/v1"
        return override
    base = PROVIDERS.get(key, {}).get("base", "")
    return base.rstrip("/")


def resolve_api_key(key: str, given: str = "") -> str:
    given = (given or "").strip()
    if given:
        return given
    for env_name in PROVIDERS.get(key, {}).get("env", []):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    return ""


def _load_cache() -> dict:
    try:
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_cache(cache: dict) -> None:
    try:
        tmp = CACHE_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
        os.replace(tmp, CACHE_PATH)
    except Exception:
        pass


def remember_models(key: str, model_ids) -> None:
    """把某 provider 实际拉到的模型 id 记到缓存，下次建节点时直接进下拉框。"""
    if not model_ids:
        return
    with _cache_lock:
        cache = _load_cache()
        bucket = cache.setdefault(key, {})
        bucket["models"] = list(dict.fromkeys(list(model_ids)))
        bucket["updated"] = _now()
        _save_cache(cache)


def cached_models(key: str):
    cache = _load_cache()
    bucket = cache.get(key) or {}
    models = bucket.get("models") or []
    return [m for m in models if isinstance(m, str) and m.strip()]


def _now() -> str:
    import datetime

    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def api_choices():
    """线上/接口类 provider 的模型候选值：历史真实拉取结果 + 静态推荐（去重保序）。"""
    seen = []
    for key in PROVIDER_KEYS:
        if PROVIDERS[key].get("kind") != "api":
            continue
        for m in cached_models(key):
            if m not in seen:
                seen.append(m)
    for key in PROVIDER_KEYS:
        if PROVIDERS[key].get("kind") != "api":
            continue
        for m in PROVIDERS[key]["models"]:
            if m not in seen:
                seen.append(m)
    return seen or ["（暂无清单，点节点上的「刷新模型清单」）"]


def local_choices():
    """本地模型下拉：GGUF（扫磁盘）+ MLX 权重目录（如装了 mlx-vlm）。"""
    out = []
    try:
        from . import local_gguf

        if local_gguf.find_server_binary():
            out.extend(local_gguf.scan_labels())
    except Exception as e:  # noqa: BLE001
        out.append(f"（GGUF 后端不可用：{e}）")
    try:
        from .local_mlx import available as mlx_available, scan_models as mlx_scan

        if mlx_available():
            for p in mlx_scan():
                if p not in out:
                    out.append(p)
    except Exception:
        pass
    if not out:
        out = [
            "（未扫描到本地模型：把 *.gguf 放进 F:\\LLM models，"
            "或用环境变量 PROMPT_GGUF_MODEL_DIRS 指定目录）"
        ]
    return out


def local_value(value: str) -> str:
    """把本地模型下拉值还原成真实路径（去掉 [视觉]/[纯文本] 前缀）。"""
    v = str(value or "").strip()
    try:
        from . import local_gguf

        return local_gguf.strip_label(v)
    except Exception:
        return v


def default_provider() -> str:
    """有 llama-server 优先用 GGUF；macOS 上没 llama.cpp 则回落到 MLX。"""
    try:
        from . import local_gguf

        if local_gguf.find_server_binary():
            return PROVIDERS["local_gguf"]["name"]
    except Exception:
        pass
    try:
        from .local_mlx import available as mlx_available

        if mlx_available():
            return PROVIDERS["local_mlx"]["name"]
    except Exception:
        pass
    return PROVIDERS["local_gguf"]["name"]


def default_local_model(choices):
    for ch in choices:
        low = ch.lower()
        if ch.startswith("[视觉]") and ("qwen3" in low or "qwen" in low):
            return ch
    for ch in choices:
        if ch.startswith("[视觉]"):
            return ch
    for ch in choices:
        low = ch.lower()
        if "qwen3" in low and "vl" in low:
            return ch
    for ch in choices:
        if "vl" in ch.lower():
            return ch
    return choices[0]


def default_model_for(key: str, choices) -> str:
    """给某个 provider 挑一个合理的默认模型：先看该 provider 的历史清单，再挑像视觉模型的。"""
    if not choices:
        return ""
    own = cached_models(key) or PROVIDERS.get(key, {}).get("models", [])
    for m in own:
        if m in choices:
            return m
    keywords = ("vl", "vision", "gemini", "gpt-4o", "glm-4", "qwen")
    for m in choices:
        low = m.lower()
        if any(k in low for k in keywords):
            return m
    return choices[0]


def _opener(url: str):
    host = urllib.parse.urlparse(url).hostname or ""
    if host in _NO_PROXY_HOSTS or host.startswith("127."):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def _request_json(url, payload=None, api_key="", timeout=30, method=None):
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method or ("POST" if data else "GET"))
    try:
        with _opener(url).open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", "replace")[:600]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {e.code} {e.reason} @ {url}\n{body}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"连接失败 @ {url}：{e.reason}") from None
    except TimeoutError:
        raise RuntimeError(f"请求超时（{timeout}s）@ {url}") from None
    try:
        return json.loads(raw)
    except Exception:
        raise RuntimeError(f"返回内容不是 JSON @ {url}\n{raw[:400]}") from None


def list_models(key: str, base_url: str = "", api_key: str = "", timeout: int = 15):
    """调用 /v1/models 拉取清单，返回 (ids, error)。"""
    base = resolve_base_url(key, base_url)
    if not base:
        return [], "未填写 base_url"
    token = resolve_api_key(key, api_key)
    try:
        data = _request_json(base + "/models", api_key=token, timeout=timeout)
    except Exception as e:
        return [], str(e)
    rows = data.get("data") if isinstance(data, dict) else data
    ids = []
    if isinstance(rows, list):
        for row in rows:
            if isinstance(row, dict):
                mid = row.get("id") or row.get("model") or ""
                if mid:
                    ids.append(str(mid))
            elif isinstance(row, str):
                ids.append(row)
    ids = list(dict.fromkeys(ids))
    if ids:
        remember_models(key, ids)
        return ids, ""
    return [], "接口返回成功但没有解析到模型 id"


def chat_completion(base_url, api_key, model, messages, temperature=0.7, max_tokens=512, timeout=180):
    if not base_url:
        raise RuntimeError("base_url 为空：请在节点里填写，或检查 provider 默认地址")
    if not model:
        raise RuntimeError("model 为空：请在下拉框选择，或填写 model_override")
    payload = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": False,
    }
    data = _request_json(base_url.rstrip("/") + "/chat/completions", payload, api_key, timeout)
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"接口未返回 choices：{json.dumps(data, ensure_ascii=False)[:400]}")
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict):
                parts.append(p.get("text") or "")
            elif isinstance(p, str):
                parts.append(p)
        content = "".join(parts)
    text = (content or "").strip()
    usage = data.get("usage") or {}
    return text, usage
