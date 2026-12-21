"""本地 GGUF 后端：由节点按需拉起 llama.cpp 的 llama-server 子进程。

为什么不走 MLX：MLX 只能在 Apple Silicon 上用，本机是 Windows + RTX 5060 Ti + CUDA。
llama.cpp 的 llama-server 自带 mtmd 多模态（`-mm mmproj`），并对外暴露 OpenAI 兼容
`/v1/chat/completions`，图片按 data URL 传即可，因此：

- 文本模型、视觉模型（带 mmproj）都走同一套接口；
- 模型清单直接扫磁盘上的 *.gguf，不依赖 LM Studio 常驻服务；
- 用完即关（keep_loaded=False）时不占显存，配合「释放本地提示词模型」节点腾卡。

模块只依赖标准库（自检入口用 PIL 读图），可脱离 ComfyUI 单独跑：
    python local_gguf.py --scan
    python local_gguf.py --model "[视觉] F:\\LLM models\\xxx\\xxx.gguf" --image ref.png
"""

import atexit
import base64
import json
import os
import re
import shlex
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_EXE = "llama-server.exe" if os.name == "nt" else "llama-server"

# 默认扫描目录：本机 GGUF 模型库 + 常见的 LM Studio 目录
DEFAULT_ROOTS = [
    r"F:\LLM models",
    os.path.expanduser("~/.lmstudio/models"),
    os.path.expanduser("~/Models"),
]

# llama-server 可执行文件的搜索目录（LM Studio 自带的 backend 就在这里）
DEFAULT_SERVER_ROOTS = [
    r"F:\.lmstudio\extensions\backends",
    os.path.expanduser("~/.lmstudio/extensions/backends"),
    r"C:\llama.cpp",
    os.path.expanduser("~/llama.cpp"),
    os.path.join(PKG_DIR, "llama.cpp"),
]

SKIP_DIRS = {"node_modules", "__pycache__", ".git", ".cache", "huggingface"}

_LABEL_VISION = "[视觉] "
_LABEL_TEXT = "[纯文本] "
_LABEL_PREFIXES = ("[视觉]", "[纯文本]", "[vision]", "[text]")
_SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)
_THINK_RE = re.compile(r"<(think|thinking|reasoning)>.*?</\1\s*>", re.IGNORECASE | re.DOTALL)
_THINK_TAIL_RE = re.compile(r"</(think|thinking|reasoning)>\s*", re.IGNORECASE)

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_SERVERS = {}
_LOCK = threading.RLock()
_BIN_CACHE = {"path": ""}


# --------------------------------------------------------------------------- #
# 目录与模型扫描
# --------------------------------------------------------------------------- #


def scan_roots(extra="", env_name="PROMPT_GGUF_MODEL_DIRS"):
    roots = []
    env = os.environ.get(env_name, "")
    for chunk in env.split(os.pathsep):
        if chunk.strip():
            roots.append(os.path.expanduser(chunk.strip()))
    roots.extend(DEFAULT_ROOTS)
    if extra and extra.strip():
        roots.append(os.path.expanduser(extra.strip()))
    out = []
    for r in roots:
        try:
            r = os.path.abspath(r)
        except Exception:
            continue
        if os.path.isdir(r) and r not in out:
            out.append(r)
    return out


def _walk_dirs(root, max_depth):
    base_depth = root.rstrip(os.sep).count(os.sep)
    for dirpath, dirnames, filenames in os.walk(root):
        depth = dirpath.rstrip(os.sep).count(os.sep) - base_depth
        dirnames[:] = [
            d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")
        ]
        if depth >= max_depth:
            dirnames[:] = []
        yield dirpath, dirnames, filenames


def _looks_like_mmproj(name):
    low = name.lower()
    return low.endswith(".gguf") and ("mmproj" in low or "projector" in low)


def _pick_mmproj(filenames, model_name):
    cands = [f for f in filenames if _looks_like_mmproj(f)]
    if not cands:
        return ""

    def score(f):
        low = f.lower()
        return sum(1 for tok in re.split(r"[-_. ]", model_name.lower()) if len(tok) > 2 and tok in low)

    cands.sort(key=lambda f: (-score(f), len(f)))
    return cands[0]


def _is_extra_shard(name):
    m = _SHARD_RE.match(name)
    return bool(m) and m.group("idx") != "00001"


def scan_models(extra_root="", max_depth=4):
    """返回 [{'path','name','mmproj','vision','size_gb'}, ...]。"""
    found = []
    seen = set()
    for root in scan_roots(extra_root):
        for dirpath, _dirnames, filenames in _walk_dirs(root, max_depth):
            models = [
                f
                for f in filenames
                if f.lower().endswith(".gguf")
                and not _looks_like_mmproj(f)
                and not _is_extra_shard(f)
            ]
            for name in models:
                path = os.path.join(dirpath, name)
                key = os.path.normcase(path)
                if key in seen:
                    continue
                seen.add(key)
                mmproj_name = _pick_mmproj(filenames, name)
                try:
                    size_gb = round(os.path.getsize(path) / 1024**3, 2)
                except OSError:
                    size_gb = 0.0
                found.append(
                    {
                        "path": path,
                        "name": name,
                        "dir": dirpath,
                        "mmproj": os.path.join(dirpath, mmproj_name) if mmproj_name else "",
                        "vision": bool(mmproj_name),
                        "size_gb": size_gb,
                    }
                )
    found.sort(key=lambda e: (not e["vision"], e["path"].lower()))
    return found


def label_of(entry):
    return (_LABEL_VISION if entry.get("vision") else _LABEL_TEXT) + entry["path"]


def scan_labels(extra_root=""):
    return [label_of(e) for e in scan_models(extra_root)]


def strip_label(value):
    """去掉下拉项里的 [视觉]/[纯文本] 前缀与引号。"""
    s = str(value or "").strip().strip('"').strip("'")
    for p in _LABEL_PREFIXES:
        if s.lower().startswith(p.lower()):
            s = s[len(p):].strip()
            break
    return s


def find_model(value, extra_root=""):
    """把下拉值 / 手填路径解析成模型信息字典，找不到返回 None。"""
    target = strip_label(value)
    if not target:
        return None
    if os.path.isfile(target):
        target = os.path.abspath(target)
    else:
        low = target.lower()
        for entry in scan_models(extra_root):
            if entry["path"].lower() == low or entry["name"].lower() == low:
                return entry
        hits = [e for e in scan_models(extra_root) if low in e["path"].lower()]
        if len(hits) == 1:
            return hits[0]
        return None

    directory = os.path.dirname(target)
    try:
        filenames = os.listdir(directory)
    except OSError:
        filenames = []
    mmproj_name = _pick_mmproj(filenames, os.path.basename(target))
    try:
        size_gb = round(os.path.getsize(target) / 1024**3, 2)
    except OSError:
        size_gb = 0.0
    return {
        "path": target,
        "name": os.path.basename(target),
        "dir": directory,
        "mmproj": os.path.join(directory, mmproj_name) if mmproj_name else "",
        "vision": bool(mmproj_name),
        "size_gb": size_gb,
    }


# --------------------------------------------------------------------------- #
# llama-server 可执行文件定位
# --------------------------------------------------------------------------- #


def _version_tuple(path):
    m = re.search(r"-(\d+)\.(\d+)\.(\d+)", path)
    if not m:
        return (0, 0, 0)
    return tuple(int(x) for x in m.groups())


def _server_rank(path):
    low = path.lower()
    if "cuda" in low:
        accel = 2
    elif "vulkan" in low:
        accel = 1
    else:
        accel = 0
    return (accel, _version_tuple(path))


def find_server_binary(force=False):
    """定位 llama-server。优先级：环境变量 > LM Studio backend（CUDA/版本最高）> PATH。"""
    with _LOCK:
        cached = _BIN_CACHE.get("path")
    if cached and not force and os.path.isfile(cached):
        return cached

    env = os.environ.get("PROMPT_LLAMA_SERVER", "").strip()
    if env:
        p = os.path.expanduser(env)
        if os.path.isdir(p):
            p = os.path.join(p, SERVER_EXE)
        if os.path.isfile(p):
            _BIN_CACHE["path"] = p
            return p

    cands = []
    for root in DEFAULT_SERVER_ROOTS:
        if not os.path.isdir(root):
            continue
        for dirpath, _dirnames, filenames in _walk_dirs(root, 3):
            if SERVER_EXE in filenames:
                cands.append(os.path.join(dirpath, SERVER_EXE))

    if cands:
        cands.sort(key=_server_rank, reverse=True)
        _BIN_CACHE["path"] = cands[0]
        return cands[0]

    import shutil

    which = shutil.which(SERVER_EXE) or shutil.which("llama-server")
    _BIN_CACHE["path"] = which or ""
    return which or ""


# --------------------------------------------------------------------------- #
# 子进程管理
# --------------------------------------------------------------------------- #


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServerHandle:
    def __init__(self, key, cmd, port):
        self.key = key
        self.cmd = cmd
        self.port = port
        self.proc = None
        self.log_path = os.path.join(tempfile.gettempdir(), f"prompt_format_llama_{port}.log")
        self._log_fh = None
        self.load_seconds = 0.0

    @property
    def base(self):
        return f"http://127.0.0.1:{self.port}/v1"

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self):
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        self._log_fh = open(self.log_path, "w", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(
            self.cmd,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            cwd=os.path.dirname(self.cmd[0]),
            creationflags=flags,
        )

    def tail_log(self, limit=1600):
        try:
            if self._log_fh:
                self._log_fh.flush()
            with open(self.log_path, "r", encoding="utf-8", errors="replace") as f:
                return f.read()[-limit:]
        except Exception:
            return ""

    def wait_ready(self, timeout=300):
        t0 = time.time()
        url = f"http://127.0.0.1:{self.port}/health"
        while time.time() - t0 < timeout:
            if not self.alive():
                raise RuntimeError(
                    f"llama-server 启动后退出（exit={self.proc.returncode}）\n{self.tail_log()}"
                )
            try:
                with _NO_PROXY_OPENER.open(url, timeout=3) as resp:
                    data = json.loads(resp.read().decode("utf-8", "replace") or "{}")
                if str(data.get("status", "")).lower() == "ok":
                    self.load_seconds = round(time.time() - t0, 1)
                    return True
            except Exception:
                pass
            time.sleep(0.4)
        raise RuntimeError(f"llama-server 在 {timeout}s 内没有就绪\n{self.tail_log()}")

    def stop(self):
        try:
            if self.alive():
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=10)
                except Exception:
                    self.proc.kill()
                    self.proc.wait(timeout=10)
        except Exception:
            pass
        finally:
            try:
                if self._log_fh:
                    self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None


def ensure_server(
    model_path,
    mmproj="",
    n_gpu_layers=99,
    ctx_size=4096,
    threads=0,
    extra_args="",
    reasoning="off",
    startup_timeout=300,
):
    """同一组参数只拉起一个 llama-server，重复调用直接复用。"""
    extra = (extra_args or "").strip()
    try:
        extra_tokens = shlex.split(extra, posix=True) if extra else []
    except Exception as e:
        raise RuntimeError(f"server_extra_args 解析失败：{e}") from None
    # 用户在 extra_args 里自己写了思考开关就以用户为准，避免同一参数传两次
    if any(t in ("-rea", "--reasoning") for t in extra_tokens):
        reasoning = ""
    reasoning = str(reasoning or "")

    key = (
        os.path.abspath(model_path),
        os.path.abspath(mmproj) if mmproj else "",
        int(n_gpu_layers),
        int(ctx_size),
        int(threads),
        extra,
        reasoning,
    )
    with _LOCK:
        handle = _SERVERS.get(key)
        if handle and handle.alive():
            return handle
        _SERVERS.pop(key, None)

    exe = find_server_binary()
    if not exe:
        raise RuntimeError(
            "未找到 llama-server：请安装 llama.cpp 发布包，或用环境变量 PROMPT_LLAMA_SERVER "
            "指向 llama-server.exe（LM Studio 的 backend 目录也可）"
        )

    port = _free_port()
    cmd = [
        exe,
        "-m", os.path.abspath(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", str(int(n_gpu_layers)),
        "-c", str(int(ctx_size)),
        "--jinja",
        "--no-warmup",
        "-np", "1",
    ]
    if reasoning:
        cmd += ["-rea", reasoning]
    if mmproj:
        cmd += ["-mm", os.path.abspath(mmproj)]
    if int(threads) > 0:
        cmd += ["-t", str(int(threads))]
    if extra_tokens:
        cmd += extra_tokens

    handle = ServerHandle(key, cmd, port)
    handle.start()
    try:
        handle.wait_ready(startup_timeout)
    except Exception:
        handle.stop()
        raise
    with _LOCK:
        _SERVERS[key] = handle
    return handle


def stop_server(handle):
    with _LOCK:
        if _SERVERS.get(handle.key) is handle:
            _SERVERS.pop(handle.key, None)
    handle.stop()


def stop(target=""):
    """target 留空停全部；填模型路径只停该模型。返回停止前的加载清单。"""
    target = strip_label(target).lower()
    with _LOCK:
        handles = list(_SERVERS.items())
    stopped = []
    for key, handle in handles:
        if target and target not in key[0].lower():
            continue
        stop_server(handle)
        stopped.append(key[0])
    return stopped


def loaded_models():
    with _LOCK:
        items = list(_SERVERS.items())
    out = []
    for key, handle in items:
        if handle.alive():
            out.append({"model": key[0], "mmproj": key[1], "port": handle.port})
    return out


atexit.register(lambda: stop(""))


# --------------------------------------------------------------------------- #
# 推理
# --------------------------------------------------------------------------- #


def _pil_to_data_url(img, quality=92):
    import io

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _post_json(url, payload, timeout):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", "replace")[:800]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {e.code} {e.reason} @ {url}\n{body}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"连接失败 @ {url}：{e.reason}") from None
    except TimeoutError:
        raise RuntimeError(f"请求超时（{timeout}s）@ {url}") from None


def strip_reasoning(text):
    """把 Qwen3 系列的 思考 段剥掉，只留正文。"""
    text = _THINK_RE.sub("", text or "")
    text = _THINK_TAIL_RE.sub("", text)
    return text.strip()


def _message_text(msg):
    content = msg.get("content")
    if isinstance(content, list):
        content = "".join(
            (p.get("text") or "") if isinstance(p, dict) else str(p) for p in content
        )
    return content or ""


def chat(
    handle,
    messages,
    temperature=0.7,
    max_tokens=512,
    seed=None,
    repeat_penalty=None,
    timeout=900,
    max_budget=4096,
    auto_budget=True,
):
    """一次对话。思考型模型（Qwen3.5 这类模板里写死 <think> 的）会自动加预算重跑。"""
    url = handle.base + "/chat/completions"
    budget = max(32, int(max_tokens))
    usage = {}
    text = ""
    reasoning = ""

    for attempt in range(3):
        payload = {
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": budget,
            "stream": False,
        }
        if seed is not None and int(seed) >= 0:
            payload["seed"] = int(seed)
        if repeat_penalty is not None and float(repeat_penalty) > 0:
            payload["repeat_penalty"] = float(repeat_penalty)
        try:
            data = _post_json(url, payload, timeout)
        except RuntimeError as e:
            # 少数老版本 llama-server 不认 repeat_penalty 时退化重试
            if "HTTP 400" not in str(e) or "repeat_penalty" not in payload:
                raise
            payload.pop("repeat_penalty", None)
            data = _post_json(url, payload, timeout)

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"接口未返回 choices：{json.dumps(data, ensure_ascii=False)[:400]}")
        choice = choices[0]
        msg = choice.get("message") or {}
        usage = data.get("usage") or {}
        text = strip_reasoning(_message_text(msg))
        reasoning = strip_reasoning(msg.get("reasoning_content") or "")
        if text:
            return text, usage

        finish = str(choice.get("finish_reason") or "")
        if auto_budget and finish == "length" and reasoning and budget < int(max_budget):
            budget = min(int(max_budget), max(budget * 3, budget + 512))
            print(
                f"[PromptFormat] 模型在思考，正文还没出来，预算提到 {budget} 重跑（第 {attempt + 1} 次）",
                flush=True,
            )
            continue
        break

    if reasoning:
        print(
            "[PromptFormat] 警告：模型只输出了思考内容、正文为空。已回退使用思考内容；"
            "把这个模型的 max_tokens 调大通常就能出正文",
            flush=True,
        )
        return reasoning, usage
    return "", usage


def generate(
    model_path,
    system_text,
    user_text,
    images=None,
    temperature=0.7,
    max_tokens=512,
    repeat_penalty=1.05,
    seed=None,
    keep_loaded=False,
    n_gpu_layers=99,
    ctx_size=4096,
    threads=0,
    extra_args="",
    reasoning="off",
    startup_timeout=300,
    request_timeout=900,
):
    """返回 (文本, 统计信息)。"""
    info = find_model(model_path)
    if not info:
        raise RuntimeError(f"找不到本地 GGUF 模型：{model_path!r}")

    images = images or []
    if images and not info.get("mmproj"):
        raise RuntimeError(
            f"模型 {info['name']} 没有配套的 mmproj 视觉投影，读不了图。"
            "请换带「[视觉]」标记的模型，或断开 image 输入。"
        )

    handle = ensure_server(
        info["path"],
        mmproj=info.get("mmproj", ""),
        n_gpu_layers=n_gpu_layers,
        ctx_size=ctx_size,
        threads=threads,
        extra_args=extra_args,
        reasoning=reasoning,
        startup_timeout=startup_timeout,
    )

    user_content = [{"type": "text", "text": user_text}]
    for img in images:
        user_content.append({"type": "image_url", "image_url": {"url": _pil_to_data_url(img)}})

    messages = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_content},
    ]

    t0 = time.time()
    try:
        text, usage = chat(
            handle,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            repeat_penalty=repeat_penalty,
            timeout=request_timeout,
        )
    finally:
        if not keep_loaded:
            stop_server(handle)

    stats = {
        "model": info["path"],
        "mmproj": info.get("mmproj", ""),
        "port": handle.port,
        "load_s": handle.load_seconds,
        "gen_s": round(time.time() - t0, 1),
        "usage": usage,
    }
    return text, stats


# --------------------------------------------------------------------------- #
# 自检入口（不依赖 ComfyUI）
# --------------------------------------------------------------------------- #


def _main():
    import argparse

    ap = argparse.ArgumentParser(description="local_gguf 自检：扫模型 / 跑一次推理")
    ap.add_argument("--scan", action="store_true", help="打印扫到的 GGUF 模型与 llama-server 路径")
    ap.add_argument("--model", default="", help="模型路径或下拉标签")
    ap.add_argument("--image", default="", help="参考图路径（可留空跑纯文本）")
    ap.add_argument("--prompt", default="用一句话描述这张图的主体、构图和色调。")
    ap.add_argument("--system", default="你是一名资深 AI 绘画提示词工程师，只输出提示词正文。")
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--gpu-layers", type=int, default=99)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--keep", action="store_true", help="跑完不关服务")
    args = ap.parse_args()

    print("llama-server:", find_server_binary() or "（未找到）")
    entries = scan_models()
    print(f"扫到 {len(entries)} 个 GGUF 模型：")
    for e in entries:
        print(f"  {label_of(e)}  ({e['size_gb']}GB, mmproj={'有' if e['vision'] else '无'})")

    if not args.model:
        return

    images = []
    if args.image:
        from PIL import Image

        img = Image.open(args.image).convert("RGB")
        img.thumbnail((1024, 1024))
        images.append(img)

    text, stats = generate(
        args.model,
        args.system,
        args.prompt,
        images=images,
        max_tokens=args.max_tokens,
        keep_loaded=args.keep,
        n_gpu_layers=args.gpu_layers,
        ctx_size=args.ctx,
    )
    print("--- 统计 ---")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("--- 输出 ---")
    print(text)


if __name__ == "__main__":
    _main()
