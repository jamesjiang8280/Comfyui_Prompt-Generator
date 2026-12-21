"""ComfyUI 提示词格式生成器。

图片 + 创意文字 -> 按自定义系统模板格式化的提示词。
模型支持本地 GGUF（llama.cpp 子进程）、本地 MLX（Apple Silicon）、
本地 LM Studio / Ollama 接口与线上 OpenAI 兼容服务。
"""

import os

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]


def _register_routes():
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return
    from . import local_gguf, local_mlx
    from .providers import list_models, provider_label

    routes = PromptServer.instance.routes

    @routes.get("/prompt_format/models")
    async def prompt_format_models(request):
        q = request.rel_url.query
        provider = q.get("provider", "local_lmstudio")
        ids, err = list_models(
            provider,
            base_url=q.get("base_url", ""),
            api_key=q.get("api_key", ""),
            timeout=int(q.get("timeout", "12") or 12),
        )
        return web.json_response(
            {
                "provider": provider,
                "provider_label": provider_label(provider),
                "models": ids,
                "count": len(ids),
                "error": err,
            }
        )

    @routes.get("/prompt_format/local_models")
    async def prompt_format_local_models(request):
        """kind=gguf|mlx|all（默认 all）返回对应本地模型清单。"""
        q = request.rel_url.query
        kind = (q.get("kind") or "all").strip().lower()
        extra = q.get("roots", "")

        gguf_models, gguf_err = [], ""
        mlx_models, mlx_err = [], ""

        if kind in ("gguf", "all"):
            try:
                if local_gguf.find_server_binary():
                    gguf_models = local_gguf.scan_labels(extra)
                else:
                    gguf_err = "未找到 llama-server.exe（可设环境变量 PROMPT_LLAMA_SERVER）"
            except Exception as e:  # noqa: BLE001
                gguf_err = f"GGUF 扫描失败：{e}"

        if kind in ("mlx", "all"):
            if local_mlx.available():
                try:
                    mlx_models = local_mlx.scan_models(extra)
                except Exception as e:  # noqa: BLE001
                    mlx_err = f"MLX 扫描失败：{e}"
            else:
                mlx_err = local_mlx.unavailable_reason()

        if kind == "gguf":
            models, error = gguf_models, gguf_err
        elif kind == "mlx":
            models, error = mlx_models, mlx_err
        else:
            models = gguf_models + [p for p in mlx_models if p not in gguf_models]
            error = "；".join([e for e in (gguf_err, mlx_err) if e and not models])

        return web.json_response(
            {
                "kind": kind,
                "models": models,
                "gguf": gguf_models,
                "mlx": mlx_models,
                "count": len(models),
                "servers": local_gguf.loaded_models(),
                "error": error,
            }
        )

    @routes.post("/prompt_format/stop_local")
    async def prompt_format_stop_local(request):
        stopped = local_gguf.stop("")
        return web.json_response({"stopped": stopped, "count": len(stopped)})


_register_routes()
