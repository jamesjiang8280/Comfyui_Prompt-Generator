"""预设模板加载。模板数据放在 web/templates.json，前后端共用同一份，避免两处漂移。"""

import json
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_PATH = os.path.join(PKG_DIR, "web", "templates.json")

_FALLBACK = [
    {
        "name": "通用 · 英文自然语言",
        "one_line": True,
        "system": "你是一名资深 AI 绘画提示词工程师。根据参考图片与创意文字，输出一条可直接用于文生图模型的英文提示词。只输出提示词正文，不要解释、不要引号、不要 Markdown。",
    },
    {"name": "自定义 · 用下方模板框", "one_line": False, "system": ""},
]

CUSTOM_PRESET = "自定义 · 用下方模板框"


def load_presets():
    """返回 [{'name':..., 'system':..., 'one_line':bool}, ...]，失败时回落到内置最小集合。"""
    try:
        with open(TEMPLATES_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        items = data.get("presets") if isinstance(data, dict) else data
        out = []
        for item in items or []:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            out.append(
                {
                    "name": str(item["name"]),
                    "system": str(item.get("system") or ""),
                    "one_line": bool(item.get("one_line", True)),
                    "note": str(item.get("note") or ""),
                }
            )
        return out or _FALLBACK
    except Exception:
        return _FALLBACK


def preset_names():
    return [p["name"] for p in load_presets()]


def find_preset(name):
    presets = load_presets()
    for p in presets:
        if p["name"] == name:
            return p
    return presets[0]
