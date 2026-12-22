import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const EXT_NAME = "PromptFormat.Generator";
const CUSTOM_PRESET = "自定义 · 用下方模板框";

let presetsMap = null;
let presetsPromise = null;

function loadPresets() {
  if (!presetsPromise) {
    presetsPromise = fetch(new URL("./templates.json", import.meta.url))
      .then((r) => r.json())
      .then((data) => {
        presetsMap = new Map();
        (data.presets || []).forEach((p) => presetsMap.set(p.name, p));
        return presetsMap;
      })
      .catch((err) => {
        console.warn("[PromptFormat] 预设加载失败，节点仍可使用 Python 侧的模板逻辑", err);
        presetsMap = new Map();
        return presetsMap;
      });
  }
  return presetsPromise;
}

function findWidget(node, name) {
  return (node.widgets || []).find((w) => w.name === name);
}

function setTextWidget(node, name, value) {
  const w = findWidget(node, name);
  if (!w) return false;
  w.value = value;
  if (w.inputEl) w.inputEl.value = value;
  node.setDirtyCanvas?.(true, true);
  return true;
}

function setComboValues(node, name, values) {
  const w = findWidget(node, name);
  if (!w || !values || !values.length) return false;
  w.options = w.options || {};
  w.options.values = values;
  if (!values.includes(w.value)) w.value = values[0];
  node.setDirtyCanvas?.(true, true);
  return true;
}

function setBoolWidget(node, name, value) {
  const w = findWidget(node, name);
  if (!w) return false;
  w.value = !!value;
  node.setDirtyCanvas?.(true, true);
  return true;
}

function applyPreset(node, presetName) {
  if (!presetsMap || !presetName) return;
  // 只有「自定义」才读模板框，内置预设一律用自带正文，这里不再往模板框里写字
  if (presetName === CUSTOM_PRESET) {
    console.log("[PromptFormat] 已切到「自定义」，本次使用模板框里的内容");
    return;
  }
  const preset = presetsMap.get(presetName);
  if (!preset) return;
  // 多镜头序列这类预设需要保留换行，跟着预设同步 one_line
  if (typeof preset.one_line === "boolean") setBoolWidget(node, "one_line", preset.one_line);
  const tpl = findWidget(node, "template_text");
  if (tpl && String(tpl.value || "").trim()) {
    console.log(`[PromptFormat] 「${presetName}」是内置预设，模板框里的内容本次会被忽略`);
  }
}

function providerKind(node) {
  const w = findWidget(node, "provider");
  const label = String(w?.value || "");
  if (label.includes("GGUF")) return "gguf";
  if (label.includes("MLX")) return "mlx";
  return "api";
}

async function refreshActiveModels(node, silent = false) {
  const kind = providerKind(node);
  if (kind === "gguf" || kind === "mlx") {
    try {
      const resp = await api.fetchApi(`/prompt_format/local_models?kind=${kind}`);
      const data = await resp.json();
      const models = data.models || [];
      if (models.length) {
        setComboValues(node, "model_local", models);
      } else if (!silent) {
        console.warn(
          "[PromptFormat] 未扫描到本地模型：",
          data.error || "把 *.gguf 放进 F:\\LLM models，或用环境变量 PROMPT_GGUF_MODEL_DIRS 指定目录"
        );
      }
    } catch (err) {
      if (!silent) console.warn("[PromptFormat] 扫描本地模型失败", err);
    }
    return;
  }

  const providerWidget = findWidget(node, "provider");
  const baseWidget = findWidget(node, "base_url");
  const keyWidget = findWidget(node, "api_key");
  const params = new URLSearchParams();
  params.set("provider", String(providerWidget?.value || ""));
  if (baseWidget?.value) params.set("base_url", String(baseWidget.value));
  if (keyWidget?.value) params.set("api_key", String(keyWidget.value));
  try {
    const resp = await api.fetchApi(`/prompt_format/models?${params.toString()}`);
    const data = await resp.json();
    if ((data.models || []).length) {
      setComboValues(node, "model_api", data.models);
    } else if (!silent) {
      console.warn("[PromptFormat] 未取到模型清单：", data.error || "未知错误");
    }
  } catch (err) {
    if (!silent) console.warn("[PromptFormat] 拉取模型清单失败", err);
  }
}

function setupNode(node) {
  const presetWidget = findWidget(node, "preset");
  if (presetWidget) {
    const original = presetWidget.callback;
    presetWidget.callback = function (value) {
      const result = original?.apply(this, arguments);
      applyPreset(node, value);
      return result;
    };
  }

  const providerWidget = findWidget(node, "provider");
  if (providerWidget) {
    const original = providerWidget.callback;
    providerWidget.callback = function () {
      const result = original?.apply(this, arguments);
      refreshActiveModels(node, true);
      return result;
    };
  }

  node.addWidget("button", "刷新模型清单", null, () => refreshActiveModels(node, false));
  // 模板框只在「自定义」下有用，切换预设后残留的旧文本可能让人误以为在生效，给个一键清空
  node.addWidget("button", "清空模板框", null, () => {
    setTextWidget(node, "template_text", "");
    console.log("[PromptFormat] 模板框已清空");
  });

  loadPresets().then(() => {
    // 预设表加载完再同步一次 one_line，避免老工作流沿用到不匹配的换行设置
    applyPreset(node, findWidget(node, "preset")?.value);
  });
}

app.registerExtension({
  name: EXT_NAME,
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "PromptFormatGenerator") return;
    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = onNodeCreated?.apply(this, arguments);
      setupNode(this);
      return result;
    };
  },
});
