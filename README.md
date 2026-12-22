# ComfyUI 提示词格式生成器

把「参考图片 + 创意文字」丢进去，按你定义的系统模板，产出一条格式统一的提示词。

模型三条路：

- **本地 · GGUF（默认，Windows / NVIDIA）**：节点自己拉起 llama.cpp 的 `llama-server` 子进程，直接跑磁盘上的 `*.gguf`。
  带 `mmproj` 的模型可读图，**不需要 LM Studio 常驻服务**，跑完即关不占显存。
- **本地 · MLX（Apple Silicon）**：进程内加载 MLX 权重。
- **线上 / 接口**：任意 OpenAI 兼容服务（百炼、智谱、Gemini、硅基流动、OpenRouter、自建中转），模型清单从 `/v1/models` 真实拉取。

零额外 Python 依赖：GGUF 走后端子进程 + 标准库 HTTP，线上走标准库 urllib。

---

## 一、安装

### 1. 节点位置

```
F:\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI\custom_nodes\Comfyui_Prompt-Generator
```

改代码直接改这个目录，**重启 ComfyUI** 生效（新增/改动 custom_nodes 必须重启后端）。

### 2. `llama-server` 从哪来（GGUF 后端必查）

节点按下面顺序找 `llama-server.exe`，找到哪个用哪个：

1. 环境变量 `PROMPT_LLAMA_SERVER` 指向的文件或目录；
2. `F:\.lmstudio\extensions\backends\...`（LM Studio 自带的 llama.cpp backend，本机已有）；
3. `C:\llama.cpp`、`~/llama.cpp`、本节点目录下的 `llama.cpp`；
4. 系统 `PATH`。

自动挑选规则：**CUDA 版优先，同类型取版本号最高**。本机实测选中：

```
F:\.lmstudio\extensions\backends\llama.cpp-win-x86_64-nvidia-cuda12-avx2-2.86.1\llama-server.exe
```

不需要启动 LM Studio，也不需要 `pip install llama-cpp-python`（进程内绑定对视觉模型支持不如 llama-server 稳）。

### 3. 本地模型放哪

默认扫描 `F:\LLM models`、`~/.lmstudio/models`、`~/Models`，深度 4 层；要看别的目录用环境变量（`;` 分隔）：

```
setx PROMPT_GGUF_MODEL_DIRS "G:\models;F:\LLM models"
```

判定规则：

- 任意 `*.gguf` 视作模型（`mmproj*` / `*projector*` 除外，分片只取 `-00001-of-xxxxx`）；
- 同目录里存在 `mmproj*.gguf` 即视为**视觉模型**，下拉里带 `[视觉]` 前缀，可以直接接 `image`；
- 没有 mmproj 的标 `[纯文本]`，只吃创意文字。

本机现有三个都是视觉模型：

| 模型 | 大小 | 备注 |
| --- | --- | --- |
| Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q6_K | 6.85 GB | 默认选中，出词快 |
| gemma-4-E4B-it-Q4_K_M | 4.97 GB | 4B，最省显存 |
| Qwen3.5-9B（Claude-4.6-Opus 蒸馏）Q4_K_M | 5.24 GB | 模板里写死思考，自动加预算 |

---

## 二、三个节点

| 节点 | 用途 |
| --- | --- |
| 提示词格式生成器 (图片+创意→提示词) | 主节点，输出一条 `STRING` 提示词，可直接接 CLIP Text Encode |
| 提示词模型清单查询 | 打某个服务 `/v1/models` 的真实清单，顺带写进下拉框缓存 |
| 释放本地提示词模型 | 关掉 llama-server 子进程 + 清 MLX 权重，`target` 留空全放 |

### 主节点参数

**模型选择**

- `provider`：本机默认「本地 · GGUF 进程内 llama.cpp」，有 `llama-server` 时自动成为默认项。
- `model_local`：本地模型下拉，`[视觉]` / `[纯文本]` 前缀标可读图与否。刷新节点定义（`R`）重扫磁盘。
- `model_api`：接口模型下拉，点节点上的「刷新模型清单」按当前服务重拉。
- `model_override`：手填优先生效。本地填 `*.gguf` 绝对路径（或 MLX 目录），接口填模型 id。

**模板**

- `preset`：9 套预设之一。**选任一内置预设就只用它的内置正文，下方模板框整段忽略**（框里写什么都不影响出词），切换时只同步 `one_line`。
- `template_text`：**只在 `preset` 选「自定义 · 用下方模板框」时生效**；选内置预设时这里的内容一律不参与。
- `one_line`：用内置预设时跟预设走（多镜头序列自动保留换行），只有自定义模板时才由这个开关决定。

现成预设：通用英文自然语言、SDXL 自然语言、Danbooru 标签流、Midjourney v7 参数化、**Z-Image 写实长描述**、Qwen-Image 中文指令、MV 分镜运镜描述、**MV 分镜多镜头序列**、自定义。

**Qwen-Image 预设要点**（对齐 Qwen-Image-2.1 官方 Edit Prompt Enhancer 规范，并吸收 `iamyoki/qwen-image-2.1-skill` 的 `edit_rules`）：这套预设的定位是**改图指令改写**，不是文生图，也不是多镜头分镜。

输出是**一段话、三步顺序**，缺一不可：

1. 固定以「**对参考图进行修改：**」开头，紧跟一句把用户的原话要求说清楚（动词、对象、程度都留着）；
2. 基于参考图真实可见的内容，写改完之后的画面细节：先写被改对象的新状态（材质、质感、颜色、光影反应、边缘处理），再写受影响的邻近区域（反光、投影、环境色），3–6 个能被眼睛验证的点，约 60–120 字；
3. 一句收住，说明其余内容与参考图一致，最多点三处。

其余约束：

- 官方规范输出 `rewritten_prompt` + `wh_ratio` + `ratio_follow` 三字段；本节点只产出一条纯提示词，所以**画幅字段丢弃**，模板里明令"不写任何分辨率/画幅比例"，画幅交给上游节点。同时禁止镜头语言（景别、机位、焦段、光圈、留白）——写这些模型会去重画构图。
- 双轨语言：描述正文随用户指令语言（中→中、英→英、其它→英）；引号内的画面文字按 用户指定 > 图内既有主导语言 > 指令语言 三级取，引号内单一语言，禁双语对照与括注。
- 属性解耦：只改用户点名的属性且改到一眼可辨；最硬的不变量是人物身份与可辨识配饰、产品造型文字与数量、输入的呈现媒介。细节只能来自图上看得到的东西或需求必然推出的结果，不许凭空加物件、人物、引号内文字。
- 多图强制 `<image1>`/`<image2>` 标签并交代哪张是画布（用户说"第二张"也要改写成标签），单图禁用标签；圈选/涂画/单独 mask 按颜色形状位置指认。
- 抠图、透明底、整片背景替换这三类**跳过第三步的保留句**，因为被替换区域本来就不该保留，否则会出现"背景透明 + 地面保持原样"这种自相矛盾。
- `one_line` 固定为 `true`：官方要求单段无换行。
- 末尾有一道逐项自检（前缀对不对、标签有没有多余、有没有镜头语言/画幅、有没有没要求就写的透明底、有没有凭空文字、有没有把模板话术抄进输出），8B 上这两轮修出来的问题基本都是靠它兜住的。
- **预设与模板框互不干扰**：`preset` 选内置预设时，`template_text` 里存什么都不参与执行（老工作流残留的旧版正文、别的预设正文都不会再顶掉当前预设），后端会在日志里说明"模板框里的 N 字已被忽略"；只有切到「自定义」才读模板框。这条是从一个真实坑里改出来的：旧逻辑是"模板框非空则以框内为准"，于是预设显示 Qwen、实际跑的是几百字前的老模板，出词结构对不上新版预设，很难看出来。
- 节点上有两个按钮：**刷新模型清单**、**清空模板框**（button 不写入 `widgets_values`，不会让存档参数错位）。没接图时会提示这套预设是改图用的。
- 实测（本地 Huihui-Qwen3-VL-8B-Instruct-q8-mlx）：转绘照片质感、换背景、双图换装、桌面加字、抠图透明五个场景前缀全对、无镜头语言、无编造透明底，输出 155–193 字。已知 8B 波动：抠图场景偶尔仍在结尾补一句笼统的"其余内容保持原样"；完全不给图时仍会写「参考图中的」这类指代。

**Z-Image 预设要点**（对齐上游 repo，并按实测补了三处收紧）：Z-Image-Turbo 是 guidance 蒸馏模型，**不吃负面提示词、不吃 8K/masterpiece 这类质量标签**，偏好长而具体、客观写实的英文描述。

- 所有约束写成正向事实：写 `sharp focus`、`clean white wall`，不写 `not blurry`、`no people`；
- 画面里的文字要逐字放进英文双引号，并写明位置、字号、字体与排版；普通名词不加引号；
- 只描述最终画面，不要出现"与原图相比 / replaced / transformed"这类修改过程表述；
- 目标 150–280 词，本地 9B 实测 200–290 词自然收敛；`max_tokens` 默认已提到 640，写更长的场景别低于这个值。

**MV 分镜预设要点**：输出仍是**单镜**（对接一个视频 clip），但密度按导演分镜来写：

- 结构四段：素材核对清单 → 本镜必写项（景别机位/起幅/运镜/过程动作/落幅/光影/质感/情绪）→ 创意补足规则 → 输出格式；
- 运镜只定一种主动作，但要写清**速度与轨迹**（从哪到哪、绕过什么前景、落在什么构图），可加一处轻量辅助（变焦呼吸）；
- 动作必须有**起承转合**，并写衣摆、发丝、道具、环境光的连带变化，落幅要能当下一个镜头的起点；
- **创意文字粗糙时（只有情绪词或地点），模型以导演身份自行补**：动作线、场景细节、光源变化一次性给全，不反问、不输出创作说明；并按调性选语言（慢歌缓推留白、快歌卡点甩镜、孤独感大留白小主体、爆发感近景仰拍强逆光）；
- 创意文字写得具体时严格照做，只补焦段、光位、落幅这类技术项；
- 300–500 字，实测会略超（512–576 字），介意可自行收紧，不建议靠 `max_tokens` 截断。

**MV 分镜多镜头序列预设要点**：给同一个段落拆 3–5 个镜头，可整段投给支持多镜头的模型，也可当人工分镜稿：

- 输出三段：`【全片统一】`（锁死造型/服装/场景/主色调）→ 每镜一行 → `【节拍】`（卡点位置与节奏曲线）；
- 每镜固定六段式：`时间码（镜 N，X 秒）｜ 景别·机位·焦段 ｜ 运镜 ｜ 动作与连带变化 ｜ 光影色调 ｜ 落幅与转场`，一镜 60–110 字；
- 相邻镜头不许用同一种运镜，且必须写明转场方式（硬切/叠化/甩镜接/动作匹配/光影匹配/同构转场）和接的是什么；
- 节奏强制有对比：至少一处快切或甩镜、至少一处 5 秒以上长镜或静镜；上一镜落幅是下一镜起幅依据；
- 创意文字只有一句话时，模型以导演身份补出整段叙事（动作线、场景细节、光源变化、镜头因果），不反问、不输出创作说明；
- 实测：粗糙输入「副歌，一个人在空房间，情绪崩了」→ 5 镜 15 秒，825 字符；具体输入（含 12 秒时长、环绕与双闪）→ 5 镜严格卡在 12 秒内，774 字符。**换行会保留**（`one_line` 由预设强制为 False）。

**输入**

- `creative_text`：创意文字，和图片一起送进 user 消息。
- `image`（可选）：接了就以图为主视觉来源，多图按 `max_images` 取前 N 张，长边先缩到 `image_max_side`。

**生成**

- `temperature`、`max_tokens`（默认 640，思考型模型会自动加预算重跑）、`seed`（-1 随机）、`repetition_penalty`。
- `keep_loaded`：跑完是否常驻。**默认关**——9B-Q6 + mmproj 约占 9GB 显存，和绘图同跑容易吃紧。
- `ctx_size`（仅 GGUF，默认 8192）、`gpu_layers`（仅 GGUF，99 = 全部放显卡）、
  `server_extra_args`（仅 GGUF，附加参数，如 `-fa --cache-type-k q8_0`）。
- `one_line`：压成单行。`retry`：失败重试次数。

**实测（RTX 5060 Ti 16G / 8192 上下文 / 全量 offload）**

| 模型 | 加载 | 出词 | 显存 |
| --- | --- | --- | --- |
| gemma-4-E4B Q4_K_M | 5.0 s | 1.4 s | ~6 GB |
| Qwen3.5-9B Q6_K | 7–11 s | 4–5 s | ~9 GB |
| Qwen3.5-9B Q4_K_M（思考型） | 6–10 s | 15 s（含加预算重跑一次） | ~8 GB |

---

## 三、思考型模型怎么处理

Qwen3.5 / Gemma 4 的对话模板会把 `<think>` 写进 prompt，正文要等思考结束才出。节点做了三层兜底：

1. 启动 `llama-server` 时带 `-rea off`（支持的模板直接关思考，如 gemma-4，5 s 出词）；
2. 模板不认这个开关时（Qwen3.5 蒸馏版），若 `finish_reason=length` 且正文为空，**自动把预算 ×3 重跑**（最多 3 次）；
3. 万一还是只有思考内容，剥掉 `<think>` 当结果返回并在控制台告警。

日志前缀统一是 `[PromptFormat]`，跑完能看到加载耗时、出词耗时、token 用量。

---

## 四、线上接口

| provider | 默认地址 | 密钥环境变量 |
| --- | --- | --- |
| OpenAI 兼容（自定义） | 自己填 | `PROMPT_LLM_API_KEY` / `OPENAI_API_KEY` |
| 阿里云百炼 DashScope | `dashscope.aliyuncs.com/compatible-mode/v1` | `DASHSCOPE_API_KEY` |
| 智谱 BigModel | `open.bigmodel.cn/api/paas/v4` | `ZHIPU_API_KEY` |
| Google Gemini | `generativelanguage.googleapis.com/v1beta/openai` | `GEMINI_API_KEY` |
| 硅基流动 | `api.siliconflow.cn/v1` | `SILICONFLOW_API_KEY` |
| OpenRouter | `openrouter.ai/api/v1` | `OPENROUTER_API_KEY` |

密钥留空就读环境变量；填进节点会明文存进工作流 JSON，分享前记得清掉。
回环地址（127.0.0.1 / localhost）自动绕过系统代理。

---

## 五、常见问题

**下拉里没有我刚下的模型**
按 `R` 刷新节点定义；文件必须在扫描目录内、扩展名 `.gguf`、且不是 `mmproj*`。

**报「未找到 llama-server.exe」**
设 `PROMPT_LLAMA_SERVER` 指向 `llama-server.exe`（LM Studio 的 backend 目录也行）。

**报「没有配套 mmproj 视觉投影，读不了图」**
选了 `[纯文本]` 模型还接了 `image`。换带 `[视觉]` 的，或断开图片。

**启动报 `llama-server 在 xxx s 内没有就绪`**
看 `%TEMP%\prompt_format_llama_<端口>.log`，常见是显存不够（调小 `ctx_size` 或 `gpu_layers`）。

**跑完显存不释放**
`keep_loaded` 默认已关；若开过，接一个「释放本地提示词模型」节点，或重启 ComfyUI。

**出词特别慢 / 显卡没吃上**
检查日志里 `ngl=99` 是否生效、`llama-server` 是否选中了 CPU 版（`PROMPT_LLAMA_SERVER` 指定 CUDA 版）。

**输出带了多余解释**
模板末尾加"只输出提示词正文"这类约束。节点会自动剥代码围栏、`提示词：` 前缀和成对引号，拦不住模型自己加段落。

---

## 六、目录结构

```
Comfyui_Prompt-Generator/
├── __init__.py            # 注册节点、暴露 web 目录、三条路由（模型清单 / 本地清单 / 停服务）
├── nodes.py               # 三个节点本体
├── providers.py           # provider 适配：GGUF/MLX 走进程内，其余走 HTTP
├── local_gguf.py          # llama-server 定位、拉起、复用、卸载 + 扫盘（可单独自检）
├── local_mlx.py           # 本地 MLX 加载、缓存、卸载、扫描（macOS）
├── templates_loader.py    # 读取 web/templates.json
├── web/
│   ├── prompt_format.js   # 预设自动填充、模型清单刷新按钮
│   └── templates.json     # 前后端共用的模板数据
└── workflows/
    └── api_example.json   # API 格式示例工作流
```

`local_gguf.py` 可以脱离 ComfyUI 单独跑，排查问题时很好用：

```powershell
& "F:\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI\.venv\Scripts\python.exe" `
  "F:\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI\custom_nodes\Comfyui_Prompt-Generator\local_gguf.py" --scan

# 跑一次视觉推理（图片可留空）
... local_gguf.py --model "[视觉] F:\LLM models\...\xxx.gguf" --image ref.png --max-tokens 200
```
