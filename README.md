# PDF LLM Toolkit

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

把电子版或扫描版 PDF 转换为可读 Markdown、结构化页面数据和适合 LLM/RAG 使用的语料。

项目重点不是简单提取文字，而是尽量保留物理页码、阅读顺序、插图、展示公式和质量证据。核心流程不包含按论文标题、作者或已知公式写死的专项规则。

如果这个项目对你有帮助，欢迎在 GitHub 上点一个 Star；Star 是对维护工作的支持，不是使用项目的前置条件。

## 主要能力

- 自动判断 PDF 是否具有可用文字层，并对扫描版或弱文字层页面启用 Docling OCR。
- 按 Docling 文档树恢复多栏阅读顺序，保留真实物理页码。
- 自动裁切并嵌入论文插图，输出可追溯的布局块和资源元数据。
- 使用 CodeFormulaV2 将展示公式转换为 LaTeX，不在最终 Markdown 中插入公式截图。
- 使用公式框内的 PDF 原生文字证据修复拆散单词、近似错词、编号和尾部 OCR 噪声。
- 将正文中的变量、上下标、希腊字母和相邻数学片段规范为行内 LaTeX。
- 规范摘要、关键词、题词、跨栏列表和参考文献结构。
- 生成确定性的页面、图片、公式、引用和视觉 QA 报告。
- 可选接入 OpenAI 兼容的 Unlimited-OCR 服务，对低质量问题页进行质量门控替换。

当前自动化测试覆盖统一流水线、论文转换、公式输出、参考文献、阅读顺序、Unlimited-OCR fallback 和视觉 QA。

## 处理流程

```text
PDF
  -> 文字层质量检测
  -> Docling OCR / 文档树 / 物理布局
  -> CodeFormulaV2 展示公式 LaTeX
  -> 原 PDF 插图裁切
  -> 通用正文、引用与公式规范化
  -> Markdown + JSONL + QA 报告
```

`paper2md.py` 面向完整学术论文；`pdf2md.py` 面向通用 PDF、语料构建和分阶段处理。

## 环境要求

- Python 3.10 或更高版本，推荐 Python 3.11。
- Windows、Linux 或 macOS。
- Docling 模型首次使用时需要下载；模型权重不会提交到 Git。
- GitHub Actions 只运行不依赖模型权重的自动化测试。

创建虚拟环境并安装依赖：

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Linux 或 macOS：

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

下载离线 Docling 模型：

```powershell
.\.venv\Scripts\docling-tools.exe models download `
  -o .\.docling-models `
  layout tableformer rapidocr code_formula
```

项目会自动发现 `.docling-models`。也可以通过 `DOCLING_ARTIFACTS_PATH` 指定模型目录。

## 快速开始：论文转 Markdown

```powershell
python paper2md.py "C:\path\to\paper.pdf" `
  --output-root output\papers
```

默认行为：

- `--ocr-mode auto`：有可靠文字层时跳过整页 OCR，扫描版自动开启 OCR。
- `--formula-mode required`：缺少公式模型时明确失败，避免静默漏公式。
- 每次最多转换 12 个物理页，再按原页码合并，降低长论文的内存风险。

只转换部分页面：

```powershell
python paper2md.py "C:\path\to\paper.pdf" `
  --page-range 1-20 `
  --output-root output\papers
```

典型输出：

```text
output/papers/<document>/
  document.md
  source_document.md
  layout_blocks.jsonl
  paper_pipeline.json
  qa_report.md
  qa_report.json
  figure_contact_sheet.png
  assets/
```

## 快速开始：通用 PDF 与 LLM 语料

```powershell
python pdf2md.py "C:\path\to\document.pdf" `
  --backend docling `
  --language zh `
  --domain general_pdf
```

典型输出：

```text
output/<document>/
  document.md
  document.txt
  pages.jsonl
  chunks.jsonl
  manifest.json
  pipeline_manifest.json
  qa_report.md
  qa_report.json
  corpus/
  corpus_clean/
```

可用 `--stop-after extract` 或 `--stop-after corpus` 运行部分阶段。默认保护已有输出；只有传入 `--force` 才覆盖流水线管理的文件。

## 扫描版 PDF

扫描版或文字层质量不足的 PDF 会自动保留 Docling OCR。可用以下参数强制覆盖自动判断：

```text
--ocr-mode on
--ocr-mode off
```

清晰的 200–300 DPI 扫描页通常效果较好。倾斜、透印、手写内容、复杂表格和低分辨率公式仍应结合 QA 和原页渲染检查。

纯图片 PDF 没有原生文字层，因此公式框的文字交叉校验能力会受限；展示公式仍由 CodeFormulaV2 识别，但细小上下标和符号的风险高于电子版论文。

## 可选 Unlimited-OCR fallback

Unlimited-OCR 应部署在独立的 NVIDIA GPU/SGLang 环境中。本项目只包含轻量客户端，不会默认连接外部服务。

```powershell
python pdf2md.py "C:\path\to\document.pdf" `
  --backend docling `
  --unlimited-ocr-fallback `
  --unlimited-ocr-server-url http://127.0.0.1:10000 `
  --language zh `
  --domain general_pdf
```

fallback 默认重试紧凑文本少于 80 个字符或未通过质量检查的页面。只有候选文本可用且评分更高时才替换 Docling 结果；视觉空白页不会发送给模型。

如服务需要认证，通过 `UNLIMITED_OCR_API_KEY` 环境变量传入。不要把密钥写入命令、URL、源码或提交记录。配置远程 URL 会把页面渲染图发送给该服务，请先确认数据处理与保留政策。

## QA 与验收

`qa_report.md` 供人工阅读，`qa_report.json` 供自动化处理。检查范围包括：

- 缺页、重复页、空页和弱文本页；
- 文字层乱码和控制字符；
- 图片、公式和占位符数量；
- 展示公式未解析或疑似 OCR 噪声；
- 参考文献编号与跨栏续行；
- 启发式阅读顺序问题。

启用代表页视觉 QA：

```powershell
python pdf2md.py "C:\path\to\document.pdf" `
  --backend docling `
  --visual-qa `
  --visual-sample-limit 12
```

确定性 QA 通过不等于复杂版面一定完美。多栏页面、跨页图片、密集表格和扫描公式仍应对照联系表或原 PDF 抽查。

## 测试

```bash
python -m unittest discover -s tests -v
```

GitHub Actions 会执行源码编译检查和完整单元测试。

## 仓库内容边界

仓库只应包含源代码、测试和可公开的说明文档。以下内容已由 `.gitignore` 排除：

- 输入 PDF 与其他受版权保护的原材料；
- Docling 模型、虚拟环境和依赖缓存；
- OCR 服务密钥与本地环境文件；
- 生成的 Markdown、图片、语料和 QA 产物；
- 内部项目交接记录。

提交测试样例前，请确认拥有再分发权，并优先使用合成或明确许可的数据。

## 主要文件

- `paper2md.py`：学术论文一键转换入口。
- `build_paper_readable_md.py`：论文结构、公式、插图与引用规范化。
- `pdf2md.py`：通用 PDF 到语料的统一流水线。
- `pdf_to_agent.py`：文字层、Docling、Marker 与 Unlimited-OCR 后端编排。
- `export_docling_layout_blocks.py`：Docling 文档树布局块导出。
- `qa_report.py`：确定性文本与资源 QA。
- `visual_qa.py`：代表页渲染和视觉指标。
- `unlimited_ocr_backend.py`：OpenAI 兼容远程 OCR 客户端。
- `tests/`：单元与回归测试。

更详细的设计与使用说明见 `PDF_TO_CORPUS_GUIDE.md`。

## 已知限制

- 表格的结构化重建仍在改进。
- 极复杂多栏、跨页图表和密集脚注可能需要人工 QA。
- 公式 OCR 准确率取决于公式框检测、扫描质量和模型版本。
- Unlimited-OCR 的真实效果取决于用户自行部署的服务与模型。

## 许可证

本项目拥有版权的代码和项目文档采用 [Apache License 2.0](LICENSE) 许可。

第三方依赖、模型权重和外部 OCR 服务继续遵循各自的许可证或服务条款。用户输入的 PDF、论文、教材以及由其转换生成的内容也不会因使用本项目而自动获得 Apache-2.0 授权；使用者应自行确认相关材料的处理、使用和再分发权限。

安全与隐私说明见 `SECURITY.md`，贡献说明见 `CONTRIBUTING.md`。
