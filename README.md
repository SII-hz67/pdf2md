# PDF LLM Toolkit

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

[English](README_EN.md) | 简体中文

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
- 生成页面、图片、公式、引用和版面检查报告，方便快速定位需要复查的内容。

当前自动化测试覆盖统一流水线、论文转换、公式输出、参考文献、阅读顺序和版面检查。

## 处理流程

```text
PDF
  -> 文字层质量检测
  -> Docling OCR / 文档树 / 物理布局
  -> CodeFormulaV2 展示公式 LaTeX
  -> 原 PDF 插图裁切
  -> 通用正文、引用与公式规范化
  -> Markdown + JSONL + 转换检查报告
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

清晰的 200–300 DPI 扫描页通常效果较好。转换完成后，可以使用下方的检查报告快速抽查结果。

## 转换结果检查

每次转换都会生成两个检查文件：

- `qa_report.md`：直接打开阅读，列出程序发现的可疑页面或内容；
- `qa_report.json`：保存相同检查信息，供其他程序读取。

文件名中的 QA 是“质量检查”（Quality Assurance）的缩写。它不是另一套转换流程，也不要求用户掌握专门的验收方法。程序主要检查：

- 缺页、重复页、空页和弱文本页；
- 文字层乱码和控制字符；
- 图片、公式和占位符数量；
- 展示公式未解析或疑似 OCR 噪声；
- 参考文献编号与跨栏续行；
- 可能的阅读顺序问题。

如需生成代表页面的预览图进行抽查：

```powershell
python pdf2md.py "C:\path\to\document.pdf" `
  --backend docling `
  --visual-qa `
  --visual-sample-limit 12
```

报告没有发现问题时，表示自动检查项目已通过。重要文档仍建议打开生成的 Markdown 和代表页预览确认最终效果。

## 测试

```bash
python -m unittest discover -s tests -v
```

GitHub Actions 会执行源码编译检查和完整单元测试。

## 主要文件

- `paper2md.py`：学术论文一键转换入口。
- `build_paper_readable_md.py`：论文结构、公式、插图与引用规范化。
- `pdf2md.py`：通用 PDF 到语料的统一流水线。
- `pdf_to_agent.py`：文字层与 Docling 后端编排。
- `export_docling_layout_blocks.py`：Docling 文档树布局块导出。
- `qa_report.py`：生成文本与资源检查报告。
- `visual_qa.py`：生成代表页面预览和版面指标。
- `tests/`：单元与回归测试。

更详细的设计与使用说明见 `PDF_TO_CORPUS_GUIDE.md`。

## 许可证

本项目拥有版权的代码和项目文档采用 [Apache License 2.0](LICENSE) 许可。

第三方依赖和模型权重继续遵循各自的许可证。用户输入的 PDF、论文、教材以及由其转换生成的内容也不会因使用本项目而自动获得 Apache-2.0 授权；使用者应自行确认相关材料的处理、使用和再分发权限。

安全与隐私说明见 `SECURITY.md`，贡献说明见 `CONTRIBUTING.md`。
