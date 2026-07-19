# PDF 自动化转化指南

本文说明如何把 PDF 自动化转成适合 Agent、RAG、LLM 继续训练使用的语料。

当前项目定位已更新：优先服务 PDF 书籍、论文、扫描图片页到 Markdown 的深度转换。目标输出不仅要方便 LLM 读取，也要让人类能正常阅读，尤其要支持插图裁剪、图题绑定、页码追溯和 QA 报告。完整路线见 `PDF_BOOK_PAPER_TO_MD_ROADMAP.md`。

## 1. 目录中的关键脚本

- `pdf2md.py`
  面向用户的一键入口，默认依次完成提取、单文档语料构建和清洗，并输出 `pipeline_manifest.json`

- `qa_report.py`
  根据转换清单、页面文本及可选图/公式/版面元数据生成 `qa_report.md` 和 `qa_report.json`

- `visual_qa.py`
  抽样渲染 PDF 页面，生成逐页 PNG、图像质量指标和 `qa_assets/contact_sheet.png`

- `unlimited_ocr_backend.py`
  调用外部 OpenAI 兼容的 Unlimited-OCR 服务，可作为完整 OCR 后端或只重跑问题页

- `pdf_to_agent.py`
  把 PDF 转成 `document.md`、`document.txt`、`pages.jsonl`、`chunks.jsonl`、`manifest.json`

- `build_single_doc_corpus.py`
  把单个文档目录，例如 `agent_ready/current1`，整理成标准语料库目录

- `build_llm_corpus.py`
  把分批 OCR 的多个目录合并成统一语料库

- `clean_llm_corpus.py`
  对语料库做清洗，去掉页眉、图注、占位符、弱信息碎片

## 2. 推荐环境

推荐使用 Python 3.11，并在实际运行命令的环境中安装项目依赖：

```powershell
python -m pip install -r requirements.txt
```

如果 Docling 安装在另一个 Python 环境，可通过 `--runner-python C:\path\to\python.exe` 指定。不要把某台机器的环境路径写死到脚本中。

Unlimited-OCR 应部署在独立 NVIDIA GPU/SGLang 环境中。项目默认不连接任何服务；只有显式设置 `--unlimited-ocr-server-url` 或 `UNLIMITED_OCR_SERVER_URL` 才会发送渲染后的页面图像。

## 3. 普通 PDF 或扫描 PDF 转成 Agent 可读格式

### 3.1 整本直接转换

```powershell
python .\pdf2md.py .\docs\book.pdf --backend docling --language zh --domain general_pdf
```

输出目录示例：

```text
output/book/
```

里面会有：

- `document.md`
- `document.txt`
- `pages.jsonl`
- `chunks.jsonl`
- `manifest.json`
- `pipeline_manifest.json`
- `qa_report.md`
- `qa_report.json`
- `corpus/`
- `corpus_clean/`

### 3.2 大型扫描 PDF 分批转换

适合页数很多、OCR 很慢的 PDF。

例如每批 20 页：

```powershell
python .\pdf_to_agent.py .\current2.pdf --backend docling --page-range 1-20 --output-root .\agent_ready_batches\current2_p001_020
python .\pdf_to_agent.py .\current2.pdf --backend docling --page-range 21-40 --output-root .\agent_ready_batches\current2_p021_040
```

批量自动跑：

```powershell
$ranges = @(1,21,41,61,81,101,121,141,161,181,201,221)
foreach ($start in $ranges) {
  $end = [Math]::Min($start + 19, 239)
  $root = "agent_ready_batches\current2_p{0:d3}_{1:d3}" -f $start, $end
  python .\pdf_to_agent.py .\current2.pdf --backend docling --page-range ("{0}-{1}" -f $start, $end) --output-root $root
}
```

## 4. 整理成标准语料库

### 4.1 单个 PDF

比如 `current1.pdf` 已经转成了 `agent_ready/current1`：

```powershell
python .\build_single_doc_corpus.py --input-dir .\agent_ready\current1 --output-root .\llm_corpus\current1_corpus
```

输出目录：

```text
llm_corpus/current1_corpus/
```

包含：

- `document.md`
- `documents.jsonl`
- `pages.jsonl`
- `chunks.jsonl`
- `corpus_card.json`

### 4.2 分批 PDF 合并

比如 `current2.pdf` 分 12 批 OCR 后，可以合并：

```powershell
python .\build_llm_corpus.py --batch-root .\agent_ready_batches --prefix current2_p --output-root .\llm_corpus\current2_corpus
```

## 5. 生成 clean 版训练语料库

对语料做进一步清洗：

- 去掉重复页眉
- 去掉图注、表注、公式占位
- 去掉弱信息碎片
- 重新切分训练 chunk

### 5.1 清洗单文档语料

```powershell
python .\clean_llm_corpus.py --input-root .\llm_corpus\current1_corpus --output-root .\llm_corpus\current1_corpus_clean
```

### 5.2 清洗合并语料

```powershell
python .\clean_llm_corpus.py --input-root .\llm_corpus\current2_corpus --output-root .\llm_corpus\current2_corpus_clean
```

## 6. 一套推荐流程

### 情况 A：普通 PDF 或整本可直接 OCR

```powershell
python .\pdf2md.py .\docs\book.pdf --backend docling --language zh --domain general_pdf
```

### 情况 B：大型扫描 PDF，需要分批

1. 先分批跑 `pdf_to_agent.py`
2. 再用 `build_llm_corpus.py` 合并
3. 最后用 `clean_llm_corpus.py` 清洗

Docling 批次会按真实物理页号导出，合并时也会保留图片页与空白页的 page record。图片占位符清理后为空的页面不会生成训练 chunk，但仍会留在原始 `pages.jsonl` 中，保证页码可追溯。clean 语料可以按清洗规则剔除这些弱文本页，原始合并语料应始终保留。

问题页二次识别示例：

```powershell
python .\pdf2md.py .\docs\book.pdf `
  --backend docling `
  --unlimited-ocr-fallback `
  --unlimited-ocr-server-url http://GPU-SERVER:10000 `
  --visual-qa `
  --language zh `
  --domain general_pdf
```

默认规则是紧凑文本少于 80 字或文本不可用时才请求 Unlimited-OCR。新文本必须通过可用性检查且质量分高于原结果才会替换；真正视觉空白的页面会跳过，降低模型幻觉风险。

## 7. 如何判断是否成功

统一命令优先检查 `pipeline_manifest.json`，单独运行旧脚本时再看 `manifest.json` 或 `corpus_card.json`：

- `status: completed` 或经过确认的 `completed_with_warnings`
- `requires_ocr: false`
- `non_empty_pages` 大于 0
- `usable_pages` 大于 0
- `page_count` 正常
- `chunk_count` 正常

QA 状态含义：

- `passed`：当前确定性检查未发现问题，复杂版面仍需抽样目视检查
- `warning`：存在空页、低质量页、页序/阅读顺序疑点、资产缺失或公式待审核
- `failed`：仍需 OCR，或没有可用页面文本

即使 OCR 失败，统一命令也会先生成 QA 报告，再以非零错误码退出，方便定位具体页码和原因。

启用视觉抽样：

```powershell
python .\pdf2md.py .\docs\book.pdf --backend docling --visual-qa --visual-sample-limit 12 --language zh --domain general_pdf
```

视觉 QA 默认关闭，启用后会抽取页段首/中/尾和文本 QA 问题页。检查重点包括低对比度、疑似空白页、深色扫描、内容贴边和疑似多栏版式。最终仍需打开联系表和问题页 PNG，与原 PDF 目视对照。

如果 `pages.jsonl` 和 `chunks.jsonl` 在 PowerShell 中显示乱码，先不要直接判断文件坏了。
项目里已经验证过：

- Python 读取正常
- 编辑器读取正常
- 文件本身是 UTF-8

可以用下面命令检查：

```powershell
python -c "import json; from pathlib import Path; row=json.loads(Path(r'.\llm_corpus\current1_corpus_clean\chunks.jsonl').read_text(encoding='utf-8').splitlines()[0]); print(row['text'][:300])"
```

## 8. 当前最推荐命令模板

### 整本 PDF

```powershell
python .\pdf2md.py .\docs\xxx.pdf --backend docling --language zh --domain general_pdf
```

### 分批 PDF

```powershell
python .\build_llm_corpus.py --batch-root .\agent_ready_batches --prefix xxx_p --output-root .\llm_corpus\xxx_corpus
python .\clean_llm_corpus.py --input-root .\llm_corpus\xxx_corpus --output-root .\llm_corpus\xxx_corpus_clean
```

## 9. 输出用途建议

- `agent_ready/...`
  适合给 Agent 直接读、总结、问答、检索

- `output/<PDF名>/`
  统一命令的完整输出，包含 Markdown、运行清单、原始语料和 clean 语料

- `llm_corpus/...`
  适合继续预训练、领域适配、RAG 建库

- `llm_corpus/..._clean`
  最适合训练前喂给数据管道
