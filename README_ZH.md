<div align="center">

# ParseEngine Core

**基于本地 Ollama 的长中文文本结构化 JSON 抽取流水线：重叠切分、容错解析、确定性合并与字段归一化。**

<p>
  <a href="README.md">English</a> ·
  <a href="CODE_TEARDOWN_TUTORIAL.md">源码拆解教程</a> ·
  <a href="#流水线架构">架构图</a> ·
  <a href="#快速运行">快速运行</a>
</p>

<p>
  <a href="https://github.com/Daemon0228/ParseEngine_Core/actions/workflows/ci.yml"><img src="https://github.com/Daemon0228/ParseEngine_Core/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Runtime-Ollama_(Local_LLM)-0f766e?style=flat-square" alt="Ollama" />
  <img src="https://img.shields.io/badge/License-MIT-2563eb?style=flat-square" alt="MIT License" />
</p>

</div>

---

## 项目简介

用本地中小参数模型对较长中文文档做结构化抽取时，常见问题包括上下文截断、输出夹杂 Markdown/解释性废话导致 `json.loads` 失败、跨切片字段冲突以及格式不统一。

**ParseEngine Core** 将「概率性的模型抽取」与「确定性的工程后处理」解耦为清晰的四阶段流水线，并提供完整的离线单元测试与[源码拆解教程](CODE_TEARDOWN_TUTORIAL.md)。

---

## 流水线架构

```mermaid
flowchart LR
    Doc["长中文输入文本"] --> C["1. 重叠切分<br/>(src/chunker.py)"]
    C --> E["2. 逐段抽取与容错解析<br/>(src/llm_extractor.py / RobustJsonParser)"]
    E --> M["3. 确定性多段合并<br/>(src/merger.py)"]
    M --> N["4. 字段规范与归一化<br/>(src/normalizer.py)"]
    N --> Out["标准结构化 JSON"]
```

### 核心模块

| 模块 | 职责 | 单元测试 |
| :--- | :--- | :--- |
| `src/chunker.py` | 长中文文本重叠窗口切分，保留跨段上下文信息 | `tests/test_chunker.py` |
| `src/llm_extractor.py` | 调用本地 Ollama 逐段抽取，通过 `RobustJsonParser` 剥离围栏与自然语言噪声 | `tests/test_llm_extractor.py` |
| `src/merger.py` | 对多分片抽取结果做确定性去重与冲突合并 | `tests/test_merger.py` |
| `src/normalizer.py` | 对日期、数值、实体字段执行规范化清洗 | `tests/test_normalizer.py` |

---

## 快速运行

启动本地 [Ollama](https://ollama.com/) 后执行以下命令，入口自带一段示例中文文本，会依次打印原始提取、合并结果和最终归一化 JSON：

```powershell
python -m pip install -r requirements.txt
ollama pull qwen2.5:7b
python main.py --model qwen2.5:7b
```

---

## 运行单元测试

单元测试全部离线运行，无需启动 Ollama：

```powershell
python -m pytest -v
```

## License

[MIT License](LICENSE)
