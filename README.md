# ParseEngine Core

用本地 Ollama 将较长的中文文本提取为结构化 JSON。流程包括重叠切分、逐段提取、确定性合并和字段归一化。

## 运行示例

启动 Ollama，再运行以下命令。入口自带一段示例文本，并分别打印原始提取、合并和归一化的结果。

```powershell
python -m pip install -r requirements.txt
ollama pull qwen2.5:7b
python main.py --model qwen2.5:7b
```

参见[源码拆解](CODE_TEARDOWN_TUTORIAL.md)。`tests/` 包含切分、提取、合并和归一化的测试。
