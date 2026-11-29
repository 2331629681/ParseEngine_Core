# Parse Engine 源码拆解教程

> 写给“会设计流程、会写 Prompt，但 Python 还没有亲手敲熟”的同学。本文不要求你先懂大模型，也不要求你背语法。我们把代码当成一条工厂流水线，一站一站拆开，看每个零件为什么存在。

## 阅读前的两个约定

### 1. 这份教程对应哪个版本？

当前项目已经经历了三阶段：

```text
main.py
  -> AdvancedChunker：把长文本切成带重叠的小窗口
  -> create_extraction_chain：调用本地 Ollama 做结构化提取
  -> DeterministicMerger：用 Python 合并多个 JSON
  -> LlmNormalizer：只清洗 medications 和 diagnoses 两个数组
  -> Clean JSON：打印最终结果
```

### 2. 如何运行？

在项目根目录打开 PowerShell：

```powershell
python main.py --model qwen2.5:7b
```

真实运行前，需要安装依赖并启动本地 Ollama。代码不访问 OpenAI 等外部接口。

---

# 第一阶段：全局视角——把程序想成工厂

## 1. 先看 `main.py`

文件位置：

```text
main.py
```

程序不是一上来就“让大模型读全文”。它更像一家严格的工厂：

1. **收货员**收到一大段脏乱文本。
2. **切割工** `AdvancedChunker` 把文本切成小块，并在相邻小块之间留出 40 个字符的重叠区域。
3. **录入员**本地 Ollama 模型每次只看一小块，并尝试填写固定 JSON 表格。
4. **仓库管理员** `DeterministicMerger` 把多次录入的结果合并。它不随便覆盖冲突，而是保留证据。
5. **术语整理员** `LlmNormalizer` 只处理药物和诊断两个小清单，把“高血压”和“原发性高血压3级”这类重复表达做轻量归一化。
6. **质检员**把最终 JSON 打印出来。

重要思想是：大模型不是总经理，不负责理解几千字全文；Python 负责搬运、切分、合并和安全兜底，大模型只做短、窄、明确的任务。

## 2. `main.py` 的入口

先看文件底部：

```python
if __name__ == "__main__":
    main()
```

逐句理解：

- `__name__` 是 Python 自动放在每个 `.py` 文件里的一个特殊变量。
- 如果你直接运行 `python main.py`，Python 会把 `__name__` 设置为字符串 `"__main__"`。
- 如果另一个文件写 `import main`，这里的 `__name__` 通常是 `"main"`，不会等于 `"__main__"`。
- 所以这两行的意思是：**只有直接运行这个文件时，才自动启动程序；被别人导入时，只提供函数，不自动开工。**

生活比喻：这是门卫。自己开工时门卫按下启动按钮；别人只是来仓库取工具时，门卫不会把整条工厂流水线也启动。

## 3. `run()` 做了什么？

```python
def run(model_name: str) -> dict[str, Any]:
    chunker = AdvancedChunker(max_chars=300, overlap=40, inherit_subject=False)
    chunks = chunker.split(DEMO_TEXT)
    chain = create_extraction_chain(model_name)
    raw_results: list[dict[str, Any]] = []
```

- `def run(...)` 定义一个函数。函数就是一台可以重复使用的小机器。
- `model_name: str` 是类型提示，告诉读代码的人这里希望传入字符串；它不是强制的门禁。
- `-> dict[str, Any]` 表示作者预计返回一个字典，字典里的值可以是任意类型。
- `AdvancedChunker(...)` 创建切片器。这里的“创建对象”可以理解为：按照参数组装一台切割机器。
- `chunks = ...split(...)` 把文本交给机器，拿回一个列表。
- `chain = ...` 组装“Prompt → Ollama → JSON 解析器”流水线。
- `raw_results = []` 先准备一个空箱子，后面每个 Chunk 的结果都放进去。

继续看循环：

```python
for index, chunk in enumerate(chunks, start=1):
    print(f"正在提取 chunk {index}/{len(chunks)}（{len(chunk)} 字符）...")
    raw_results.append(chain.invoke({"text": chunk}))
```

- `for` 表示依次处理列表中的每一项，不是同时处理。
- `enumerate(chunks, start=1)` 同时给你“编号”和“内容”。编号从 1 开始更适合给人看。
- `f"..."` 是格式化字符串，花括号里的表达式会被替换成实际值。
- `chain.invoke(...)` 是调用 LangChain 流水线。
- `{"text": chunk}` 是字典，把当前小块放到 Prompt 需要的 `text` 变量里。
- `.append(...)` 把新结果追加到列表末尾，不会覆盖之前的结果。

最后三步：

```python
merged = DeterministicMerger().merge(raw_results)
print(json.dumps(merged, ensure_ascii=False, indent=2))
return LlmNormalizer(model_name=model_name).normalize(merged)
```

- `DeterministicMerger()` 创建合并器，`.merge(raw_results)` 合并所有小块结果。
- `json.dumps` 把 Python 字典转换成 JSON 文本。
- `ensure_ascii=False` 让中文正常显示，不变成 `\uXXXX`。
- `indent=2` 让输出缩进 2 格，方便人阅读。
- 合并结果先打印出来，便于调试；然后才交给 Phase 3 的术语清洗器。

---

# 第二阶段：降维拆解核心模块

# A. `chunker.py`：切片引擎

## A-1. `dataclass` 和配置

```python
@dataclass(frozen=True)
class AdvancedChunker:
    max_chars: int = 300
    overlap: int = 40
    inherit_subject: bool = False
```

- `class AdvancedChunker:` 定义一个“切片器的图纸”。类就是一张图纸，描述对象有什么数据、能做什么动作。
- `@dataclass` 是一个 Python 帮手：根据字段自动生成初始化代码，让你可以写 `AdvancedChunker(max_chars=300)`。
- `frozen=True` 表示创建后不希望随意修改配置，类似把机器参数锁定。
- `max_chars: int = 300` 表示字段名是 `max_chars`，期望是整数，默认值是 300。
- `overlap` 是重叠字符数。窗口 A 的尾部会与窗口 B 的头部重复。
- `inherit_subject` 是布尔开关，`True` 或 `False`；当前主流程为 `False`，因为额外拼接“患者：”会破坏严格字符重叠。

## A-2. 正则表达式到底在做什么？

```python
import re

boundary_pattern: re.Pattern[str] = re.compile(
    r"[\r\n。！？!?；;，,、]+"
)
```

- `import re` 导入 Python 的正则工具箱。
- 正则不是魔法，它只是一个“找符合某种规律的文本”的小语言。
- `re.compile(...)` 把规则提前编译成可重复使用的匹配器。
- `r"..."` 前面的 `r` 表示原始字符串，让反斜杠尽量按原样保留。
- `[ ... ]` 表示“这里任意一个字符都可以匹配”。
- `\r\n` 是回车和换行。
- `。！？!?；;，,、` 是常见中文/英文标点。
- `+` 表示连续一个或多个。比如连续的 `！！！` 会被当作一个边界区域。

后面这样使用：

```python
candidates = [
    m.end()
    for m in self.boundary_pattern.finditer(text, start, limit)
]
safe = [pos for pos in candidates if self._is_safe_boundary(text, pos)]
```

- `finditer` 会找出所有匹配，并逐个产生匹配对象。
- `m.end()` 是本次匹配结束的位置，也就是“切到哪里”。
- 第一段是列表推导式：`[结果 for 每项 in 来源]`，本质上等价于一个 `for` 循环追加结果。
- `safe = [...]` 再筛选一次，只保留通过否定保护检查的断点。

## A-3. 字符串切片 `text[start:end]`

核心代码：

```python
chunk = normalized[start:end]
...
start = max(start + 1, end - self.overlap)
```

假设：

```python
text = "0123456789"
start = 2
end = 7
```

那么：

```python
text[start:end] == "23456"
```

注意右边 `end` 不包含。切片范围是“从 start 开始，到 end 之前结束”。这就是 Python 常说的左闭右开。

滑动窗口的关键是：

- 当前块结束在 `end`。
- 下一块不是从 `end` 开始，而是从 `end - overlap` 开始。
- 因此上一块的最后 40 个字符，会变成下一块的前 40 个字符。
- `max(start + 1, ...)` 是防卡死保险：即使计算出的下一个位置不理想，也保证 start 至少向前走 1 格。

## A-4. 当前代码没有 `yield`：为什么教程仍然讲它？

当前 `AdvancedChunker.split()` 使用的是 `return chunks`，也就是一次性把所有 Chunk 装进列表后返回。它**没有使用 `yield`**。

为了理解“为什么有时不用 `return`”，看一个教学用生成器：

```python
def split_one_by_one(text: str, size: int):
    start = 0
    while start < len(text):
        end = start + size
        yield text[start:end]
        start = end
```

- `yield` 不会一次性把所有结果装好。
- 每次执行到 `yield`，函数把一个结果交出去，然后暂停在这里。
- 下一次循环取值时，它从暂停处继续。
- 这种函数叫“生成器”。本质是一个会分批吐出结果的机器，适合超长文件，能节省内存。
- `return` 是“把最终结果一次性交付”；`yield` 是“先交付一个，之后还能继续交付”。

本项目当前文本规模不大，所以用列表更直观。如果未来处理 GB 级文件，可以考虑生成器版本，但要同时改调用方的消费方式。

## A-5. 否定词保护

```python
def _is_safe_boundary(self, text: str, position: int) -> bool:
    before = text[max(0, position - 12):position]
    if re.search(r"(?:否认|无|未发现|排除|既往有)\s*[，,、]?$", before):
        return False
```

- `_is_safe_boundary` 是类内部使用的辅助函数。下划线表示“这是内部工具，外部一般别直接调用”。
- `position - 12` 只查看切点前面一小段，不需要扫描全文。
- `max(0, position - 12)` 防止位置变成负数。
- `re.search` 只关心“这段文字里有没有匹配”，找到就返回匹配对象，找不到返回 `None`。
- `(?:A|B|C)` 表示多个候选词任选其一。
- `\s*` 表示允许出现零个或多个空白。
- `$` 表示必须匹配到字符串结尾，也就是否定词必须紧挨着候选点。
- 找到危险情况就 `return False`，意思是“此处不能切”。

后续代码还会向前看最多 120 个字符，判断最近的否定短语是否已经遇到句号、分号、换行等强边界。逗号通常只是列举多个否定对象，所以不把逗号当成安全结束点。

## A-6. Chunker 破坏性实验

### 实验 1：观察 `return` 和 `yield` 的差别

不要先改业务文件。新建 `scratch_generator.py`：

```python
def make_items():
    return ["A", "B"]

def make_items_generator():
    yield "A"
    yield "B"

print(make_items())
print(make_items_generator())
print(list(make_items_generator()))
```

你会看到：

- `return` 直接得到 `['A', 'B']`。
- `yield` 调用后得到的是生成器对象的说明，不是列表内容。
- 用 `list(...)` 才会把生成器里的内容全部取出来。

如果你把真实 `split()` 的 `return chunks` 改成错误的 `yield chunks`，调用方拿到的会变成“装着整个列表的生成器”，很多地方的 `len(chunks)` 会报错，因为生成器通常没有长度。

### 实验 2：破坏 overlap

把测试副本中的：

```python
start = max(start + 1, end - self.overlap)
```

改成：

```python
start = end
```

再次运行 overlap 测试。测试会失败，因为两个窗口之间不再共享上下文。这个失败不是坏事，它证明了“重叠”不是注释里的愿望，而是测试保护的工程约束。

### 如何读报错？

看到：

```text
AssertionError
```

先找最后一行，再往上找测试文件的行号。Traceback 是“错误发生路线图”，最底部通常是最终错误，上面的路径告诉你错误经过了哪些函数。

---

# B. `merger.py`：合并引擎

## B-1. `class` 和 `self` 是什么？

```python
class DeterministicMerger:
    def merge(self, results: list[dict[str, Any]]) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        for result in results or []:
            if isinstance(result, dict):
                self._merge_mapping(merged, result)
        return merged
```

- `class DeterministicMerger:` 是定义一张“合并器图纸”。
- `def merge(...)` 是这台机器提供的一个按钮。
- `self` 指“当前这台具体机器本身”。调用 `merger.merge(data)` 时，Python 会自动把 `merger` 放进 `self`。
- `results or []` 的意思是：如果 `results` 是空值，就使用空列表，避免 `for` 遍历 `None` 报错。
- `isinstance(result, dict)` 检查当前结果是不是真字典。
- `self._merge_mapping(...)` 调用同一个对象里的另一个内部工具。

所谓“实例化”并不神秘：就是按照类这张图纸，真正造出一台机器：

```python
merger = DeterministicMerger()
answer = merger.merge(raw_results)
```

## B-2. `isinstance()` 为什么重要？

```python
if isinstance(current, dict) and isinstance(incoming, dict):
    self._merge_mapping(current, incoming)
    return current
if isinstance(current, list) or isinstance(incoming, list):
    return self._merge_lists(current, incoming)
```

这里是在问：“这两个箱子是什么类型？”

- 两边都是 `dict`：进入字典合并。
- 任意一边是 `list`：进入列表合并。
- 都不是：当成标量处理，例如字符串、整数、布尔值。

如果不检查类型，直接对字符串调用字典方法，或把 `None` 当列表扩展，就可能出现：

```text
TypeError: 'NoneType' object is not iterable
AttributeError: 'str' object has no attribute 'items'
```

类型判断就是在开工前检查货物标签，避免把药品箱送进温度计流水线。

## B-3. 字典递归遍历

```python
def _merge_mapping(self, target: dict[str, Any], source: dict[str, Any]) -> None:
    for key, incoming in source.items():
        if key not in target:
            target[key] = self._copy_value(incoming)
        else:
            target[key] = self._merge_value(target[key], incoming)
```

- `.items()` 同时拿到字典的键和值，例如 `("fever", {...})`。
- `key not in target` 判断目标字典是否还没有这个字段。
- 没有就直接复制，不要覆盖已有字段。
- 已有就交给 `_merge_value` 判断：是嵌套字典、数组、数字，还是冲突标量。
- “递归”就是函数遇到同样结构时，再调用自己处理更深一层。通俗说：打开大箱子，发现里面还有小箱子，就用同一套开箱规则继续打开。

## B-4. 冲突和列表去重

```python
if self._is_number(current) and self._is_number(incoming):
    return max(current, incoming)
if current == incoming:
    return current
values = current if isinstance(current, list) else [current]
return self._append_unique(values, incoming)
```

- 两个都是真数字时，取较大值。
- 相同值没有冲突，原样返回。
- 如果当前值还不是列表，就用 `[current]` 把它包装成列表。
- 最后把新值加入，并保留冲突历史。

去重核心：

```python
normalized = item.strip() if isinstance(item, str) else item
if isinstance(normalized, str) and not normalized:
    return values
if not any(existing == normalized for existing in values):
    values.append(normalized)
return values
```

- 如果是字符串，`.strip()` 去掉首尾空格。
- 空字符串不加入。
- `any(...)` 会检查“是否至少有一项相等”。
- `not any(...)` 表示没有重复，才追加。
- 这是稳定去重：不排序，所以第一次出现的顺序保留。

## B-5. Merger 破坏性实验

### 实验 1：去掉类型检查

在测试副本里故意把：

```python
if isinstance(current, dict) and isinstance(incoming, dict):
```

改成无条件调用 `_merge_mapping`，再传入：

```python
{"fever": None}
```

常见报错是：

```text
AttributeError: 'NoneType' object has no attribute 'items'
```

意思是：代码对 `None` 使用了只有字典才有的 `.items()`。看到报错中的 `NoneType`，就回头检查哪里没有做空值保护。

### 实验 2：故意使用 `set` 去重

把稳定去重临时改成：

```python
values = list(set(values))
```

你可能发现重复项没了，但顺序可能变化。医学记录里顺序有时代表出现先后，所以这里宁愿用循环，也不为了少写几行而牺牲顺序。

---

# C. `llm_extractor.py`：大模型交互

## C-1. Prompt 是什么？

```python
prompt = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", "USER_TEXT:\n{text}")]
)
```

- `SYSTEM_PROMPT` 是给模型的总规则，例如只提取明确事实、没有数据填 `null`。
- `system` 消息像岗位说明书，告诉模型身份和边界。
- `human` 消息像每次送进来的工单。
- `{text}` 是占位符。调用链时传入 `{"text": chunk}`，它会被替换成真实 Chunk 内容。

## C-2. `ChatOllama` 的两个关键参数

```python
llm = ChatOllama(model=model_name, temperature=0.0, format="json")
```

- `model=model_name` 指定本地 Ollama 中已经安装的模型。
- `temperature=0.0` 尽可能减少随机性。相同输入更倾向于得到相似输出。
- `format="json"` 要求 Ollama 输出 JSON 格式，是底层的格式约束。
- 这不是绝对保证，所以后面仍然需要 `RobustJsonParser`。

## C-3. `|` 管道机制

```python
return prompt | llm | RobustJsonParser()
```

这里的 `|` 不是普通的数学“或”，而是 LangChain 重载后的管道符。

生活比喻：三台机器首尾相接：

```text
Prompt 模板机 -> Ollama 模型机 -> JSON 质检机
```

数据流动是：

1. 输入：`{"text": "患者昨晚发热"}`。
2. Prompt 机把 `{text}` 填好，产出消息。
3. Ollama 机读取消息，产出模型回答。
4. `RobustJsonParser` 读取回答，剥掉意外的 Markdown 代码块，解析为 Python 字典。

调用时只需要：

```python
data = chain.invoke({"text": chunk})
```

`.invoke()` 就是“让流水线处理这一单货物”。

## C-4. 为什么需要 `try...except`？

解析器中有类似的防御结构：

```python
try:
    value = json.loads(candidate.strip())
    if isinstance(value, dict):
        return value
except json.JSONDecodeError:
    pass
```

- `try` 里的代码是“可能出问题的操作”。
- `json.loads` 遇到坏 JSON 时不会返回 `None`，而是抛出异常。
- `except json.JSONDecodeError` 专门接住 JSON 格式错误。
- `pass` 表示这一次失败先跳过，继续尝试下一个候选 JSON。

为什么不能什么异常都吞？

```python
except Exception:
    pass
```

这样会把真正的编程错误也藏起来。工程上应尽量捕获具体异常，既让程序有兜底，又保留排错线索。

## C-5. LLM 交互破坏性实验

### 实验 1：让模型输出 Markdown

在一个独立测试里模拟：

```python
text = "```json\n{\"ok\": true}\n```"
print(RobustJsonParser().parse(text))
```

你会发现解析器仍能得到：

```python
{'ok': True}
```

再把代码块里的 JSON 改坏：

```python
text = "```json\n{bad json}\n```"
```

最终会得到：

```text
ValueError: 模型输出中未找到合法 JSON 对象
```

这说明兜底不是“无论如何都成功”，而是“失败时给出明确、可追踪的失败”。

### 实验 2：删掉 `try...except`

把 `json.loads(...)` 外层的 `try...except` 临时删掉，再运行坏 JSON 实验。你会直接看到：

```text
json.decoder.JSONDecodeError
```

Traceback 中最后一行给出错误类型，往上则是文件名和行号。顺着最后一个属于你项目的文件位置看，就能知道是哪一行把坏文本当 JSON 解析了。

---

# 第三阶段：如何系统地读 Traceback

看到错误时不要慌，按这三步：

1. **先看最后一行**：它通常是错误类型和原因，例如 `TypeError`、`AttributeError`、`JSONDecodeError`。
2. **从下往上找自己的文件**：第三方库的几十行先不用读，先定位 `main.py` 或 `src/xxx.py`。
3. **回看变量类型**：错误经常不是“语法不会”，而是“以为它是列表，实际它是 None”。

常见错误翻译：

| 报错 | 大白话 |
|---|---|
| `SyntaxError` | Python 看不懂这行代码，常见原因是括号、冒号或引号缺失 |
| `NameError` | 使用了一个不存在的变量名 |
| `TypeError` | 类型不合适，例如拿字符串做只适合列表的操作 |
| `AttributeError` | 这个对象没有你调用的那个属性/方法 |
| `KeyError` | 字典里没有这个键 |
| `IndexError` | 列表下标超出了范围 |
| `JSONDecodeError` | 文本长得不像合法 JSON |
| `AssertionError` | 测试明确指出某个预期没有实现 |

---

# 第四阶段：把项目串起来复述一遍

假设输入是：

```text
患者昨晚发热，最高39.5度，否认高血压，否认药物过敏，自行服用芬必得。
```

程序会这样走：

1. `AdvancedChunker` 检查长度，必要时切成窗口，并保留重叠上下文。
2. 每个窗口进入 Prompt，不把整篇长文一次性给模型。
3. `ChatOllama` 在本地运行，输出受 `temperature=0.0` 和 `format="json"` 约束。
4. `RobustJsonParser` 把模型文本变成 Python 字典。
5. `DeterministicMerger` 合并多个字典：数字取最大值，列表稳定去重，标量冲突保留历史。
6. `LlmNormalizer` 只把 `medications` 和 `diagnoses` 单独拿出来做术语整理。
7. 如果 `fever.present` 出现 `[True, False]`，Python 直接置为 `None` 并写警告，不让模型猜。
8. 最终打印 Clean JSON。

这套架构的核心原则可以压缩成一句话：**Python 决定事实如何搬运，大模型只在很小的范围内做语言归一化。**

---

# 第五阶段：家庭作业——盲敲一个 Merger

请新建一个文件，例如：

```text
homework_merger.py
```

不要打开原来的 `src/merger.py`，只根据下面要求自己写：

## 题目

实现一个函数：

```python
def merge_records(records):
    ...
```

输入：

```python
records = [
    {
        "name": "张三",
        "temperature": 38.5,
        "medications": [" 对乙酰氨基酚 ", "氨氯地平"],
        "history": {"allergy": None},
    },
    {
        "name": "李四",
        "temperature": 39.2,
        "medications": ["对乙酰氨基酚", "阿莫西林"],
        "history": {"allergy": "青霉素"},
    },
]
```

你的程序至少要做到：

1. 结果是一个字典。
2. `temperature` 取最大值。
3. `medications` 去掉首尾空格，并保持顺序去重。
4. 嵌套的 `history` 不能直接覆盖，要继续合并。
5. 遇到 `None` 不要让程序崩溃。
6. 先用普通 `for` 循环写通，再尝试把“清洗字符串列表”改写成列表推导式。

## 自测清单

你应该主动测试：

```python
print(merge_records([]))
print(merge_records([{}]))
print(merge_records([{"medications": None}, {"medications": ["药物A"]}]))
```

然后故意制造一个错误：把列表当字典调用 `.items()`，观察 `AttributeError`；把 `None` 放进 `for`，观察 `TypeError`。不要只看错误，要回答：

> Python 以为这个变量是什么？它实际是什么？哪一行应该加类型判断？

如果你能不看原文件独立完成这个作业，说明你已经真正掌握了本项目最重要的 Python 工程思想：先确认数据类型，再选择处理方式；先保留证据，再做清洗。

---

## 最后的学习建议

不要一次性背完整文件。每次只做一件小事：

1. 先能解释一个变量的类型。
2. 再能手算一轮循环后的列表内容。
3. 再能预测一行代码可能产生的异常。
4. 最后才尝试修改代码。

真正的 Python 能力不是把代码看起来写得很复杂，而是你能清楚回答：**这行代码收到什么，处理什么，返回什么，出错时会怎样。**