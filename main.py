"""Parse Engine demonstration entry point.

Run after starting Ollama and pulling a local model, for example:
    ollama pull qwen2.5:7b
    python main.py --model qwen2.5:7b
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from src.chunker import AdvancedChunker
from src.llm_extractor import create_extraction_chain
from src.merger import DeterministicMerger
from src.normalizer import LlmNormalizer


DEMO_TEXT = (
    "患者李某男45岁昨日下午开始发热昨日最高体温39.5度后来服用退热药后下降今天早晨又升高，"
    "否认高血压糖尿病以及药物过敏史无胸痛无明显呼吸困难未发现皮疹也没有呕吐腹泻，"
    "既往有一次普通感冒没有住院手术史近期工作劳累且同事中有人咳嗽，"
    "患者自述头痛乏力食欲下降体温最高曾记录为39.1℃，到院时测得38.7℃；"
    "查体神志清楚咽部充血双肺呼吸音粗未闻及明显啰音，血常规白细胞轻度升高，"
    "胸片检查尚未完成医生考虑急性呼吸道感染可能建议完善检查并观察体温变化。"
)


def run(model_name: str) -> dict[str, Any]:
    # Keep the exact overlap invariant. Subject inheritance remains available
    # as an explicit AdvancedChunker option, but would prepend text and alter
    # the required byte-for-byte overlap at each window boundary.
    chunker = AdvancedChunker(max_chars=300, overlap=40, inherit_subject=False)
    chunks = chunker.split(DEMO_TEXT)
    chain = create_extraction_chain(model_name)
    raw_results: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks, start=1):
        print(f"正在提取 chunk {index}/{len(chunks)}（{len(chunk)} 字符）...")
        raw_results.append(chain.invoke({"text": chunk}))
    print("\n=== Raw JSON 列表 ===")
    print(json.dumps(raw_results, ensure_ascii=False, indent=2))
    merged = DeterministicMerger().merge(raw_results)
    print("\n=== Deterministic Merged Result ===")
    print(json.dumps(merged, ensure_ascii=False, indent=2))
    return LlmNormalizer(model_name=model_name).normalize(merged)


def main() -> None:
    parser = argparse.ArgumentParser(description="离线业务文本 Parse Engine 原型")
    parser.add_argument("--model", default="qwen2.5:7b", help="Ollama 本地模型名称")
    args = parser.parse_args()
    try:
        result = run(args.model)
    except Exception as exc:
        raise SystemExit(
            f"本地 Ollama 提取失败：{exc}\n请确认 Ollama 已启动，并已执行 ollama pull {args.model}。"
        ) from exc
    print("\n=== Clean JSON (LLM Normalized) ===")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
