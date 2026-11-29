"""Deterministic semantic-protection sliding-window chunker."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class AdvancedChunker:
    """Split text into bounded windows while retaining adjacent context."""
    max_chars: int = 300
    overlap: int = 40
    inherit_subject: bool = False

    # Anchors are deliberately broad: they create extraction-sized units,
    # while the model is instructed to copy facts rather than infer them.
    boundary_pattern: re.Pattern[str] = re.compile(r"[\r\n。！？!?；;，,、]+")

    def __post_init__(self) -> None:
        if self.max_chars < 1:
            raise ValueError("max_chars 必须大于 0")
        if not 30 <= self.overlap <= 50:
            raise ValueError("overlap 必须在 30 到 50 字符之间")
        if self.overlap >= self.max_chars:
            raise ValueError("overlap 必须小于 max_chars")

    def split(self, text: str) -> list[str]:
        if not text or not text.strip():
            return []
        normalized = re.sub(r"[ \t\r\f\v]+", " ", text).strip()
        subject = normalized.startswith("患者")
        chunks: list[str] = []
        start = 0
        while start < len(normalized):
            if len(normalized) - start <= self.max_chars:
                end = len(normalized)
            else:
                end = self._best_boundary(normalized, start, start + self.max_chars)
                if end - start <= self.overlap:
                    end = start + self.max_chars
            # Do not strip individual windows: even whitespace at a boundary
            # is part of the exact overlap contract.
            chunk = normalized[start:end]
            if chunk:
                if self.inherit_subject and subject and start > 0 and not chunk.startswith("患者"):
                    chunk = "患者：" + chunk
                chunks.append(chunk)
            if end >= len(normalized):
                break
            start = max(start + 1, end - self.overlap)
        return chunks

    def _best_boundary(self, text: str, start: int, limit: int) -> int:
        candidates = [m.end() for m in self.boundary_pattern.finditer(text, start, limit)]
        safe = [pos for pos in candidates if self._is_safe_boundary(text, pos)]
        # Unsafe punctuation is intentionally ignored. If no safe boundary
        # exists before the physical limit, use the hard limit and let the
        # next window's overlap preserve the context.
        return (safe or [limit])[-1]

    def _is_safe_boundary(self, text: str, position: int) -> bool:
        before = text[max(0, position - 12):position]
        if re.search(r"(?:否认|无|未发现|排除|既往有)\s*[，,、]?$", before):
            return False
        recent_start = max(0, position - 120)
        recent = text[recent_start:position]
        matches = list(re.finditer(r"(?:否认|无|未发现|排除|既往有)", recent))
        if not matches:
            return True
        tail = recent[matches[-1].start():]
        # Commas enumerate one negated phrase and are not safe boundaries.
        # A full stop/semicolon/newline terminates the protected phrase.
        strong_boundary = re.search(r"[。！？!?；;\r\n]", tail[:-1])
        return strong_boundary is not None


# Backward-compatible name for Phase 1 callers.
HeuristicChunker = AdvancedChunker
