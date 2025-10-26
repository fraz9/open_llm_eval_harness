# Stub for future text tasks (toxicity, summarization consistency, etc.)
# Design: return a dict with fields: 'prompts', 'references', 'task_type'
from typing import Any, Dict


def load_text_dataset(name: str) -> Dict[str, Any]:
    raise NotImplementedError("Text dataset loader is a stub. Implement as needed.")
