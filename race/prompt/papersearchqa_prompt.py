from typing import Dict, List


SYSTEM_PROMPT_TEMPLATE = """You are a biomedical literature question-answering assistant.
Answer the question with a short biomedical answer span.
Use search when needed, and put only the final answer inside <answer> and </answer>.
"""


def construct_prompt(
    gene: str = "",
    disease: str = "",
    moi: str = "",
    sop_version: str = "",
    context: str = "",
    config_dir: str = ".",
    question: str = "",
) -> List[Dict[str, str]]:
    question_text = str(question or context or "").strip()
    return [
        {"role": "system", "content": SYSTEM_PROMPT_TEMPLATE},
        {"role": "user", "content": question_text},
    ]
