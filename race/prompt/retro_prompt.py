"""
Prompt constructor for the Retro-R1 retrosynthesis task.

This module follows the same interface as other prompt modules
(e.g. `experimental_evidence_prompt.py`):

    construct_prompt(gene, disease, moi, sop_version, context, config_dir, question)
    → List[Dict[str, str]]   # messages list

The question field in the retro task is the target molecule SMILES
(possibly wrapped in the Retro-R1 instruction template).
"""

from typing import Dict, List

try:
    from retro_r1.retro_prompts import RETRO_SYSTEM_PROMPT
except ImportError:
    RETRO_SYSTEM_PROMPT = """You are a professional organic chemist, skilled at finding pathways to synthesize novel molecules. Given a target molecule, your task is to find a pathway where the target can be eventually synthesized using ingredient molecules, and each step of the pathway is a viable chemical reaction. The maximum number of reaction steps you can use is 30.
You can use the tools provided to you to find the pathway. You can use the tool as many times as you want.
You must first conduct reasoning inside <think>...</think>. Then use the tool call <tool_call>...</tool_call> to call the tool.

Output format for tool call:
<think>
...
</think>
<tool_call>
...
</tool_call>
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
    """Build the initial messages list for the retro task.

    `question` should be the raw question field from the DataFrame row,
    which typically contains the target molecule SMILES or the full
    Retro-R1 instruction.
    """
    question_text = str(question or context or "").strip()
    return [
        {"role": "system", "content": RETRO_SYSTEM_PROMPT},
        {"role": "user", "content": question_text},
    ]
