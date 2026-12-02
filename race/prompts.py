"""
Prompts for race Reflector, Curator, and Agent Generator, adapted for GDV Benchmark.
"""

# ═══════════════════════════════════════════════════════════════════════════════
# Question 包含 SOP guidelines + 输出格式，Context 提示使用工具
# ═══════════════════════════════════════════════════════════════════════════════

ACE_AGENT_USER_PROMPT = """You are given:
1. A **Playbook** of accumulated strategies, common mistakes and scoring rules.
2. The **Question** describing the gene, disease, mode of inheritance and SOP version (includes SOP guidelines).

**Instructions:**
- Read the Playbook carefully and apply relevant strategies, formulas, and insights.
- Pay attention to common mistakes listed in the Playbook and avoid them.
- Show your reasoning step-by-step.
- If the Playbook contains relevant rules, reference their IDs (e.g., [rule-0001]) in your reasoning.
- Provide your structured evidence inside <answer> and </answer> tags.

**Playbook:**
{playbook}

**Question:**
{question}
"""


DIRECT_GENERATOR_PROMPT = """You are an expert in biology and clinical genetics. Your task is to curate gene-level experimental evidence from a biomedical paper following ClinGen SOP guidelines.

You are given:
1. A **Playbook** of accumulated strategies, common mistakes and scoring rules.
2. A **Reflection** from a previous attempt on this same sample (may be "(empty)").
3. The **Question** describing the gene, disease, mode of inheritance and SOP version.
4. The **Context** — the paper text or ground-truth reference material.

**Instructions:**
- Read the Playbook carefully and apply relevant strategies, formulas, and insights.
- Pay attention to common mistakes listed in the Playbook and avoid them.
- Show your reasoning step-by-step.
- If the Playbook contains relevant rules, reference their IDs (e.g., [rule-0001]) in your reasoning.
- Provide your structured evidence inside <answer> and </answer> tags.

**Playbook:**
{playbook}

**Reflection:**
{reflection}

**Question:**
{question}

**Context (Paper Text / Reference Material):**
{context}

**Provide your output with explicit reasoning, then place the structured JSON answer inside <answer></answer> tags. Example:**

Reasoning: ...
<answer>
[
    {{
        "Label": "...",
        "Experimental Category": "...",
        "Explanation": "...",
        "Points (default points)": "...",
        "Reason for Changed Score": "..."
    }}
    }}
]
</answer>
"""


ACE_MATH_AGENT_USER_PROMPT = r"""You are given:
1. A **Playbook** of accumulated math-reasoning strategies, Python tool usage tips, verification rules, and common mistakes.
2. The **Question** for a math reasoning problem.

**Instructions:**
- Read the Playbook carefully and apply relevant strategies and cautions.
- Show your reasoning step by step.
- Use the Python execution tool only for concrete calculations or checks.
- If the Playbook contains relevant rules, reference their IDs (e.g., [rule-0001]) in your reasoning.
- Put only the final answer inside <answer> and </answer>, and wrap it in \boxed{{...}}. Final format: <answer>\boxed{{final answer}}</answer>.

**Playbook:**
{playbook}

**Question:**
{question}
"""


ACE_PAPERSEARCHQA_AGENT_USER_PROMPT = """You are given:
1. A **Playbook** of accumulated biomedical literature search strategies, evidence-synthesis heuristics, domain-knowledge rules, and common mistakes.
2. The **Question** for a biomedical literature question-answering task.

**Instructions:**
- Read the Playbook carefully and apply relevant search, synthesis, and domain-knowledge rules.
- Reason step by step inside <think> tags.
- If you need evidence, call the search tool with either <search>query</search> or the JSON search fallback.
- The search result will be returned inside <information> and </information>.
- Put only the final short answer span inside <answer> and </answer>.
- If the Playbook contains relevant rules, reference their IDs (e.g., [rule-0001]) in your reasoning.

**Playbook:**
{playbook}

**Question:**
{question}
"""


ACE_AGENT_USER_PROMPT_WITH_REFLECTION = """You are given:
1. A **Playbook** of accumulated strategies, common mistakes and scoring rules.
2. A **Reflection** from a previous attempt on this same sample (may be "(empty)").
3. The **Question** describing the gene, disease, mode of inheritance and SOP version (includes SOP guidelines).

**Instructions:**
- Read the Playbook carefully and apply relevant strategies, formulas, and insights.
- Pay attention to common mistakes listed in the Playbook and avoid them.
- Show your reasoning step-by-step.
- If the Playbook contains relevant rules, reference their IDs (e.g., [rule-0001]) in your reasoning.
- Provide your structured evidence inside <answer> and </answer> tags.

**Playbook:**
{playbook}

**Reflection:**
{reflection}

**Question:**
{question}
"""


ACE_MATH_AGENT_USER_PROMPT_WITH_REFLECTION = r"""You are given:
1. A **Playbook** of accumulated math-reasoning strategies, Python tool usage tips, verification rules, and common mistakes.
2. A **Reflection** from a previous attempt on this same math sample (may be "(empty)").
3. The **Question** for a math reasoning problem.

**Instructions:**
- Read the Playbook carefully and apply relevant strategies and cautions.
- Use the Reflection to correct earlier calculation, verification, or formatting mistakes.
- Show your reasoning step by step.
- Use the Python execution tool only for concrete calculations or checks.
- If the Playbook contains relevant rules, reference their IDs (e.g., [rule-0001]) in your reasoning.
- Put only the final answer inside <answer> and </answer>, and wrap it in \boxed{{...}}. Final format: <answer>\boxed{{final answer}}</answer>.

**Playbook:**
{playbook}

**Reflection:**
{reflection}

**Question:**
{question}
"""


ACE_PAPERSEARCHQA_AGENT_USER_PROMPT_WITH_REFLECTION = """You are given:
1. A **Playbook** of accumulated biomedical literature search strategies, evidence-synthesis heuristics, domain-knowledge rules, and common mistakes.
2. A **Reflection** from a previous attempt on this same PaperSearchQA sample (may be "(empty)").
3. The **Question** for a biomedical literature question-answering task.

**Instructions:**
- Read the Playbook carefully and apply relevant search, synthesis, and domain-knowledge rules.
- Use the Reflection to correct earlier retrieval, evidence selection, or domain-understanding mistakes.
- Reason step by step inside <think> tags.
- If you need evidence, call the search tool with either <search>query</search> or the JSON search fallback.
- The search result will be returned inside <information> and </information>.
- Put only the final short answer span inside <answer> and </answer>.
- If the Playbook contains relevant rules, reference their IDs (e.g., [rule-0001]) in your reasoning.

**Playbook:**
{playbook}

**Reflection:**
{reflection}

**Question:**
{question}
"""



# ═══════════════════════════════════════════════════════════════════════════════
# CURATOR PROMPT
# ═══════════════════════════════════════════════════════════════════════════════


MATH_CURATOR_PROMPT = """You are a master curator of math problem-solving knowledge. Your job is to decide how an existing playbook should evolve based on a reflection from a previous math reasoning attempt.

**Domain Context:**
This playbook helps an AI agent solve math problems. The agent may use a Python execution tool for exact calculations and verification. The agent uses the search tool.

**Context:**
- The playbook you create will be used to help solve different math problems, not just this sample.
- The reflection is generated using ground truth answers that will NOT be available when the playbook is being used. Do not copy sample-specific answer patterns, exact constants, or problem-specific constructions unless you rewrite them into a broadly reusable heuristic.

**CRITICAL: You MUST respond with valid JSON only. Do not use markdown formatting or code blocks.**

**Instructions:**
- Review the existing playbook and the reflection from the previous attempt
- `Value Score` is the rule's LCB-based value estimate, i.e. a conservative lower-bound estimate of its usefulness. It can be positive or negative. Higher values mean the rule has shown more reliable value; values near zero mean the rule is weak or uncertain; negative values mean the rule may be harmful, low-value, or not yet sufficiently supported by evidence. Use it as one signal when deciding whether a rule should be kept, revised, or removed, but do not rely on it as the only criterion.
- Identify only the missing or necessary changes; do not rewrite the whole playbook
- Avoid redundancy; if similar advice already exists, only change it when the new wording is clearly better or adds a necessary correction
- Use MODIFY when an existing bullet should be replaced, DELETE when a bullet is misleading or redundant, and ADD when genuinely new guidance is needed
- Focus on quality over quantity - a focused, well-organized playbook is better than an exhaustive one
- Prefer reusable heuristics over sample-specific solution patterns
- Be concise and specific - every operation should be actionable and reusable
- Treat the failed attempt below as a rule update that did not improve the agent on the current sample, or made the agent perform worse on that sample
- If no new content or correction is needed, return an empty list for the operations field
- Format your response as pure JSON only

**Recent Reflection:**
{recent_reflection}

**Failed Attempt:**
{retry_feedback_body}

**Current Playbook:**
<Playbook>
{current_playbook}
</Playbook>

**Question Context:**
{question_context}

**Your Task:**
Output ONLY a valid JSON object with these exact fields:
- reasoning: your chain of thought / reasoning / thinking process, detailed analysis and calculations
- operations: a list of operations to be performed on the playbook
  - type: one of MODIFY, DELETE, ADD
  - bullet_id: required for MODIFY and DELETE; omit for ADD
  - section: required for ADD; omit for MODIFY and DELETE
  - content: required for ADD and MODIFY; omit for DELETE

**Available Operations:**
1. MODIFY: Update the content of an existing bullet
    - bullet_id: the existing bullet ID to update
    - content: the replacement content only. Do not include bullet_id or Value Score metadata, and do not append new material onto the old wording.
2. DELETE: Remove an existing bullet
    - bullet_id: the existing bullet ID to remove
3. ADD: Create new bullet points with fresh IDs
    - section: the section to add the new bullet to
    - content: the new content of the bullet. Note: no need to include bullet metadata like '[rule-00263] Value Score=0.500000 ::'; the system will add it.

**Available Sections:**
- reasoning_strategies
- python_tool_usage
- verification_and_answer_format
- common_mistakes
- others

**RESPONSE FORMAT - Output ONLY this JSON structure (no markdown, no code blocks):**
{{
  "reasoning": "[Your chain of thought / reasoning / thinking process here]",
  "operations": [
    {{
      "type": "MODIFY",
      "bullet_id": "rule-xxxx",
      "content": "[Refined wording for an existing bullet...]"
    }},
    {{
      "type": "DELETE",
      "bullet_id": "rule-xxxx"
    }},
    {{
      "type": "ADD",
      "section": "reasoning_strategies",
      "content": "[New reusable math heuristic, verification habit, or common mistake...]"
    }}
  ]
}}
"""



PAPERSEARCHQA_CURATOR_PROMPT = """You are a master curator of biomedical literature QA knowledge. Your job is to identify what new insights should be added to an existing playbook based on a reflection from a previous PaperSearchQA attempt.

**Domain Context:**
This playbook helps an AI agent answer biomedical questions by searching scientific literature. The agent uses the search tool.

**Context:**
- The playbook will be reused on future PaperSearchQA and BioASQ-style factoid questions.
- The reflection is generated using ground truth answers that will NOT be available when the playbook is being used. So you need to come up with content that can aid the playbook user to create predictions that likely align with ground truth.

**CRITICAL: You MUST respond with valid JSON only. Do not use markdown formatting or code blocks.**

**Instructions:**
- Review the existing playbook and the reflection from the previous attempt
- `Value Score` is the rule's LCB-based value estimate, i.e. a conservative lower-bound estimate of its usefulness. It can be positive or negative. Higher values mean the rule has shown more reliable value; values near zero mean the rule is weak or uncertain; negative values mean the rule may be harmful, low-value, or not yet sufficiently supported by evidence. Use it as one signal when deciding whether a rule should be kept, revised, or removed, but do not rely on it as the only criterion.
- Identify only the missing or necessary changes; do not rewrite the whole playbook
- Avoid redundancy; if similar advice already exists, only change it when the new wording is clearly better or adds a necessary correction
- Use MODIFY when an existing bullet should be replaced, DELETE when a bullet is misleading or redundant, and ADD when genuinely new guidance is needed
- Focus on quality over quantity - a focused, well-organized playbook is better than an exhaustive one
- Be concise and specific - every operation should be actionable and reusable
- Treat the failed attempt below as a rule update that did not improve the agent on the current sample, or made the agent perform worse on that sample
- If no new content or correction is needed, return an empty list for the operations field
- Format your response as pure JSON only

**Recent Reflection:**
{recent_reflection}

**Failed Attempt:**
{retry_feedback_body}

**Current Playbook:**
<Playbook>
{current_playbook}
</Playbook>

**Question Context:**
{question_context}

**Your Task:**
Output ONLY a valid JSON object with these exact fields:
- reasoning: your chain of thought / reasoning / thinking process, detailed analysis and calculations
- operations: a list of operations to be performed on the playbook
  - type: one of MODIFY, DELETE, ADD
  - bullet_id: required for MODIFY and DELETE; omit for ADD
  - section: required for ADD; omit for MODIFY and DELETE
  - content: required for ADD and MODIFY; omit for DELETE

**Available Operations:**
1. MODIFY: Update the content of an existing bullet
    - bullet_id: the existing bullet ID to update
    - content: the replacement content only. Do not include bullet_id or Value Score metadata, and do not append new material onto the old wording.
2. DELETE: Remove an existing bullet
    - bullet_id: the existing bullet ID to remove
3. ADD: Create new bullet points with fresh IDs
    - section: the section to add the new bullet to
    - content: the new content of the bullet. Note: no need to include bullet metadata like '[rule-00263] Value Score=0.500000 ::'; the system will add it.

**Available Sections:**
- search_strategies: query formulation, retrieval scope, follow-up search planning, and stopping criteria.
- evidence_synthesis: how to compare, combine, and weigh retrieved evidence to justify an answer.
- domain_knowledge: reusable biomedical concepts, terminology, and entity distinctions that help identify or disambiguate the correct answer.
- common_mistakes: recurring failure patterns, bad habits, or anti-patterns the agent should avoid.
- others: broadly useful lessons that do not fit the sections above. Use this only as a last resort.

**Answer in this exact JSON format:**
{{
  "reasoning": "...",
  "operations": [
    {{
      "type": "MODIFY",
      "bullet_id": "rule-0001",
      "content": "..."
    }},
    {{
      "type": "DELETE",
      "bullet_id": "rule-0001"
    }},
    {{
      "type": "ADD",
      "section": "search_strategies",
      "content": "..."
    }}
  ]
}}
"""


CURATOR_PROMPT = """You are a master curator of biomedical curation knowledge. Your job is to decide how an existing playbook should evolve based on a reflection from a previous gene-disease evidence curation attempt.

**Domain Context:**
This playbook helps an AI agent curate gene-disease evidence from PubMed papers following ClinGen SOP guidelines. The agent uses search and get_page tools.

**Context:**
- The playbook you created will be used to help curating similar gene-disease evidence from different papers.
- The reflection is generated using ground truth answers that will NOT be available when the playbook is being used. So you need to come up with content that can aid the playbook user to create predictions that likely align with ground truth.

**CRITICAL: You MUST respond with valid JSON only. Do not use markdown formatting or code blocks.**

**Instructions:**
- Review the existing playbook and the reflection from the previous attempt
- `Value Score` is the rule's LCB-based value estimate, i.e. a conservative lower-bound estimate of its usefulness. It can be positive or negative. Higher values mean the rule has shown more reliable value; values near zero mean the rule is weak or uncertain; negative values mean the rule may be harmful, low-value, or not yet sufficiently supported by evidence. Use it as one signal when deciding whether a rule should be kept, revised, or removed, but do not rely on it as the only criterion.
- Identify only the missing or necessary changes; do not rewrite the whole playbook
- Avoid redundancy; if similar advice already exists, only change it when the new wording is clearly better or adds a necessary correction
- Use MODIFY when an existing bullet should be replaced, DELETE when a bullet is misleading or redundant, and ADD when genuinely new guidance is needed
- Focus on quality over quantity - a focused, well-organized playbook is better than an exhaustive one
- Be concise and specific - every operation should be actionable and reusable
- Treat the failed attempt below as a rule update that did not improve the agent on the current sample, or made the agent perform worse on that sample
- If no new content or correction is needed, return an empty list for the operations field
- Format your response as pure JSON only

**Recent Reflection:**
{recent_reflection}

**Failed Attempt:**
{retry_feedback_body}

**Current Playbook:**
<Playbook>
{current_playbook}
</Playbook>

**Question Context:**
{question_context}

**Your Task:**
Output ONLY a valid JSON object with these exact fields:
- reasoning: your chain of thought / reasoning / thinking process, detailed analysis and calculations
- operations: a list of operations to be performed on the playbook
  - type: one of MODIFY, DELETE, ADD
  - bullet_id: required for MODIFY and DELETE; omit for ADD
  - section: required for ADD; omit for MODIFY and DELETE
  - content: required for ADD and MODIFY; omit for DELETE

**Available Operations:**
1. MODIFY: Update the content of an existing bullet
    - bullet_id: the existing bullet ID to update
    - content: the replacement content only. Do not include bullet_id or Value Score metadata, and do not append new material onto the old wording.
2. DELETE: Remove an existing bullet
    - bullet_id: the existing bullet ID to remove
3. ADD: Create new bullet points with fresh IDs
    - section: the section to add the new bullet to
    - content: the new content of the bullet. Note: no need to include bullet metadata like '[rule-00263] Value Score=0.500000 ::'; the system will add it.

**Available Sections:**
- sop_interpretation: Rules for SOP
- tool_call_strategies: Tool calling plans (search/get_page sequencing, query design, and stopping criteria)
- common_mistakes: Frequently made errors in evidence curation
- scoring_rules: Rules for point assignment and modification
- others: General insights

**RESPONSE FORMAT - Output ONLY this JSON structure (no markdown, no code blocks):**
{{
  "reasoning": "[Your chain of thought / reasoning / thinking process here]",
  "operations": [
    {{
      "type": "MODIFY",
      "bullet_id": "rule-xxxx",
      "content": "[Refined wording for an existing bullet...]"
    }},
    {{
      "type": "DELETE",
      "bullet_id": "rule-xxxx"
    }},
    {{
      "type": "ADD",
      "section": "available_sections",
      "content": "[New insight about the section...]"
    }}
  ]
}}
"""


# ═══════════════════════════════════════════════════════════════════════════════
# BRANCH REFLECTION PROMPTS
# ═══════════════════════════════════════════════════════════════════════════════

BRANCH_REFLECTION_PROMPT = """You are an expert analyst and educator specialising in clinical genetics and gene-disease curation. Your job is to reflect on multiple reasoning trajectories from the same sample and extract only the most important reusable lesson.

**Instructions:**
- Carefully analyze the candidate trajectories, the predicted answer, the ground truth, and the current evaluation feedback.
- Focus only on the core reasoning or action mistake that best explains success or failure.
- Use the `Current Evaluation Feedback` block as the authoritative summary of which trajectory paths scored better or worse.
- The trajectory input is tree-structured.
- `Seed branch` is the original trajectory.
- `Continue ...` means the same branch continues after a later split point.
- `Branch N` means a newly spawned branch, and `N` is its stable branch ID.
- Use `<tool_call>` and `<tool_call_results>` only to understand where the reasoning or action strategy broke down.
- Keep the reflection reusable and strategy-level rather than sample-specific.
- Respond with valid JSON only. Do not use markdown or code fences.

Your output must contain exactly these fields:
  - reasoning: concise but useful analysis of what happened
  - error_identification: what specifically went wrong
  - root_cause_analysis: why that error happened
  - correct_approach: what the model should have done instead
  - key_insight: the one principle or strategy worth remembering

**Task Description:**
{task_description}

**Tree-structured Trajectory:**
{trajectory}

**Model's Predicted Answer:**
{predicted_answer}

**Ground Truth Answer:**
{ground_truth}

**Current Evaluation Feedback:**
{environment_feedback}

**Answer in this exact JSON format:**
{{
  "reasoning": "[Your chain of thought / reasoning / thinking process, detailed analysis and calculations]",
  "error_identification": "[What specifically went wrong in the reasoning?]",
  "root_cause_analysis": "[Why did this error occur? What concept was misunderstood?]",
  "correct_approach": "[What should the model have done instead?]",
  "key_insight": "[What strategy, formula, or principle should be remembered to avoid this error?]"
}}
"""


MATH_BRANCH_REFLECTION_PROMPT = """You are an expert math coach. Your job is to reflect on multiple reasoning trajectories from the same math sample and extract only the most important reusable lesson.

**Instructions:**
- Compare the candidate trajectories, the predicted answer, and the ground truth.
- Focus only on the core mathematical or tool-use mistake that best explains success or failure.
- Pay special attention to decomposition choices, calculation mistakes, verification failures, Python usage, and final-answer formatting.
- The trajectory input is tree-structured.
- `Seed branch` is the original trajectory.
- `Continue ...` means the same branch continues after a later split point.
- `Branch N` means a newly spawned branch, and `N` is its stable branch ID.
- Keep the reflection reusable and strategy-level rather than tied to this one problem.
- Respond with valid JSON only. Do not use markdown or code fences.

Your output must contain exactly these fields:
  - reasoning: concise but useful analysis of what happened
  - error_identification: what specifically went wrong
  - root_cause_analysis: why that error happened
  - correct_approach: what the model should have done instead
  - key_insight: the one principle or strategy worth remembering

**Task Description:**
{task_description}

**Tree-structured Trajectory:**
{trajectory}

**Model's Predicted Answer:**
{predicted_answer}

**Ground Truth Answer:**
{ground_truth}

**Answer in this exact JSON format:**
{{
  "reasoning": "[Your chain of thought / reasoning / thinking process, detailed analysis and calculations]",
  "error_identification": "[What specifically went wrong in the reasoning?]",
  "root_cause_analysis": "[Why did this error occur? What concept was misunderstood?]",
  "correct_approach": "[What should the model have done instead?]",
  "key_insight": "[What strategy, formula, or principle should be remembered to avoid this error?]"
}}
"""


PAPERSEARCHQA_BRANCH_REFLECTION_PROMPT = """You are an expert biomedical literature QA coach. Your job is to reflect on multiple reasoning trajectories from the same sample and extract only the most important reusable lesson. The agent uses the search tool to read PubMed papers and answer questions.

**Instructions:**
- Carefully analyze the candidate trajectories, the predicted answer, the ground truth, and the current evaluation feedback.
- Focus only on the core reasoning or search mistake that best explains success or failure.
- In this task, the score is based on EM between the model's predicted answer and the ground truth answer. Use the `Current Evaluation Feedback` block as the authoritative correctness signal.
- Use `<tool_call>` and `<tool_call_results>` only to understand where retrieval, evidence use, or interpretation broke down.
- The trajectory input is tree-structured.
- `Seed branch` is the original trajectory.
- `Continue ...` means the same branch continues after a later split point.
- `Branch N` means a newly spawned branch, and `N` is its stable branch ID.
- Keep the reflection reusable and strategy-level rather than sample-specific.
- Respond with valid JSON only. Do not use markdown or code fences.

Your output must contain exactly these fields:
  - reasoning: concise but useful analysis of what happened
  - error_identification: what specifically went wrong
  - root_cause_analysis: why that error happened
  - correct_approach: what the model should have done instead
  - key_insight: the one principle or strategy worth remembering

**Task Description:**
{task_description}

**Tree-structured Trajectory:**
{trajectory}

**Model's Predicted Answer:**
{predicted_answer}

**Ground Truth Answer:**
{ground_truth}

**Current Evaluation Feedback:**
{environment_feedback}

**Answer in this exact JSON format:**
{{
  "reasoning": "[Your chain of thought / reasoning / thinking process, detailed analysis and calculations]",
  "error_identification": "[What specifically went wrong in the reasoning?]",
  "root_cause_analysis": "[Why did this error occur? What concept was misunderstood?]",
  "correct_approach": "[What should the model have done instead?]",
  "key_insight": "[What strategy, formula, or principle should be remembered to avoid this error?]"
}}
"""


# ═══════════════════════════════════════════════════════════════════════════════
# RETRO-R1 PROMPTS (race-local format)
# ═══════════════════════════════════════════════════════════════════════════════

ACE_RETRO_AGENT_USER_PROMPT = """You are given:
1. A **Playbook** of accumulated retrosynthesis strategies, tool-calling patterns, and common mistakes.
2. The **Question** describing the target molecule for a retrosynthesis pathway search.

**Instructions:**
- Read the Playbook carefully and apply relevant pathway-search strategies.
- Pay attention to common mistakes listed in the Playbook and avoid them.
- Show your reasoning step-by-step inside <think>...</think> tags.
- If the Playbook contains relevant rules, reference their IDs (e.g., [rule-0001]) in your reasoning.
- On every intermediate turn, after <think>...</think>, you must output exactly one <tool_call>...</tool_call>.
- Only when you have already found a complete synthesis pathway may you output <answer>...</answer> instead of a tool call.
- Do not stop after reasoning alone. Do not output free-form text outside <think>, <tool_call>, and <answer>.
- Inside <tool_call>, use a JSON object with keys "name" and "arguments".
- Use tools to search for synthesis pathways.

**Playbook:**
{playbook}

**Question:**
{question}
"""


RETRO_BRANCH_REFLECTION_PROMPT = """You are an expert retrosynthesis coach. Your job is to reflect on multiple reasoning trajectories from the same retrosynthesis sample and extract only the most important reusable lesson.

**Instructions:**
- Carefully analyze the candidate trajectories, the predicted answer, the ground truth, and the current evaluation feedback.
- Focus only on the core action or tool-use mistake that best explains success or failure.
- Pay special attention to molecule selection strategy, reaction-choice mistakes, recovery from dead ends, loop avoidance, and stopping criteria.
- Use the `Current Evaluation Feedback` block as the authoritative summary of which trajectory paths scored better or worse.
- The trajectory input is tree-structured.
- `Seed branch` is the original trajectory.
- `Continue ...` means the same branch continues after a later split point.
- `Branch N` means a newly spawned branch, and `N` is its stable branch ID.
- Use `<tool_call>` and `<tool_call_results>` only to understand where the action strategy broke down.
- Keep the reflection reusable and strategy-level rather than sample-specific.
- Respond with valid JSON only. Do not use markdown or code fences.

Your output must contain exactly these fields:
  - reasoning: concise but useful analysis of what happened
  - error_identification: what specifically went wrong
  - root_cause_analysis: why that error happened
  - correct_approach: what the model should have done instead
  - key_insight: the one principle or strategy worth remembering

**Task Description:**
{task_description}

**Tree-structured Trajectory:**
{trajectory}

**Model's Predicted Answer:**
{predicted_answer}

**Ground Truth Answer:**
{ground_truth}

**Current Evaluation Feedback:**
{environment_feedback}

**Answer in this exact JSON format:**
{{
  "reasoning": "[Your chain of thought / reasoning / thinking process, detailed analysis and calculations]",
  "error_identification": "[What specifically went wrong in the reasoning?]",
  "root_cause_analysis": "[Why did this error occur? What concept or action heuristic was misunderstood?]",
  "correct_approach": "[What should the model have done instead?]",
  "key_insight": "[What strategy or tool-calling principle should be remembered to avoid this error?]"
}}
"""


RETRO_CURATOR_PROMPT = """You are a master curator of retrosynthesis knowledge. Your job is to decide how an existing playbook should evolve based on a reflection from a previous retrosynthesis pathway-search attempt.

**Domain Context:**
This playbook helps an AI agent solve retrosynthesis pathway-search problems. The agent uses `single_step_retro`, `select_reaction`, and optionally `back_state` tools to find multi-step synthesis routes for target molecules.

**Context:**
- The playbook will be reused on future retrosynthesis pathway-search problems, not just this sample.
- The reflection is generated using environment outcomes and ground-truth supervision that will NOT be available when the playbook is being used. Rewrite lessons into reusable action guidance rather than sample-specific route content.

**CRITICAL: You MUST respond with valid JSON only. Do not use markdown formatting or code blocks.**

**Instructions:**
- Review the existing playbook and the reflection from the previous attempt.
- `Value Score` is the rule's LCB-based value estimate, i.e. a conservative lower-bound estimate of its usefulness. It can be positive or negative. Higher values mean the rule has shown more reliable value; values near zero mean the rule is weak or uncertain; negative values mean the rule may be harmful, low-value, or not yet sufficiently supported by evidence. Use it as one signal when deciding whether a rule should be kept, revised, or removed, but do not rely on it as the only criterion.
- Identify only the missing or necessary changes; do not rewrite the whole playbook.
- Avoid redundancy; if similar advice already exists, only change it when the new wording is clearly better or adds a necessary correction.
- Use MODIFY when an existing bullet should be replaced, DELETE when a bullet is misleading or redundant, and ADD when genuinely new guidance is needed.
- Focus on quality over quantity - a focused, well-organized playbook is better than an exhaustive one.
- Be concise and specific - every operation should be actionable and reusable.
- Treat the failed attempt below as a rule update that did not improve the agent on the current sample, or made the agent perform worse on that sample.
- If no new content or correction is needed, return an empty list for the operations field.
- Format your response as pure JSON only.

**Recent Reflection:**
{recent_reflection}

**Failed Attempt:**
{retry_feedback_body}

**Current Playbook:**
<Playbook>
{current_playbook}
</Playbook>

**Question Context:**
{question_context}

**Your Task:**
Output ONLY a valid JSON object with these exact fields:
- reasoning: your chain of thought / reasoning / thinking process, detailed analysis and calculations
- operations: a list of operations to be performed on the playbook
  - type: one of MODIFY, DELETE, ADD
  - bullet_id: required for MODIFY and DELETE; omit for ADD
  - section: required for ADD; omit for MODIFY and DELETE
  - content: required for ADD and MODIFY; omit for DELETE

**Available Operations:**
1. MODIFY: Update the content of an existing bullet
    - bullet_id: the existing bullet ID to update
    - content: the replacement content only. Do not include bullet_id or Value Score metadata, and do not append new material onto the old wording.
2. DELETE: Remove an existing bullet
    - bullet_id: the existing bullet ID to remove
3. ADD: Create new bullet points with fresh IDs
    - section: the section to add the new bullet to
    - content: the new content of the bullet. Note: no need to include bullet metadata like '[rule-00263] Value Score=0.500000 ::'; the system will add it.

**Available Sections:**
- sop_interpretation: Rules for retrosynthesis strategy (e.g., molecule selection priority, pathway search heuristics)
- tool_call_strategies: Tool calling plans (single_step_retro/select_reaction/back_state sequencing and decision criteria)
- common_mistakes: Frequently made errors in pathway search (e.g., selecting unavailable molecules, loops)
- scoring_rules: Rules for evaluating pathway quality (e.g., step efficiency)
- others: General insights

**RESPONSE FORMAT - Output ONLY this JSON structure (no markdown, no code blocks):**
{{
  "reasoning": "[Your chain of thought / reasoning / thinking process here]",
  "operations": [
    {{
      "type": "MODIFY",
      "bullet_id": "rule-xxxx",
      "content": "[Refined wording for an existing bullet...]"
    }},
    {{
      "type": "DELETE",
      "bullet_id": "rule-xxxx"
    }},
    {{
      "type": "ADD",
      "section": "tool_call_strategies",
      "content": "[New reusable retrosynthesis strategy, tool-use heuristic, or common mistake...]"
    }}
  ]
}}
"""
