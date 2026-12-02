import json
import os
from typing import List, Dict

SYSTEM_PROMPT_TEMPLATE = """You are an expert in biology and clinical genetics. Your task is to curate Gene-level experimental evidence that support the gene-disease relationship from a given paper. You will be given a gene, disease, mode of inheritance, and a paper, and you will be asked to curate structured evidence from this paper.
"""

SOP_PROMPT_TEMPLATE = """GUIDELINES AND SCORING CRITERIA ({sop_version}):
{scoring_guidelines}

You MUST provide your structured evidence inside <answer> and </answer>. Example:
<answer>
[
    {
        "Label": "Proband 1",
        "Experimental Category": "Your classification here",
        "Explanation": "Your explanation for the category",
        "Points (default points)": "...",
        "Reason for Changed Score": "Your reason if applicable"
    }
]
</answer>
Note that you may output more than one experimental evidence if the paper contains multiple pieces of evidence that meet the criteria.
"""

USER_INPUT_TEMPLATE = """According to the {sop_version} guidelines above, what gene-level experimental evidence related to the gene **{gene}** and disease **{disease}** (Mode of Inheritance: {mode_of_inheritance}) can be found in this paper? For each piece of experimental evidence found, provide the structured output including Experimental Category, Explanation, Points, and Reason for Changed Score if applicable.
"""

def load_sop_config(sop_version: str, config_dir: str = ".") -> Dict:
    """load SOP from .md file (fallback to .json for backward compatibility)"""
    # Prefer .md format
    md_filepath = os.path.join(config_dir, f"{sop_version}.md")
    if os.path.exists(md_filepath):
        with open(md_filepath, 'r', encoding='utf-8') as f:
            return {"guidelines_content": f.read()}
    
    # Fallback to .json
    json_filepath = os.path.join(config_dir, f"{sop_version}.json")
    if not os.path.exists(json_filepath):
        print(f"Warning: {md_filepath} and {json_filepath} not found.")
        return {}
        
    with open(json_filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def format_genetic_guidelines(config: Dict) -> str:
    return config.get("guidelines_content", "Error: No guidelines content found in SOP configuration.")

def construct_prompt(gene, disease, moi, sop_version, context, config_dir="."):
    """Construct Prompt"""
    sop_config = load_sop_config(sop_version, config_dir)
    guidelines_str = format_genetic_guidelines(sop_config)

    system_content = SYSTEM_PROMPT_TEMPLATE.replace("{sop_version}", sop_version)
    sop_content = SOP_PROMPT_TEMPLATE.replace("{sop_version}", sop_version).replace("{scoring_guidelines}", guidelines_str)
    user_question = USER_INPUT_TEMPLATE.format(
        gene=gene,
        disease=disease,
        mode_of_inheritance=moi,
        sop_version=sop_version,
    )
    
    user_content = sop_content + "\n" + user_question
    
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content}
    ]
    
if __name__ == "__main__":
    # Example usage
    gene = "BRCA1"
    disease = "Breast Cancer"
    moi = "Autosomal Dominant"
    sop_version = "SOP10"
    context = "In this study, we identified several variants in BRCA1 associated with breast cancer..."
    
    prompt = construct_prompt(
        gene,
        disease,
        moi,
        sop_version,
        context,
        config_dir="./GDVbench/sop",
    )
    for message in prompt:
        print(f"{message['role'].upper()}:\n{message['content']}\n")
