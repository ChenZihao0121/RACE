import re
import json
import base64
import os
import copy
from typing import Dict, List, Optional, Any, Tuple
from .model import BaseModel, LocalModel, APIModel
import argparse

def colorize_text(text, color='g'):
    """Add color to text output."""
    color_codes = {
        "g": "\033[92m",
        "r": "\033[91m",
        "b": "\033[94m",
        "y": "\033[93m",
        "c": "\033[96m",
        "m": "\033[95m"
    }
    reset_code = "\033[0m"
    color_code = color_codes.get(color, "\033[92m")
    return f"{color_code}{text}{reset_code}"


def extract_tags(text: str, tag: str) -> str:
    """Extract content between tags."""
    pattern = r"<{TAG}>(.*?)</{TAG}>".format(TAG=tag)
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    if tag == 'answer':
        return text.split('<answer>')[-1].strip() if '<answer>' in text else ""
    return ''


def normalize_response_tags(response: str) -> str:
    """Mirror the agent's tag-completion behaviour for partial outputs."""
    response = response or ""
    if "<answer>" in response and "</answer>" not in response:
        response = response + "</answer>"
    if "<tool_call>" in response and "</tool_call>" not in response:
        response = response + "</tool_call>"
    return response


def normalize_tool_call_payload(tool_call_str: str) -> str:
    """Normalize tool_call payload to improve JSON parsing robustness.

    Handles malformed nested tags like:
    <tool_call>\n<tool_call> {...} </tool_call>\n</tool_call>
    and optional markdown fences.
    """
    payload = (tool_call_str or '').strip()
    if not payload:
        return payload

    # Remove accidental nested tool_call tags.
    payload = re.sub(r'</?tool_call>', '', payload, flags=re.IGNORECASE).strip()

    # Remove optional fenced code wrappers.
    payload = re.sub(r'^```(?:json)?\s*', '', payload, flags=re.IGNORECASE)
    payload = re.sub(r'\s*```$', '', payload).strip()

    return payload


TOOL_CALL_JSON_GUIDE = (
    "Use JSON inside <tool_call> tags.\n"
    'Correct search format: <tool_call> {"name": "search", "parameters": {"query": ["keyword1", "keyword2"]}} </tool_call>\n'
    'Correct get_page format: <tool_call> {"name": "get_page", "parameters": {"page": 3, "instruction": "Describe the relevant figure"}} </tool_call>'
)


def build_tool_call_error_message(detail: str) -> str:
    """Build a model-visible tool format/validation error message."""
    detail = (detail or "Invalid tool call format.").strip()
    return (
        "<tool_call_result>\n"
        f"Error: {detail}\n"
        f"{TOOL_CALL_JSON_GUIDE}\n"
        "</tool_call_result>\n"
    )


def append_tool_call_error_message(messages: List[Dict], detail: str) -> None:
    """Append a tool call error message to the current user message."""
    error_text = build_tool_call_error_message(detail)
    for msg in messages:
        if msg['role'] == 'user':
            if isinstance(msg['content'], str):
                msg['content'] = [{'type': 'text', 'text': msg['content']}]
            msg['content'].append({
                'type': 'text',
                'text': error_text
            })
            break


def parse_tool_call_payload(tool_call_str: str) -> Tuple[Optional[str], Dict[str, Any], Optional[str]]:
    """Parse JSON or XML-style tool calls into a normalized structure."""
    normalized_tool_call = normalize_tool_call_payload(tool_call_str)

    try:
        tool_call = json.loads(normalized_tool_call)
        if not isinstance(tool_call, dict):
            return None, {}, "Invalid tool call format."
        tool_name = tool_call.get('name')
        tool_args = tool_call.get('parameters', {})
        if tool_args is None:
            tool_args = {}
        if not isinstance(tool_args, dict):
            return tool_name, {}, "tool_call.parameters must be a JSON object."
        return tool_name, tool_args, None
    except Exception:
        pass

    name_match = re.search(r'<name>(.*?)</name>', tool_call_str, re.DOTALL)
    params_match = re.search(r'<parameters>(.*?)</parameters>', tool_call_str, re.DOTALL)
    if not name_match:
        return None, {}, "Invalid tool call format."

    tool_name = name_match.group(1).strip()
    tool_args: Dict[str, Any] = {}
    params_str = params_match.group(1).strip() if params_match else ""

    if params_str:
        try:
            parsed_params = json.loads(params_str)
            if not isinstance(parsed_params, dict):
                return tool_name, {}, "tool_call.parameters must be a JSON object."
            tool_args = parsed_params
        except json.JSONDecodeError:
            parsed_any = False
            for param_match in re.finditer(r'<(\w+)>(.*?)</\1>', params_str, re.DOTALL):
                parsed_any = True
                param_name = param_match.group(1)
                param_value = param_match.group(2).strip()
                try:
                    tool_args[param_name] = json.loads(param_value)
                except json.JSONDecodeError:
                    tool_args[param_name] = param_value
            if params_str and not parsed_any:
                return tool_name, {}, "Could not parse tool parameters."

    return tool_name, tool_args, None


def validate_tool_call_arguments(tool_name: Optional[str], tool_args: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[str]]:
    """Validate and normalize parsed tool arguments before tool execution."""
    normalized_args = dict(tool_args or {})

    if tool_name == 'search':
        query = normalized_args.get('query', [])
        if isinstance(query, str):
            query = [query]
        if not isinstance(query, list):
            return {}, "search.parameters.query must be a non-empty JSON array of strings."

        cleaned_query = []
        for item in query:
            if item is None:
                continue
            value = str(item).strip()
            if value:
                cleaned_query.append(value)

        if not cleaned_query:
            return {}, "search.parameters.query must be a non-empty JSON array of strings."

        normalized_args['query'] = cleaned_query
        return normalized_args, None

    if tool_name == 'get_page':
        page = normalized_args.get('page')
        instruction = normalized_args.get('instruction', '')

        try:
            page = int(page)
        except (TypeError, ValueError):
            return {}, "get_page.parameters.page must be an integer >= 1."

        instruction = "" if instruction is None else str(instruction).strip()
        if page < 1:
            return {}, "get_page.parameters.page must be an integer >= 1."
        if not instruction:
            return {}, "get_page.parameters.instruction must be a non-empty string."

        normalized_args['page'] = page
        normalized_args['instruction'] = instruction
        return normalized_args, None

    if tool_name == 'fold_memory':
        return normalized_args, None

    return normalized_args, None


def parse_search_query(response: str) -> Optional[Tuple[str, int]]:
    """Parse search query from LLM response. Returns (query, offset) or None."""
    search_match = re.search(r'<search>\s*(.+?)\s*</search>', response, re.DOTALL)
    if search_match:
        query = search_match.group(1).strip()
        offset_match = re.search(r'offset[:\s]*(\d+)', query, re.I)
        offset = int(offset_match.group(1)) if offset_match else 0
        query = re.sub(r'\s*offset[:\s]*\d+\s*', '', query, flags=re.I).strip()
        return (query, offset)
    return None


def parse_answer(response: str) -> Optional[str]:
    """Parse final answer from LLM response."""
    answer_match = re.search(r'<answer>(.*?)</answer>', response, re.DOTALL)
    if answer_match:
        return answer_match.group(1).strip()
    return None

def create_fold_memory_system_prompt() -> str:
    """Create the system prompt for the fold_memory tool."""
    return """You are an intelligent assistant that summarizes previous interactions into a concise summary context.

You will receive a structured list of previous turns, each with:
- Turn number and tool call (search query or page number)
- The tool results returned

Your task: For EACH turn, produce a summary of what was found (or not found).
Use this exact format for each turn:

[Turn N] tool_name(args): summary of key findings or "No relevant results"

Example output:
<summary>
[Turn 0] search('...'): ...
[Turn 1] get_page(...): ...
[Turn 2] tool_name(args): ...
</summary>
"""

def create_tool_system_prompt() -> str:
    """Create the system prompt with the tool definition.

    """
    tool_def = [
       {
            "name": "search",
            "description": "Search for relevant text passages in the document by keywords. Uses AND matching — all keywords must appear. Returns top-5 most relevant text results sorted by relevance. NOTE: This tool only returns text content (including figure/table captions). If you find the captions containing improtant information related to the task, you should check the page image.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of search keywords. ALL keywords must appear in a passage (AND logic). Example: ['agent', 'test'] matches passages containing both words."
                    }
                },
                "required": ["query"]
            }
        },
        {
            "name": "get_page",
            "description": "Get a specific page of the document summarized by a vision model. Use this when you want to understand the visual content (figures, tables, layouts) on a specific page. Provide an instruction to guide what the vision model should focus on.",
            "parameters": {
                "type": "object",
                "properties": {
                    "page": {
                        "type": "integer",
                        "description": "The page number to retrieve (1-indexed, starting from 1)."
                    },
                    "instruction": {
                        "type": "string",
                        "description": "Instruction for the vision model on what to focus on or extract from the page image. E.g., 'Describe the figure and its key findings' or 'Extract all data from the table'."
                    }
                },
                "required": ["page", "instruction"]
            }
        },
        # {
        #     "name": "fold_memory",
        #     "description": "Summarize previous tool calls and results into a concise memory context to reduce history length.",
        # }
    ]
    tool_json = json.dumps(tool_def)

    return """You are an intelligent agent that can curate information and complete the tasks from a paper. The paper do not be given first. You have access to the tools that help your curation and get the paper information. 

## Available tools:
{tool_json}

## Instructions:
- Use <tool_call> tags to call the tools with JSON parameters. E.g., <tool_call> {{"name": "search", "parameters": {{"query": ["keyword1", "keyword2"]}}}} </tool_call>. You can use <tool_call> as many times as your want. 
- If you find no further information needed, you can directly provide the final answer inside <answer> and </answer>, without any tool calls.
- Use <think> tags for reasoning after you get information from the <tool_call_result> tags or before you call the tools.
- Use <answer> tags for your final answer.

Example:
<think> ... </think>
<tool_call> {{"name": "...", "parameters": {{"param1": "value1", "param2": "value2"}}}} </tool_call>
<tool_call_result> ... </tool_call_result>
......
<think> ... </think>
<answer> ... </answer>
""".format(tool_json=tool_json)


# =============================================================================
# DOCUMENT SEARCH TOOL
# =============================================================================

class DocumentSearchTool:
    """Document search tool that searches local paper content using keyword matching."""

    def __init__(self, content_base_dir: str = None):
        self.content_base_dir = content_base_dir

    def search(self, doc_id: str, query: List[str], top_k: int = 5) -> Dict[str, Any]:
        """Search paper content for passages containing the keyword(s).
        
        Uses case-insensitive substring matching with AND logic for multiple keywords.
        Returns all matching results sorted by relevance.
        
        Args:
            doc_id: Document ID
            query: List of keywords, all must match (AND logic)
        """
        if not self.content_base_dir:
            return {"results": [], "total": 0, "error": "content_base_dir not configured"}

        # Remove .pdf extension from doc_id if present (samples.json has .pdf but folder xnames don't)
        doc_id_clean = doc_id.replace('.pdf', '').replace('.PDF', '')

        json_path = os.path.join(
            self.content_base_dir, doc_id_clean, "hybrid_auto", f"{doc_id_clean}_content_list.json"
        )
        if not os.path.exists(json_path):
            return {"results": [], "total": 0, "error": f"Content file not found: {json_path}"}

        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                content_list = json.load(f)

            # Normalize keywords: strip whitespace, lowercase, filter empty
            keywords = [k.strip().lower() for k in query if k.strip()]
            if not keywords:
                return {"results": [], "total": 0, "error": "No valid keywords provided"}

            # Build section ownership map
            section_map = self._build_section_map(content_list)

            # Find all passages containing ALL keywords (AND matching)
            matching_results = []
            for idx, item in enumerate(content_list):
                
                # Get searchable text (includes context for images without caption)
                text = self._extract_text_from_item_with_context(item, content_list, idx, json_path)
                if not text:
                    continue

                # AND matching: text must contain ALL keywords
                if self._keywords_match(text, keywords):
                    # Count total occurrences for ranking
                    count = self._count_keywords(text, keywords)
                    # Get page_idx from item
                    page_idx = item.get('page_idx', -1)
                    matching_results.append({
                        'idx': idx,
                        'count': count,
                        'text': self._extract_text_from_item(item, json_path),  # Display text (not context)
                        'page_idx': page_idx,
                        'item_type': item.get('type', 'unknown'),
                        'section': section_map.get(idx),
                    })

            # Sort by occurrence count (more occurrences = more relevant), then by index
            matching_results.sort(key=lambda x: (-x['count'], x['idx']))
            total_found = len(matching_results)

            # Limit to top_k results
            matching_results = matching_results[:top_k]

            results = []
            returned_idxs = []
            for r in matching_results:
                result = {
                    'type': r['item_type'],
                    'content': r['text'],
                    'count': r['count'],
                    'idx': r['idx'],
                    'page_idx': r['page_idx'],
                    'section': r.get('section'),
                }
                results.append(result)
                returned_idxs.append(r['idx'])

            return {
                "results": results,
                "total": len(results),
                "total_matches": total_found,
                "query": " AND ".join(keywords),  # Show all keywords used
                "doc_id": doc_id,
                "returned_idxs": returned_idxs
            }

        except Exception as e:
            return {"results": [], "total": 0, "error": str(e)}

    def get_page(self, doc_id: str, page_idx: int, img_base_dir: str = "./data/img") -> Dict[str, Any]:
        """Get the page image for a specific page.
        
        Args:
            doc_id: Document ID
            page_idx: Page number (0-indexed)
            img_base_dir: Base directory for page images
            
        Returns:
            Dict with page image path and metadata
        """
        if not self.content_base_dir:
            return {"results": [], "total": 0, "error": "content_base_dir not configured"}

        doc_id_clean = doc_id.replace('.pdf', '').replace('.PDF', '')
        
        # Get max page from content list
        json_path = os.path.join(
            self.content_base_dir, doc_id_clean, "hybrid_auto", f"{doc_id_clean}_content_list.json"
        )
        max_page = -1
        if os.path.exists(json_path):
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    content_list = json.load(f)
                all_pages = set(item.get('page_idx', -1) for item in content_list)
                max_page = max(all_pages) if all_pages else -1
            except:
                pass
        
        # Build page image path: /data/img/{doc_id}/{doc_id}_{page_idx}.jpg
        page_img_path = os.path.join(img_base_dir, doc_id_clean, f"{doc_id_clean}_{page_idx}.jpg")
        
        if not os.path.exists(page_img_path):
            return {
                "results": [],
                "total": 0,
                "page_idx": page_idx,
                "max_page": max_page,
                "doc_id": doc_id,
                "error": f"Page image not found: {page_img_path}"
            }
        
        return {
            "results": [{
                "type": "page_image",
                "img_path": page_img_path,
                "page_idx": page_idx,
            }],
            "total": 1,
            "page_idx": page_idx,
            "max_page": max_page,
            "doc_id": doc_id,
            "returned_idxs": []
        }

    def _normalize_keywords(self, query: str) -> List[str]:
        """Extract keywords from query - just split by spaces, no filtering.
        
        Returns a list of all words from the query.
        Each word must appear in the text for a match (AND logic).
        """
        query = query.strip()
        if not query:
            return []
        
        # Just split by whitespace and keep all non-empty words
        keywords = [w.strip() for w in query.split() if w.strip()]
        return keywords

    def _keywords_match(self, text: str, keywords: List[str]) -> bool:
        """Check if ALL keywords exist in text (AND matching, case-insensitive)."""
        text_lower = text.lower()
        return all(kw.lower() in text_lower for kw in keywords)

    def _count_keywords(self, text: str, keywords: List[str]) -> int:
        """Count total keyword occurrences in text (sum of all keywords)."""
        text_lower = text.lower()
        return sum(text_lower.count(kw.lower()) for kw in keywords)

    def _extract_text_from_item(self, item: Dict, json_path: str) -> str:
        """Extract text from a content item for display.
        
        Supported types:
        - text, title: Plain text content
        - equation: Mathematical formula
        - image: Image with optional caption/footnote
        - image_caption, image_footnote: Standalone caption/footnote
        - table: Table with body, caption, footnote
        - table_caption, table_footnote: Standalone caption/footnote
        - code, algorithm: Code/algorithm blocks with caption and body
        - code_caption: Standalone code caption
        - phonetic: Phonetic annotation
        - ref_text: Reference/citation entry
        - list: List container
        - header, footer, page_number, aside_text, page_footnote: Page elements
        """
        item_type = item.get('type')
        
        # Plain text types
        if item_type in ('text', 'title', 'phonetic', 'ref_text', 
                         'page_footnote', 'aside_text', 'header', 'footer', 'page_number'):
            return item.get('text', '').strip()
        
        # Equation/formula
        elif item_type == 'equation':
            # Equations may have 'text' or 'equation_text' field
            return item.get('text', item.get('equation_text', '')).strip()
        
        # Image with caption/footnote
        elif item_type == 'image':
            caption = ' '.join(item.get('image_caption', [])).strip()
            footnote = ' '.join(item.get('image_footnote', [])).strip()
            parts = [p for p in [caption, footnote] if p]
            return ' '.join(parts) if parts else '[Image]'
        
        # Standalone image caption/footnote
        elif item_type == 'image_caption':
            return ' '.join(item.get('caption', item.get('text', []))).strip() if isinstance(item.get('caption', item.get('text')), list) else item.get('caption', item.get('text', '')).strip()
        elif item_type == 'image_footnote':
            return ' '.join(item.get('footnote', item.get('text', []))).strip() if isinstance(item.get('footnote', item.get('text')), list) else item.get('footnote', item.get('text', '')).strip()
        
        # Table with body/caption/footnote
        elif item_type == 'table':
            body = item.get('table_body', '')
            caption = ' '.join(item.get('table_caption', []))
            footnote = ' '.join(item.get('table_footnote', []))
            return f"{body} {caption} {footnote}".strip()
        
        # Standalone table caption/footnote
        elif item_type == 'table_caption':
            return ' '.join(item.get('caption', item.get('text', []))).strip() if isinstance(item.get('caption', item.get('text')), list) else item.get('caption', item.get('text', '')).strip()
        elif item_type == 'table_footnote':
            return ' '.join(item.get('footnote', item.get('text', []))).strip() if isinstance(item.get('footnote', item.get('text')), list) else item.get('footnote', item.get('text', '')).strip()
        
        # Code/algorithm blocks
        elif item_type in ('code', 'algorithm'):
            caption = ' '.join(item.get('code_caption', [])).strip()
            body = item.get('code_body', '').strip()
            parts = [p for p in [caption, body] if p]
            return ' '.join(parts) if parts else '[Code]'
        
        # Standalone code caption
        elif item_type == 'code_caption':
            return ' '.join(item.get('caption', item.get('text', []))).strip() if isinstance(item.get('caption', item.get('text')), list) else item.get('caption', item.get('text', '')).strip()
        
        # List container - supports both list_items and list_item field names
        elif item_type == 'list':
            items = item.get('list_items', item.get('list_item', []))
            return ' '.join(items).strip() if items else '[List]'
        
        # Fallback: try common text fields
        return item.get('text', item.get('content', '')).strip()

    def _extract_text_from_item_with_context(self, item: Dict, content_list: List[Dict], 
                                              idx: int, json_path: str) -> str:
        """Extract text from item with surrounding context for better matching.
        
        For images/tables without caption, uses nearby text as context for matching.
        """
        item_type = item.get('type')
        base_text = self._extract_text_from_item(item, json_path)
        
        # For images and tables, also include context from nearby items on the same page
        if item_type in ('image', 'table'):
            # Check if we have meaningful text already
            caption = ' '.join(item.get('image_caption', [])).strip() if item_type == 'image' else ''
            footnote = ' '.join(item.get('image_footnote', [])).strip() if item_type == 'image' else ''
            table_caption = ' '.join(item.get('table_caption', [])).strip() if item_type == 'table' else ''
            
            has_caption = bool(caption or footnote or table_caption)
            
            # If no caption, gather context from nearby text items on the same page
            if not has_caption:
                page_idx = item.get('page_idx', -1)
                context_parts = []
                
                # Look at items before and after (within 3 items)
                for offset in range(-3, 4):
                    if offset == 0:
                        continue
                    neighbor_idx = idx + offset
                    if 0 <= neighbor_idx < len(content_list):
                        neighbor = content_list[neighbor_idx]
                        # Only include text from same page
                        if neighbor.get('page_idx') == page_idx and neighbor.get('type') == 'text':
                            neighbor_text = neighbor.get('text', '').strip()
                            if neighbor_text:
                                context_parts.append(neighbor_text)
                
                # Combine base text with context
                if context_parts:
                    return f"{base_text} {' '.join(context_parts)}"
        
        return base_text

    def _extract_img_path(self, item: Dict, json_path: str) -> Optional[str]:
        """Extract image path from a content item."""
        item_type = item.get('type')
        if item_type in ('image', 'table'):
            img_rel = item.get('img_path', '')
            if img_rel:
                return os.path.join(os.path.dirname(json_path), img_rel)
        return None

    def _build_section_map(self, content_list: List[Dict]) -> Dict[int, str]:
        """Build a map from item index to its owning section title.

        Section ownership rule: an item with `text_level` starts a new section.
        All subsequent items belong to that section until the next item with
        the same or higher (numerically <=) text_level appears.

        Returns:
            Dict mapping item index -> section title string (or None)
        """
        section_map: Dict[int, Optional[str]] = {}
        current_section = None
        current_level = None

        for idx, item in enumerate(content_list):
            level = item.get('text_level')
            if level is not None:
                # New section header found
                if current_level is None or level <= current_level:
                    # Same or higher level: replaces current section
                    current_section = item.get('text', '').strip()
                    current_level = level
                else:
                    # Lower level (sub-section): keep parent section as context
                    # but still update current_section for specificity
                    current_section = item.get('text', '').strip()
                    current_level = level
            section_map[idx] = current_section

        return section_map


# =============================================================================
# CURATION AGENT
# =============================================================================

class CurationAgent:
    """Generic curation agent for document-based QA with tool calls.

    This agent handles the tool-calling inference process.
    It receives pre-built messages and returns the agent's response.

    Usage:
        1. Build messages in your benchmark code (EvaluationPipeline)
        2. Pass messages to agent.run()
        3. Agent handles all tool calls automatically
    """

    def __init__(self, model: BaseModel, content_base_dir: str = "./GDVbench/documents/content",
                 system_prompt_ext: str = None, vlm_model: BaseModel = None):
        """Initialize the curation agent.

        Args:
            model: Model instance for generation (can be pure LLM when vlm_model is provided)
            content_base_dir: Base directory containing PMID folders
            system_prompt_ext: Optional extension to append to system prompt
                               (use create_tool_system_prompt() for default tools)
            vlm_model: Optional VLM model instance for get_page tool summarization.
                       When provided, get_page will use this VLM to summarize page images
                       into text, allowing the base model to be a pure LLM.
                       When None, falls back to embedding images directly (requires VLM base model).
        """
        self.model = model
        self.vlm_model = vlm_model
        self.content_base_dir = content_base_dir
        self.system_prompt_ext =  create_tool_system_prompt()
        self.tokenizer = getattr(model, 'tokenizer', None)

    def run(self, messages: List[Dict], doc_id: str,
            max_turns: int = 20, verbose: bool = True,
            temperature: float = 0.0) -> Dict:
        """Run the agent with pre-built messages.

        Args:
            messages: Pre-built messages (user + system prompts already constructed)
            doc_id: Paper ID for search tool
            max_turns: Maximum reasoning turns
            verbose: Print detailed progress
            temperature: Sampling temperature for model generation

        Returns:
            Dict with 'response', 'all_responses', 'num_turns'
        """
        return self._run_with_tool(
            messages=messages, doc_id=doc_id, max_turns=max_turns,
            verbose=verbose, temperature=temperature
        )

    def _append_final_turn_instruction(self, messages: List[Dict]) -> None:
        """Append the final-turn instruction to the current user message."""
        for msg in messages:
            if msg['role'] == 'user':
                if isinstance(msg['content'], str):
                    msg['content'] = [{'type': 'text', 'text': msg['content']}]
                if not isinstance(msg.get('content'), list):
                    msg['content'] = [{'type': 'text', 'text': str(msg.get('content', ''))}]
                msg['content'].append({
                    'type': 'text',
                    'text': "## Final Turns\nYou must provide the final answer now inside the <answer> and </answer> **without** further <tool_call>.\n"
                })
                break

    def prepare_branching_context(self, base_messages: List[Dict]) -> Tuple[List[Dict], Dict[str, Any]]:
        """Prepare messages plus opaque runtime state for branching."""
        messages = copy.deepcopy(base_messages)

        system_found = False
        for msg in messages:
            if msg['role'] == 'system':
                msg['content'] = msg['content'] + self.system_prompt_ext
                system_found = True
                break

        if not system_found:
            messages.insert(0, {"role": "system", "content": self.system_prompt_ext})

        return messages, {
            "interaction_history": [],
            "tool_call_history": {
                "searches": [],
                "pages_viewed": [],
            },
            "seen_passages": set(),
            "fold_count": 0,
        }

    def append_branching_final_turn_instruction(
        self,
        messages: List[Dict],
        state: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Public branching hook for forcing a final answer."""
        self._append_final_turn_instruction(messages)

    def clone_branching_state(self, state: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Clone branching runtime state for a spawned child."""
        return copy.deepcopy(state or {})

    def get_branching_usage_snapshot(self) -> Dict[str, int]:
        """Capture token-usage counters for branching accounting."""
        usage = dict(self.model.get_usage() or {})
        if self.vlm_model:
            vlm_usage = dict(self.vlm_model.get_usage() or {})
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                usage[f"vlm_{key}"] = int(vlm_usage.get(key, 0) or 0)
        return usage

    def compute_branching_usage_delta(self, before: Optional[Dict[str, int]]) -> Dict[str, int]:
        """Compute token-usage delta from a previous branching snapshot."""
        before = dict(before or {})
        after = dict(self.model.get_usage() or {})
        run_usage = {
            "prompt_tokens": int(after.get("prompt_tokens", 0) or 0) - int(before.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(after.get("completion_tokens", 0) or 0) - int(before.get("completion_tokens", 0) or 0),
            "total_tokens": int(after.get("total_tokens", 0) or 0) - int(before.get("total_tokens", 0) or 0),
        }

        if self.vlm_model:
            vlm_after = dict(self.vlm_model.get_usage() or {})
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                run_usage[key] += int(vlm_after.get(key, 0) or 0) - int(before.get(f"vlm_{key}", 0) or 0)

        return run_usage

    def branching_step(
        self,
        *,
        messages: List[Dict],
        doc_id: str,
        turn: int,
        state: Optional[Dict[str, Any]],
        temperature: float,
        verbose: bool = False,
    ) -> Dict[str, Any]:
        """Advance one generic tool-using step for online tree branching."""
        runtime_state = self.clone_branching_state(state)

        response = self.model.generate(
            messages,
            stop=["</tool_call>", "</answer>"],
            temperature=temperature,
        )
        if not response:
            return {
                "response": "",
                "done": True,
                "trajectory_step": None,
                "state": runtime_state,
            }

        step_result = self._process_turn_response(
            messages=messages,
            response=response,
            doc_id=doc_id,
            turn=turn,
            interaction_history=runtime_state.get("interaction_history", []),
            tool_call_history=runtime_state.get("tool_call_history", {"searches": [], "pages_viewed": []}),
            seen_passages=runtime_state.get("seen_passages", set()),
            fold_count=int(runtime_state.get("fold_count", 0) or 0),
            verbose=verbose,
        )

        runtime_state["interaction_history"] = copy.deepcopy(step_result.get("interaction_history", []))
        runtime_state["tool_call_history"] = copy.deepcopy(
            step_result.get("tool_call_history", {"searches": [], "pages_viewed": []})
        )
        runtime_state["seen_passages"] = set(step_result.get("seen_passages", set()))
        runtime_state["fold_count"] = int(step_result.get("fold_count", 0) or 0)

        return {
            "response": step_result.get("response", "") or "",
            "done": bool(step_result.get("done")),
            "trajectory_step": step_result.get("trajectory_step"),
            "state": runtime_state,
        }

    def _process_turn_response(
        self,
        *,
        messages: List[Dict],
        response: str,
        doc_id: str,
        turn: int,
        interaction_history: List[Dict[str, Any]],
        tool_call_history: Dict[str, List[Any]],
        seen_passages: set,
        fold_count: int,
        verbose: bool = False,
    ) -> Dict[str, Any]:
        """Process one model response using the same tool logic as the main agent loop."""
        response = normalize_response_tags(response)
        interaction_history.append({
            'turn': turn,
            'response': response,
            'tool_name': None,
            'tool_args': None,
        })

        reason_text = extract_tags(response, 'think') or extract_tags(response, 'reason')
        answer_text = (extract_tags(response, 'answer') or '').strip()
        if '</answer>' in response:
            return {
                'response': response,
                'done': True,
                'trajectory_step': {
                    'turn': turn,
                    'thought': reason_text,
                    'action': None,
                    'observation': None,
                    'answer': answer_text,
                },
                'interaction_history': interaction_history,
                'tool_call_history': tool_call_history,
                'seen_passages': seen_passages,
                'fold_count': fold_count,
            }

        self._preserve_previous_turn(messages, response, turn, verbose)
        tool_call_str = extract_tags(response, 'tool_call')

        if not tool_call_str:
            return {
                'response': response,
                'done': True,
                'trajectory_step': {
                    'turn': turn,
                    'thought': reason_text,
                    'action': None,
                    'observation': None,
                },
                'interaction_history': interaction_history,
                'tool_call_history': tool_call_history,
                'seen_passages': seen_passages,
                'fold_count': fold_count,
            }

        tool_name, tool_args, tool_error = parse_tool_call_payload(tool_call_str)
        if tool_error is None:
            tool_args, tool_error = validate_tool_call_arguments(tool_name, tool_args)
        if tool_error and verbose:
            print(f"{colorize_text(f'Tool call rejected: {tool_error}', 'r')}")

        if interaction_history:
            interaction_history[-1]['tool_name'] = tool_name
            interaction_history[-1]['tool_args'] = tool_args

        user_msg = next((m for m in messages if m['role'] == 'user'), None)
        content_before = len(user_msg['content']) if user_msg and isinstance(user_msg.get('content'), list) else 0

        if tool_error is not None:
            append_tool_call_error_message(messages, tool_error)
        elif tool_name == 'search':
            query = tool_args.get('query', '')
            if query and query not in tool_call_history['searches']:
                tool_call_history['searches'].append(query)
            self._handle_search_tool(
                messages, doc_id, tool_args, seen_passages, verbose
            )
        elif tool_name == 'get_page':
            page = tool_args.get('page', -1)
            if page >= 0 and page not in tool_call_history['pages_viewed']:
                tool_call_history['pages_viewed'].append(page)
            self._handle_get_page_tool(
                messages, doc_id, tool_args, seen_passages, verbose
            )
        elif tool_name == 'fold_memory':
            fold_count += 1
            messages = self._handle_fold_memory_tool(
                messages, interaction_history, doc_id, fold_count,
                tool_call_history, verbose
            )
            interaction_history = []
        elif tool_name is not None:
            if verbose:
                print(f"\n{colorize_text(f'Unknown tool: {tool_name}', 'r')}")

        observation_text = ""
        user_msg = next((m for m in messages if m['role'] == 'user'), None)
        if user_msg and isinstance(user_msg.get('content'), list):
            new_items = user_msg['content'][content_before:]
            obs_parts = [
                item.get('text', '')
                for item in new_items
                if isinstance(item, dict) and item.get('type') == 'text'
            ]
            observation_text = ''.join(obs_parts).strip()

        return {
            'response': response,
            'done': False,
            'trajectory_step': {
                'turn': turn,
                'thought': reason_text,
                'action': {'name': tool_name, 'parameters': tool_args} if tool_name else None,
                'observation': observation_text,
            },
            'interaction_history': interaction_history,
            'tool_call_history': tool_call_history,
            'seen_passages': seen_passages,
            'fold_count': fold_count,
        }

    def _run_with_tool(self, messages: List[Dict], doc_id: str,
                              max_turns: int = 20, verbose: bool = True,
                              temperature: float = 0.0) -> Dict:
        """Run inference using document search tool with pre-built messages.

        Args:
            messages: Pre-built messages (user + system prompts already constructed)
            doc_id: Paper ID for search tool
            max_turns: Maximum reasoning turns
            verbose: Print detailed progress
            temperature: Sampling temperature for model generation
        """
        import copy
        messages = copy.deepcopy(messages)  # Avoid modifying original

        # Inject system prompt extension
        # Find existing system message or create one
        system_found = False
        for msg in messages:
            if msg['role'] == 'system':
                msg['content'] = msg['content'] + self.system_prompt_ext
                system_found = True
                break
        
        # If no system message exists, create one at the beginning
        if not system_found:
            messages.insert(0, {"role": "system", "content": self.system_prompt_ext})

        # Track seen passages to avoid duplicates
        seen_passages = set()
        all_responses = []
        trajectory = []  # Full trajectory: list of {thought, action, observation} per turn
        STOP_SEQUENCES = ["</tool_call>", "</answer>"]
        interaction_history = []  # Track history for folding
        fold_count = 0  # Track number of folds performed

        # Record starting token usage for this run
        usage_before = self.model.get_usage()
        vlm_usage_before = self.vlm_model.get_usage() if self.vlm_model else None
        
        # Track tool call history (persists across folds)
        tool_call_history = {
            'searches': [],      # List of search queries
            'pages_viewed': [],  # List of page numbers viewed
        }


        for turn in range(max_turns):
            if verbose:
                print(f"\n{colorize_text(f'Turn {turn + 1}/{max_turns}', 'y')}")

            # Clean old reason tags from messages (keep only latest)
            # messages = self._clean_old_reasons(messages, verbose)

            # Force final answer on last turn
            if turn == max_turns - 1:
                if verbose:
                    print(f"{colorize_text('Max turns reached.', 'r')}")
                self._append_final_turn_instruction(messages)

            # self._print_prompt(messages, turn)
            response = self.model.generate(messages, stop=STOP_SEQUENCES, temperature=temperature)

            if not response:
                if verbose:
                    print(f"{colorize_text('Model returned None', 'r')}")
                break

            response = normalize_response_tags(response)
            if verbose:
                print(f"\n{colorize_text('-'*60, 'g')}")
                print(f"{colorize_text('MODEL OUTPUT', 'g')}")
                print(f"{colorize_text('-'*60, 'g')}")
                print(colorize_text(response, 'g'))
                print(f"{colorize_text('-'*60, 'g')}")

            step_result = self._process_turn_response(
                messages=messages,
                response=response,
                doc_id=doc_id,
                turn=turn,
                interaction_history=interaction_history,
                tool_call_history=tool_call_history,
                seen_passages=seen_passages,
                fold_count=fold_count,
                verbose=verbose,
            )
            response = step_result['response']
            interaction_history = step_result['interaction_history']
            tool_call_history = step_result['tool_call_history']
            seen_passages = step_result['seen_passages']
            fold_count = step_result['fold_count']
            all_responses.append(response)

            trajectory_step = step_result.get('trajectory_step')
            if trajectory_step is not None:
                trajectory.append(trajectory_step)

            # Check for final answer
            if '</answer>' in response:
                if verbose:
                    print(f"\n{colorize_text('</answer> detected - completing', 'y')}")
                break

            if step_result.get('done'):
                if verbose and extract_tags(response, 'tool_call') == '':
                    print(f"\n{colorize_text('No tool call found - completing', 'y')}")
                break

        # Extract answer
        answer_content = ""
        if all_responses:
            response = all_responses[-1]
            answer_match = re.search(r'<answer>(.*?)</answer>', response, re.DOTALL)
            if answer_match:
                answer_content = f"<answer>\n{answer_match.group(1).strip()}\n</answer>"

        if verbose:
            print(f"\n{colorize_text('='*80, 'y')}")
            print(f"{colorize_text('Agent interaction completed', 'y')}")
            print(f"{colorize_text(f'Total responses: {len(all_responses)}', 'y')}")
            # print(f"{colorize_text(f'Memory folds performed: {fold_count}', 'y')}")
            print(f"{colorize_text('='*80, 'y')}")

        # Calculate token usage for this run (include both main model and VLM)
        usage_after = self.model.get_usage()
        run_usage = {
            'prompt_tokens': usage_after['prompt_tokens'] - usage_before['prompt_tokens'],
            'completion_tokens': usage_after['completion_tokens'] - usage_before['completion_tokens'],
            'total_tokens': usage_after['total_tokens'] - usage_before['total_tokens'],
        }

        # Add VLM token usage if applicable
        if self.vlm_model and vlm_usage_before is not None:
            vlm_usage_after = self.vlm_model.get_usage()
            for key in run_usage:
                run_usage[key] += vlm_usage_after[key] - vlm_usage_before[key]

        if verbose and run_usage['total_tokens'] > 0:
            pt = run_usage['prompt_tokens']
            ct = run_usage['completion_tokens']
            tt = run_usage['total_tokens']
            print(colorize_text(f'Token usage: prompt={pt}, completion={ct}, total={tt}', 'c'))

        return {
            'response': answer_content,
            'all_responses': all_responses,
            'trajectory': trajectory,
            'num_turns': len(all_responses),
            'token_usage': run_usage
        }

    def _clean_old_reasons(self, messages: List[Dict], verbose: bool = False) -> List[Dict]:
        """Clean old <think>/<reason> tags from messages, keeping only the latest one.

        This prevents historical reasoning from accumulating in the context.
        """
        import copy
        cleaned_messages = copy.deepcopy(messages)

        for msg in cleaned_messages:
            if msg['role'] == 'user':
                content = msg.get('content', '')

                if isinstance(content, str):
                    # For string content, keep only the last <think>...</think> or
                    # legacy <reason>...</reason> block.
                    think_matches = list(re.finditer(r'<think>.*?</think>', content, re.DOTALL))
                    reason_matches = list(re.finditer(r'<reason>.*?</reason>', content, re.DOTALL))
                    all_matches = sorted(think_matches + reason_matches, key=lambda m: m.start())
                    if len(all_matches) > 1:
                        # Keep only the last thought block
                        last_match = all_matches[-1]
                        new_content = content[:last_match.start()] + last_match.group(0) + content[last_match.end():]
                        msg['content'] = new_content
                        if verbose:
                            print(f"{colorize_text(f'  Cleaned {len(all_matches) - 1} old thought tags', 'y')}")

                elif isinstance(content, list):
                    # For list content, clean text items
                    new_content = []
                    last_reason_text = None

                    for item in content:
                        if isinstance(item, dict) and item.get('type') == 'text':
                            text = item.get('text', '')
                            # Extract and keep only the last <think> block (or legacy
                            # <reason> if <think> is absent).
                            think_matches = list(re.finditer(r'<think>.*?</think>', text, re.DOTALL))
                            reason_matches = list(re.finditer(r'<reason>.*?</reason>', text, re.DOTALL))
                            all_matches = sorted(think_matches + reason_matches, key=lambda m: m.start())
                            if all_matches:
                                last_reason_text = all_matches[-1].group(0)
                                # Keep text before thought + last thought + text after thought
                                last_match = all_matches[-1]
                                cleaned_text = text[:last_match.start()] + last_reason_text + text[last_match.end():]
                                new_content.append({'type': 'text', 'text': cleaned_text})
                            else:
                                new_content.append(item)
                        else:
                            new_content.append(item)

                    msg['content'] = new_content

                break  # Only process user message

        return cleaned_messages

    def _handle_fold_memory_tool(self, messages: List[Dict], interaction_history: List[Dict],
                                  doc_id: str, fold_count: int, 
                                  tool_call_history: Dict, verbose: bool) -> List[Dict]:
        """Handle fold_memory tool call - use LLM to summarize history into compressed context.

        This is called when the agent explicitly calls the fold_memory tool.
        The LLM generates a concise summary of all previous interactions.

        Message structure expected:
        - msg['content'][0]: Original user instruction (text)
        - msg['content'][1..n-1]: Previous fold summaries (text with <summary>)
        - msg['content'][n]: Interaction history (reason + tool_call + tool_call_results + images)

        Output structure:
        - msg['content'][0]: Original user instruction
        - msg['content'][1..]: Previous fold summaries + New fold summary
        """

        if verbose:
            print(f"\n{colorize_text('='*60, 'c')}")
            print(f"{colorize_text(f'Fold history (Fold #{fold_count})', 'c')}")
            print(f"{colorize_text('='*60, 'c')}")

        # Find the user message
        user_msg = None
        for msg in messages:
            if msg['role'] == 'user':
                user_msg = msg
                break

        if not user_msg:
            return messages

        content = user_msg.get('content', [])
        if isinstance(content, str):
            content = [{'type': 'text', 'text': content}]

        if len(content) < 2:
            if verbose:
                print(f"{colorize_text('Not enough content to fold.', 'y')}")
            return messages

        # Extract components from message content
        # content[0]: Original user instruction
        # content[1..]: Previous summaries + Interaction history (text + images)
        original_instruction = content[0] if content[0].get('type') == 'text' else {'type': 'text', 'text': ''}

        # Previous fold summaries (extract only <summary> content, strip tool_call_result wrapper)
        previous_summaries = []
        for item in content[1:]:
            if item.get('type') == 'text':
                text = item.get('text', '')
                # Extract only <summary>...</summary> content
                summary_match = re.search(r'<summary>(.*?)</summary>', text, re.DOTALL)
                if summary_match:
                    previous_summaries.append(f"<summary>{summary_match.group(1).strip()}</summary>")

        # Interaction history: items without <summary> (reason + tool_call + tool_call_results + images)
        interaction_items = []
        for item in content[1:]:
            if item.get('type') == 'text':
                text = item.get('text', '')
                if '<summary>' not in text:
                    interaction_items.append(item)
            else:
                # Keep images (non-text items)
                interaction_items.append(item)

        if not interaction_items:
            if verbose:
                print(f"{colorize_text('No interaction history to fold.', 'y')}")
            return messages

        if verbose:
            num_images = sum(1 for item in interaction_items if item.get('type') != 'text')
            text_len = sum(len(item.get('text', '')) for item in interaction_items if item.get('type') == 'text')
            print(f"{colorize_text(f'Interaction history: {len(interaction_items)} items, {text_len} chars, {num_images} images', 'c')}")

        # Build fold context: just pass interaction_items directly
        # They already contain [Turn N] markers from _preserve_previous_turn
        # plus <tool_call_result> with text/images from _handle_search_tool/_handle_get_page_tool
        fold_system_prompt = create_fold_memory_system_prompt()

        summary_messages = [
            {"role": "system", "content": fold_system_prompt},
            {"role": "user", "content": interaction_items}
        ]

        if verbose:
            print(f"\n{colorize_text('Generating structured summary...', 'c')}")

        # Generate summary using the same model
        summary_response = self.model.generate(summary_messages, stop=["</summary>"])

        if not summary_response:
            if verbose:
                print(f"{colorize_text('LLM summary generation failed.', 'r')}")
            return messages

        # Ensure closing tag exists
        if summary_response and not summary_response.rstrip().endswith('</summary>'):
            summary_response = summary_response.strip() + '</summary>'

        # Extract summary content
        summary_match = re.search(r'<summary>(.*?)</summary>', summary_response, re.DOTALL)
        if summary_match:
            llm_summary = summary_match.group(1).strip()
        else:
            llm_summary = re.sub(r'</summary>', '', summary_response).strip()
            llm_summary = re.sub(r'<summary>', '', llm_summary).strip()

        # Build the final fold summary
        new_summary = f"<summary>Memory Fold #{fold_count}:\n{llm_summary}</summary>"

        if verbose:
            print(f"\n{colorize_text('New Summary:', 'c')}")
            print(f"{colorize_text('-'*60, 'c')}")
            print(colorize_text(new_summary, 'c'))
            print(f"{colorize_text('-'*60, 'c')}")

        # Reconstruct message content:
        # [0]: Original instruction
        # [1..]: All previous summaries + New summary
        new_content = [original_instruction]

        # Add previous summaries (wrap strings in dicts)
        for summary_text in previous_summaries:
            new_content.append({'type': 'text', 'text': summary_text})

        # Add new summary
        new_content.append({'type': 'text', 'text': new_summary})

        user_msg['content'] = new_content

        if verbose:
            print(f"{colorize_text(f'Memory fold #{fold_count} complete. Total content items: {len(new_content)}', 'c')}")

        return messages

    def _handle_search_tool(self, messages: List[Dict], doc_id: str,
                           tool_args: Dict, seen_passages: set, verbose: bool):
        """Handle search tool call.

        Args:
            messages: Messages list to append results
            doc_id: Document ID for search
            tool_args: Tool arguments (query, offset, top_k)
            seen_passages: Set of seen passage indices
            verbose: Verbose output
        """
        search_tool = DocumentSearchTool(content_base_dir=self.content_base_dir)
        search_query = tool_args.get('query', [])
        # Ensure query is a list
        if isinstance(search_query, str):
            search_query = [search_query]
        elif not isinstance(search_query, list):
            search_query = []

        search_query = [str(item).strip() for item in search_query if str(item).strip()]

        if not search_query:
            info_content = build_tool_call_error_message(
                "search.parameters.query must be a non-empty JSON array of strings."
            )
            for msg in messages:
                if msg['role'] == 'user':
                    if isinstance(msg['content'], str):
                        msg['content'] = [{'type': 'text', 'text': msg['content']}]
                    msg['content'].append({
                        'type': 'text',
                        'text': info_content
                    })
                    break
            if verbose:
                print(colorize_text('Rejected empty search query', 'r'))
                print(colorize_text(info_content, 'c'))
            return

        if verbose:
            print(f"\n{colorize_text('Searching:', 'y')} {search_query}")
            print(f"{colorize_text('Content base dir:', 'y')} '{self.content_base_dir}'")
            print(f"{colorize_text('Doc ID:', 'y')} '{doc_id}'")

        search_data = search_tool.search(doc_id, search_query)
        search_results = search_data.get('results', [])
        returned_idxs = search_data.get('returned_idxs', [])
        total_found = search_data.get('total', 0)

        if search_results:
            MAX_VERBOSE_RESULTS = 5  # Only print first N results in verbose mode
            if verbose:
                print(f"{colorize_text(f'Found {total_found} results (showing first {min(total_found, MAX_VERBOSE_RESULTS)} in log):', 'y')}")

            # Use a list to hold content items (text and images interleaved)
            content_items = []
            content_items.append({'type': 'text', 'text': '<tool_call_result>\n'})

            for i, result in enumerate(search_results):
                result_num = i + 1
                page_num = result.get('page_idx', -1)
                page_info = f"Page {page_num + 1}" if page_num >= 0 else "Unknown page"
                section = result.get('section')
                section_info = f", Section: {section}" if section else ""
                
                # All results returned as text only (images show caption + page info)
                item_type = result.get('type', 'text')
                content_text = result.get('content', '')
                
                if item_type == 'image':
                    # For images, show caption and hint to use get_page
                    caption = content_text if content_text != '[Image]' else ''
                    if caption:
                        passage_text = f"[{result_num}] [Figure/Image on {page_info}{section_info}]: {caption} (Use get_page to view this image)"
                    else:
                        passage_text = f"[{result_num}] [Figure/Image on {page_info}{section_info}] (Use get_page to view this image)"
                else:
                    passage_text = f"[{result_num}] ({page_info}{section_info}): {content_text}"
                
                content_items.append({'type': 'text', 'text': f"{passage_text}\n"})
                if verbose and result_num <= MAX_VERBOSE_RESULTS:
                    print(f"  {colorize_text(f'-> Result {result_num} ({page_info}, {item_type}):', 'y')} {content_text[:100]}...")

            if verbose and total_found > MAX_VERBOSE_RESULTS:
                print(f"  {colorize_text(f'... and {total_found - MAX_VERBOSE_RESULTS} more results (omitted from log)', 'y')}")

            # Add closing tag
            content_items.append({'type': 'text', 'text': '</tool_call_result>\n'})

            for msg in messages:
                if msg['role'] == 'user':
                    if isinstance(msg['content'], str):
                        msg['content'] = [{'type': 'text', 'text': msg['content']}]
                    msg['content'].extend(content_items)
                    break

            if verbose:
                full_observation = ''.join(
                    item.get('text', '') for item in content_items if item.get('type') == 'text'
                )
                print(colorize_text('Full tool observation:', 'c'))
                print(colorize_text(full_observation, 'c'))

            seen_passages.update(returned_idxs)
            if verbose:
                print(f"\n{colorize_text('Continuing generation...', 'y')}")
        else:
            if verbose:
                print(f"{colorize_text('No results found', 'r')}")

            info_content = f"<tool_call_result>\nNo results found for query: \"{search_query}\". Try different keywords.\n</tool_call_result>"

            for msg in messages:
                if msg['role'] == 'user':
                    if isinstance(msg['content'], str):
                        msg['content'] = [{'type': 'text', 'text': msg['content']}]
                    msg['content'].append({
                        'type': 'text',
                        'text': f"\n{info_content}\n"
                    })
                    break
            if verbose:
                print(colorize_text('Full tool observation:', 'c'))
                print(colorize_text(info_content, 'c'))
            if verbose:
                print(f"\n{colorize_text('Continuing...', 'y')}")

    def _handle_get_page_tool(self, messages: List[Dict], doc_id: str,
                              tool_args: Dict, seen_passages: set, verbose: bool):
        """Handle get_page tool call by using a VLM to summarize the page image.

        The main generator model may be text-only, so get_page should not inject image_url
        into the generator messages. If no VLM is configured, this function raises an error
        immediately instead of appending a model-visible tool result.

        Args:
            messages: Messages list to append results
            doc_id: Document ID
            tool_args: Tool arguments (page, instruction)
            seen_passages: Set of seen passage indices
            verbose: Verbose output
        """
        search_tool = DocumentSearchTool(content_base_dir=self.content_base_dir)
        try:
            page_idx = int(tool_args.get('page', 1))  # 1-indexed from agent
        except (TypeError, ValueError):
            page_idx = None
        instruction = tool_args.get('instruction', 'Describe the content of this page in detail.')
        instruction = "" if instruction is None else str(instruction).strip()

        if page_idx is None or page_idx < 1 or not instruction:
            info_content = build_tool_call_error_message(
                "get_page requires JSON parameters {\"page\": <integer >= 1>, \"instruction\": <non-empty string>}."
            )
            for msg in messages:
                if msg['role'] == 'user':
                    if isinstance(msg['content'], str):
                        msg['content'] = [{'type': 'text', 'text': msg['content']}]
                    msg['content'].append({
                        'type': 'text',
                        'text': info_content
                    })
                    break
            if verbose:
                print(colorize_text('Rejected invalid get_page arguments', 'r'))
                print(colorize_text(info_content, 'c'))
            return

        page_idx_0based = page_idx - 1  # Convert to 0-indexed for file access
        
        # Use img_base_dir from content_base_dir parent
        img_base_dir = os.path.join(os.path.dirname(self.content_base_dir), "img")

        if verbose:
            print(f"\n{colorize_text(f'Getting page {page_idx} (internal idx {page_idx_0based}):', 'y')}")
            print(f"{colorize_text('Doc ID:', 'y')} '{doc_id}'")
            print(f"{colorize_text('Instruction:', 'y')} '{instruction}'")
            print(f"{colorize_text('VLM mode:', 'y')} {'VLM summarization' if self.vlm_model else 'Disabled'}")

        if self.vlm_model is None:
            raise RuntimeError(
                "get_page requires a configured VLM model, but none was provided. "
                "Please set --vlm_model_name (e.g., qwen3-vl-plus)."
            )

        page_data = search_tool.get_page(doc_id, page_idx_0based, img_base_dir=img_base_dir)
        page_results = page_data.get('results', [])
        max_page = page_data.get('max_page', -1)
        error = page_data.get('error', '')

        if page_results:
            result = page_results[0]
            img_path = result.get('img_path', '')
            
            if verbose:
                print(f"{colorize_text(f'Found page image: {img_path}', 'y')}")
                print(f"{colorize_text(f'Document has {max_page + 1} pages (page 1 to {max_page + 1})', 'y')}")

            if self.vlm_model and os.path.exists(img_path):
                # ===== VLM summarization mode =====
                # Send page image + instruction to VLM, return text summary
                try:
                    with open(img_path, 'rb') as f:
                        img_data = base64.b64encode(f.read()).decode('utf-8')
                    ext = os.path.splitext(img_path)[1].lower()
                    mime_type = {'.png': 'image/png', '.jpg': 'image/jpeg',
                                '.jpeg': 'image/jpeg'}.get(ext, 'image/jpeg')

                    vlm_messages = [
                        {"role": "system", "content": "You are a document analysis assistant. Given a page image from a paper, extract ONLY the key information relevant to the instruction. Be concise — return only essential information. For example, if the instruction is 'Describe the Figure 1.', then give the information of the Figure 1 only. Do not output any other information."},
                        {"role": "user", "content": [
                            {'type': 'text', 'text': instruction},
                            {'type': 'image_url', 'image_url': {'url': f"data:{mime_type};base64,{img_data}"}}
                        ]}
                    ]

                    if verbose:
                        print(f"{colorize_text('Calling VLM for page summarization...', 'c')}")

                    vlm_response = self.vlm_model.generate(vlm_messages)

                    if not vlm_response:
                        vlm_response = "[VLM returned empty response]"

                    if verbose:
                        print(f"{colorize_text('VLM Summary:', 'c')}")
                        print(colorize_text(vlm_response[:500] + ('...' if len(vlm_response) > 500 else ''), 'c'))

                    # Return VLM summary as pure text tool result
                    info_text = (
                        f"\n<tool_call_result>\n"
                        f"{vlm_response}\n"
                        f"</tool_call_result>\n"
                    )
                    content_items = [{'type': 'text', 'text': info_text}]

                except Exception as e:
                    if verbose:
                        print(f"  {colorize_text(f'-> VLM error:', 'r')} {e}")
                    content_items = [{'type': 'text', 'text': f"\n<tool_call_result>\nError calling VLM for page {page_idx}: {e}\n</tool_call_result>\n"}]
            else:
                # Page image missing: return text-only observation.
                msg = (
                    f"<tool_call_result>\n"
                    f"Page {page_idx} image file not found: {img_path}\n"
                    f"</tool_call_result>\n"
                )
                content_items = [{'type': 'text', 'text': f"\n{msg}"}]

            if verbose:
                print(f"{colorize_text('-'*60, 'c')}")
                print(colorize_text(f'Page {page_idx} result', 'c'))
                print(f"{colorize_text('-'*60, 'c')}")

            # Append to user message
            for msg in messages:
                if msg['role'] == 'user':
                    if isinstance(msg['content'], str):
                        msg['content'] = [{'type': 'text', 'text': msg['content']}]
                    msg['content'].extend(content_items)
                    break

            if verbose:
                full_observation = ''.join(
                    item.get('text', '') for item in content_items if item.get('type') == 'text'
                )
                print(colorize_text('Full tool observation:', 'c'))
                print(colorize_text(full_observation, 'c'))

            if verbose:
                print(f"\n{colorize_text('Continuing generation...', 'y')}")
        else:
            if verbose:
                print(f"{colorize_text(f'Page {page_idx} not found: {error}', 'r')}")

            info_content = f"<tool_call_result>\nPage {page_idx} not found. {error}\nDocument has {max_page + 1} pages (page 1 to {max_page + 1}).\n</tool_call_result>"

            for msg in messages:
                if msg['role'] == 'user':
                    if isinstance(msg['content'], str):
                        msg['content'] = [{'type': 'text', 'text': msg['content']}]
                    msg['content'].append({
                        'type': 'text',
                        'text': f"\n{info_content}\n"
                    })
                    break
            if verbose:
                print(colorize_text('Full tool observation:', 'c'))
                print(colorize_text(info_content, 'c'))
            if verbose:
                print(f"\n{colorize_text('Continuing...', 'y')}")

    def _preserve_previous_turn(self, messages: List[Dict], last_response: str, turn: int, verbose: bool = False):
        """Preserve previous turn context (<think>/<reason> and <tool_call>) for the next turn."""
        preserved_parts = []

        # Prefer <think>; fallback to legacy <reason> for compatibility.
        think_str = extract_tags(last_response, 'think')
        if not think_str:
            think_str = extract_tags(last_response, 'reason')
        if think_str:
            preserved_parts.append(f"<think>\n{think_str}\n</think>")

        # Preserve tool_call from the last response (standard ReAct).
        tool_call_str = extract_tags(last_response, 'tool_call')
        if tool_call_str:
            preserved_parts.append(f"<tool_call>\n{tool_call_str}\n</tool_call>")

        if not preserved_parts:
            return

        # Add turn marker at the beginning
        preserved_parts.insert(0, f"[Turn {turn}]")

        preserved_content = "\n".join(preserved_parts)

        # Add preserved content to user message for next turn
        for msg in messages:
            if msg['role'] == 'user':
                if isinstance(msg['content'], str):
                    msg['content'] = [{'type': 'text', 'text': msg['content']}]
                msg['content'].append({
                    'type': 'text',
                    'text': f"\n{preserved_content}\n"
                })
                break

    def _print_prompt(self, messages: List[Dict], turn: int, verbose: bool = True):
        """Print full prompt sent to model (for debugging)."""
        if not verbose:
            return

        print(f"\n{'='*60}")
        print(f"[Turn {turn}] PROMPT SENT TO MODEL")
        print(f"{'='*60}")

        total_tokens = 0
        use_tokenizer = self.tokenizer is not None

        for i, msg in enumerate(messages):
            role = msg.get('role', 'unknown')
            content = msg.get('content', '')
            print(f"\n--- Message {i+1}: {role} ---")

            if isinstance(content, str):
                if use_tokenizer:
                    tokens = self.tokenizer.encode(content, add_special_tokens=False)
                    total_tokens += len(tokens)
                else:
                    total_tokens += len(content) // 4
                print(content)
            elif isinstance(content, list):
                for j, item in enumerate(content):
                    if isinstance(item, dict):
                        item_type = item.get('type', 'unknown')
                        if item_type == 'text':
                            text = item.get('text', '')
                            if use_tokenizer:
                                tokens = self.tokenizer.encode(text, add_special_tokens=False)
                                total_tokens += len(tokens)
                            else:
                                total_tokens += len(text) // 4
                            print(f"  [{j+1}. TEXT]:\n{text}")
                        elif item_type == 'image_url':
                            total_tokens += 85
                            print(f"  [{j+1}. IMAGE_URL]: <base64 image>")
                    else:
                        print(f"  [{j+1}]: {item}")
            else:
                print(str(content))

        print(f"\n{'='*60}")
        print(f"[Turn {turn}] END OF PROMPT (Total: ~{total_tokens} tokens)")
        print(f"{'='*60}\n")


def create_agent(model: BaseModel, content_base_dir: str = "./GDVbench/documents/content",
                 system_prompt_ext: str = None, vlm_model: BaseModel = None) -> CurationAgent:
    """Factory function to create a CurationAgent instance.

    Args:
        model: Model instance for generation (can be pure LLM when vlm_model is provided)
        content_base_dir: Base directory containing PMID folders
        system_prompt_ext: Optional system prompt extension for tools
        vlm_model: Optional VLM model for get_page summarization

    Returns:
        CurationAgent instance
    """
    return CurationAgent(
        model=model,
        content_base_dir=content_base_dir,
        system_prompt_ext=system_prompt_ext,
        vlm_model=vlm_model
    )
