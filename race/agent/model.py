import pandas as pd
import random
import sys
import os
import argparse
import json
import time
import base64
import glob
import re
import math
import asyncio
import threading
from typing import Dict, List, Optional, Union, Any, Tuple
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from PIL import Image

from .api_utils import detect_provider, resolve_api_config

sys.path.append(os.path.join(os.path.dirname(__file__), 'prompt'))
import importlib

class BaseModel(ABC):
    """模型接口基类"""
    
    @abstractmethod
    def generate(self, messages: List[Dict[str, str]]) -> str:
        """生成回复"""
        pass

    @property
    def supports_multimodal(self) -> bool:
        """是否支持多模态输入"""
        return False

    def reset_usage(self):
        """重置token用量统计"""
        self.total_usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
        self.last_usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}

    def get_usage(self) -> Dict[str, int]:
        """获取累计token用量"""
        return getattr(self, 'total_usage', {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}).copy()

    def _accumulate_usage(self, usage: Dict[str, int]):
        """累加token用量"""
        if not hasattr(self, 'total_usage'):
            self.reset_usage()
        if usage:
            self.last_usage = usage.copy()
            for key in self.total_usage:
                self.total_usage[key] += usage.get(key, 0)


class APIModel(BaseModel):
    """API模型（OpenAI/Claude/Gemini/Qwen等）"""
    
    def __init__(self, model_name: str, api_key: Optional[str] = None, base_url: Optional[str] = None, 
                 max_retries: int = 3, timeout: int = 120):
        self.model_name = model_name
        self.max_retries = max_retries
        self.timeout = timeout
        
        resolved_api = resolve_api_config(
            model_name=model_name,
            api_key=api_key,
            base_url=base_url,
        )
        self.provider = resolved_api.provider
        self.api_key = resolved_api.api_key
        self.base_url = resolved_api.base_url
        self.request_model_name = resolved_api.request_model_name
        self.extra_body = dict(resolved_api.extra_body or {})

        # Token usage tracking
        self.total_usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
        self.last_usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
        self._last_call_usage = {}
    
    @property
    def supports_multimodal(self) -> bool:
        return True

    def _detect_provider(self) -> str:
        """根据模型名称检测API提供商"""
        return detect_provider(self.model_name)

    def _qwen_requires_disable_thinking_for_non_streaming(self) -> bool:
        """DashScope Qwen3 mixed-thinking models require enable_thinking=false for sync calls."""
        if self.provider != "qwen":
            return False

        model_lower = str(self.request_model_name or self.model_name or "").lower()
        if "thinking" in model_lower:
            return False

        qwen_thinking_families = (
            "qwen3",
            "qwen3.5",
            "qwen3.6",
        )
        return any(family in model_lower for family in qwen_thinking_families)

    def _resolve_request_extra_body(self) -> Dict[str, Any]:
        """Build the request extra_body for OpenAI-compatible endpoints."""
        extra_body = dict(self.extra_body or {})
        if self._qwen_requires_disable_thinking_for_non_streaming():
            extra_body.setdefault("enable_thinking", False)
        return extra_body
    
    def _encode_image(self, image_path: str) -> str:
        """编码图片为base64"""
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')

    def _shorten_error_text(self, value: Any, max_length: int = 500) -> str:
        """将错误信息压缩为适合日志展示的单行文本"""
        if value is None:
            return ""

        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="replace")
        elif isinstance(value, (dict, list)):
            try:
                value = json.dumps(value, ensure_ascii=False)
            except Exception:
                value = str(value)
        else:
            value = str(value)

        value = " ".join(value.split())
        if len(value) > max_length:
            value = value[: max_length - 3] + "..."
        return value

    def _extract_response_payload(self, response: Any) -> str:
        """尽量从响应对象中提取可读的错误内容"""
        if response is None:
            return ""

        body = getattr(response, "text", None)
        if callable(body):
            try:
                body = body()
            except TypeError:
                pass

        if not body:
            body = getattr(response, "content", None)

        if not body and hasattr(response, "json"):
            try:
                body = response.json()
            except Exception:
                body = None

        return self._shorten_error_text(body)

    def _extract_header(self, response: Any, header_name: str) -> Optional[str]:
        """从响应对象中尽量兼容地获取 header"""
        if response is None:
            return None

        headers = getattr(response, "headers", None)
        if not headers:
            return None

        if hasattr(headers, "get"):
            value = headers.get(header_name)
            if value is None:
                value = headers.get(header_name.lower())
            if value is None:
                value = headers.get(header_name.upper())
            return str(value) if value is not None else None

        return None

    def _format_exception(self, error: Exception) -> str:
        """格式化异常，尽量保留状态码、响应体和底层原因"""
        error_type = error.__class__.__name__
        details = []

        response = getattr(error, "response", None)
        status_code = getattr(error, "status_code", None)
        if status_code is None and response is not None:
            status_code = getattr(response, "status_code", None)
        if status_code is None and response is not None:
            status_code = getattr(response, "status", None)
        if status_code is not None:
            details.append(f"status={status_code}")

        error_code = getattr(error, "code", None)
        if error_code:
            details.append(f"code={error_code}")

        request_id = getattr(error, "request_id", None) or self._extract_header(response, "x-request-id")
        if request_id:
            details.append(f"request_id={request_id}")

        retry_after = self._extract_header(response, "retry-after")
        if retry_after:
            details.append(f"retry_after={retry_after}")

        message = self._shorten_error_text(getattr(error, "message", None) or str(error))
        if message:
            details.append(f"message={message}")

        body = self._shorten_error_text(getattr(error, "body", None)) or self._extract_response_payload(response)
        if body and body != message:
            details.append(f"body={body}")

        cause = getattr(error, "__cause__", None) or getattr(error, "__context__", None)
        if cause:
            cause_text = self._shorten_error_text(str(cause))
            cause_repr = cause.__class__.__name__
            if cause_text:
                details.append(f"cause={cause_repr}: {cause_text}")
            else:
                details.append(f"cause={cause_repr}")

        if details:
            return f"{error_type} ({', '.join(details)})"
        return error_type

    def _call_openai(self, messages: List[Dict[str, str]], stop: List[str] = None, temperature: float = 0.0) -> str:
        """调用OpenAI API"""
        try:
            from openai import OpenAI
            client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout
            )

            # 处理多模态消息格式转换
            api_messages = []
            for msg in messages:
                if isinstance(msg['content'], list):
                    new_content = []
                    for item in msg['content']:
                        if item['type'] == 'text':
                            new_content.append({"type": "text", "text": item['text']})
                        elif item['type'] == 'image':
                            base64_image = self._encode_image(item['path'])
                            new_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}})
                        elif item['type'] == 'image_url':
                            # Already in OpenAI image_url format, pass through directly
                            new_content.append(item)
                    api_messages.append({"role": msg["role"], "content": new_content})
                else:
                    api_messages.append(msg)

            # 构建 API 参数
            api_params = {
                "model": self.request_model_name,
                "messages": api_messages,
                "temperature": temperature,
                "max_tokens": 8192
            }

            extra_body = self._resolve_request_extra_body()
            if extra_body:
                api_params["extra_body"] = extra_body

            # 如果 stop 序列不为空，传递给 API
            if stop:
                api_params["stop"] = stop

            response = client.chat.completions.create(**api_params)
            raw_content = response.choices[0].message.content

            # Extract token usage
            if hasattr(response, 'usage') and response.usage:
                self._last_call_usage = {
                    'prompt_tokens': getattr(response.usage, 'prompt_tokens', 0) or 0,
                    'completion_tokens': getattr(response.usage, 'completion_tokens', 0) or 0,
                    'total_tokens': getattr(response.usage, 'total_tokens', 0) or 0,
                }

            # 手动截断 stop 序列（确保兼容性）
            if stop:
                raw_content = self._truncate_at_stop(raw_content, stop)

            return raw_content
        except ImportError:
            print("Error: Please install openai library: pip install openai")
            return None
        except Exception as e:
            raise e
    
    def _call_anthropic(self, messages: List[Dict[str, str]], temperature: float = 0.0) -> str:
        """调用Anthropic Claude API"""
        try:
            from anthropic import Anthropic
            client = Anthropic(api_key=self.api_key, timeout=self.timeout)
            
            # Claude需要分离system message
            system_message = ""
            user_messages = []
            
            # 处理多模态消息
            for msg in messages:
                if msg["role"] == "system":
                    system_message = msg["content"]
                else:
                    if isinstance(msg['content'], list):
                        new_content = []
                        for item in msg['content']:
                            if item['type'] == 'text':
                                new_content.append({"type": "text", "text": item['text']})
                            elif item['type'] == 'image':
                                base64_image = self._encode_image(item['path'])
                                new_content.append({
                                    "type": "image", 
                                    "source": {"type": "base64", "media_type": "image/jpeg", "data": base64_image}
                                })
                        user_messages.append({"role": msg["role"], "content": new_content})
                    else:
                        user_messages.append(msg)
            
            response = client.messages.create(
                model=self.model_name,
                max_tokens=8192,
                temperature=temperature,
                system=system_message,
                messages=user_messages
            )

            # Extract token usage
            if hasattr(response, 'usage') and response.usage:
                pt = getattr(response.usage, 'input_tokens', 0) or 0
                ct = getattr(response.usage, 'output_tokens', 0) or 0
                self._last_call_usage = {
                    'prompt_tokens': pt,
                    'completion_tokens': ct,
                    'total_tokens': pt + ct,
                }

            return response.content[0].text
        except ImportError:
            print("Error: Please install anthropic library: pip install anthropic")
            return None
        except Exception as e:
            raise e
    
    def _call_google(self, messages: List[Dict[str, str]], temperature: float = 0.0) -> str:
        """调用Google Gemini API"""
        try:
            import google.generativeai as genai
            import PIL.Image
            genai.configure(api_key=self.api_key)
            
            model = genai.GenerativeModel(self.model_name)
            
            # 将messages转换为Gemini格式
            prompt_parts = []
            for msg in messages:
                # role = "user" if msg["role"] in ["user", "system"] else "model"
                # Gemini generate_content 接受 list of parts
                if isinstance(msg['content'], list):
                    for item in msg['content']:
                        if item['type'] == 'text':
                            prompt_parts.append(item['text'])
                        elif item['type'] == 'image':
                            prompt_parts.append(PIL.Image.open(item['path']))
                else:
                    prompt_parts.append(msg['content'])
            
            # 如果全是文本，保持原有的join逻辑（为了兼容性），如果有图片则直接传list
            if all(isinstance(p, str) for p in prompt_parts):
                prompt = "\n\n".join(prompt_parts)
            else:
                prompt = prompt_parts
            
            response = model.generate_content(
                prompt,
                generation_config={
                    "temperature": temperature,
                    "max_output_tokens": 8192
                }
            )

            # Extract token usage
            if hasattr(response, 'usage_metadata') and response.usage_metadata:
                self._last_call_usage = {
                    'prompt_tokens': getattr(response.usage_metadata, 'prompt_token_count', 0) or 0,
                    'completion_tokens': getattr(response.usage_metadata, 'candidates_token_count', 0) or 0,
                    'total_tokens': getattr(response.usage_metadata, 'total_token_count', 0) or 0,
                }

            return response.text
        except ImportError:
            print("Error: Please install google-generativeai library: pip install google-generativeai")
            return None
        except Exception as e:
            raise e
    
    def _call_qwen(self, messages: List[Dict[str, str]], stop: List[str] = None, temperature: float = 0.0) -> str:
        """调用Qwen API（通过DashScope，OpenAI兼容接口）"""
        try:
            from openai import OpenAI
            client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout
            )

            # Qwen VL (OpenAI compatible) 处理
            api_messages = []
            for msg in messages:
                if isinstance(msg['content'], list):
                    new_content = []
                    for item in msg['content']:
                        if item['type'] == 'text':
                            new_content.append({"type": "text", "text": item['text']})
                        elif item['type'] == 'image':
                            base64_image = self._encode_image(item['path'])
                            new_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}})
                        elif item['type'] == 'image_url':
                            # Already in OpenAI image_url format, pass through directly
                            new_content.append(item)
                    api_messages.append({"role": msg["role"], "content": new_content})
                else:
                    api_messages.append(msg)

            # 构建 API 参数
            api_params = {
                "model": self.request_model_name,
                "messages": api_messages,
                "temperature": temperature,
                "max_tokens": 8192
            }

            extra_body = self._resolve_request_extra_body()
            if extra_body:
                api_params["extra_body"] = extra_body

            # 如果 stop 序列不为空，传递给 API
            if stop:
                api_params["stop"] = stop

            response = client.chat.completions.create(**api_params)
            raw_content = response.choices[0].message.content

            # Extract token usage
            if hasattr(response, 'usage') and response.usage:
                self._last_call_usage = {
                    'prompt_tokens': getattr(response.usage, 'prompt_tokens', 0) or 0,
                    'completion_tokens': getattr(response.usage, 'completion_tokens', 0) or 0,
                    'total_tokens': getattr(response.usage, 'total_tokens', 0) or 0,
                }

            # 手动截断 stop 序列，确保停止标记包含在输出中
            if stop:
                raw_content = self._truncate_at_stop(raw_content, stop)

            return raw_content
        except ImportError:
            print("Error: Please install openai library: pip install openai")
            return None
        except Exception as e:
            raise e

    def _truncate_at_stop(self, text: str, stop_sequences: List[str]) -> str:
        """在停止序列处截断文本"""
        if not stop_sequences or not text:
            return text

        earliest_pos = len(text)
        matched_stop = None
        for stop_seq in stop_sequences:
            pos = text.find(stop_seq)
            if pos != -1 and pos < earliest_pos:
                earliest_pos = pos
                matched_stop = stop_seq

        if matched_stop:
            return text[:earliest_pos + len(matched_stop)]
        return text

    def generate(self, messages: List[Dict[str, str]], stop: List[str] = None, temperature: float = 0.0) -> str:
        """调用API生成回复（带重试机制）
        
        Args:
            messages: 消息列表
            stop: 停止序列
            temperature: 采样温度，默认0.0（贪婪）
        
        Returns:
            str: 模型回复内容，或 '__API_CALL_FAILED__' 表示调用失败（所有重试均失败）
        """
        last_error = None
        for attempt in range(self.max_retries):
            try:
                self._last_call_usage = {}  # Reset before each call
                # 根据提供商调用相应API
                if self.provider == "openai":
                    response = self._call_openai(messages, stop, temperature=temperature)
                elif self.provider == "anthropic":
                    response = self._call_anthropic(messages, temperature=temperature)
                elif self.provider == "google":
                    response = self._call_google(messages, temperature=temperature)
                elif self.provider == "qwen":
                    response = self._call_qwen(messages, stop, temperature=temperature)
                elif self.provider == "deepseek":
                    response = self._call_qwen(messages, stop, temperature=temperature)  # OpenAI-compatible
                else:
                    response = self._call_openai(messages, stop, temperature=temperature)

                if response:
                    self._accumulate_usage(self._last_call_usage)
                    return response

            except Exception as e:
                last_error = self._format_exception(e)
                print(f"Attempt {attempt + 1}/{self.max_retries} failed: {last_error}")
                if attempt < self.max_retries - 1:
                    wait_time = (2 ** attempt)  # 指数退避
                    print(f"Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    print(
                        f"Error calling {self.provider} API after {self.max_retries} attempts"
                        f": {last_error}"
                    )
                    return "__API_CALL_FAILED__"

        return "__API_CALL_FAILED__"


class LocalModel(BaseModel):
    """本地模型（Transformers/vLLM等）"""
    
    def __init__(self, model_path: str, backend: str = "transformers", 
                 device: str = "cuda", max_new_tokens: int = 4096):
        self.model_path = model_path
        self.backend = backend
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.processor = None
        self.is_vision_model = False
        
        # 加载模型
        self._load_model()

        # Token usage tracking
        self.total_usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
        self.last_usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
        self._last_call_usage = {}
    
    @property
    def supports_multimodal(self) -> bool:
        return True

    def generate(self, messages: List[Dict[str, str]], stop: List[str] = None, **kwargs) -> str:
        """生成回复（带token统计）"""
        self._last_call_usage = {}
        if self.backend == "transformers":
            response = self._generate_transformers(messages, stop=stop)
        elif self.backend == "vllm":
            response = self._generate_vllm(messages, stop=stop)
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")
        if response and self._last_call_usage:
            self._accumulate_usage(self._last_call_usage)
        return response

    def _load_model(self):
        """根据backend加载模型"""
        if self.backend == "transformers":
            self._load_transformers()
        elif self.backend == "vllm":
            self._load_vllm()
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")
    
    def _load_transformers(self):
        """使用Transformers加载模型"""
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor, AutoModelForImageTextToText
            import torch
            
            print(f"Loading model from {self.model_path} with transformers...")
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=True
            )
            
            # 优先尝试加载视觉模型 (AutoModelForImageTextToText)
            is_vision_model = False
            try:
                print("Attempting to load as vision model (AutoModelForImageTextToText)...")
                self.model = AutoModelForImageTextToText.from_pretrained(
                    self.model_path,
                    torch_dtype=torch.bfloat16,
                    device_map="auto",
                    attn_implementation="flash_attention_2",
                    trust_remote_code=True
                )
                # 加载 processor 用于处理多模态输入
                self.processor = AutoProcessor.from_pretrained(
                    self.model_path,
                    trust_remote_code=True
                )
                is_vision_model = True
                print("✓ Loaded as vision model with AutoProcessor")
            except Exception as e:
                print(f"AutoModelForImageTextToText failed ({e}), falling back to AutoModelForCausalLM...")
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
                    device_map="auto" if self.device == "cuda" else None,
                    trust_remote_code=True
                )
                self.processor = None
            
            if self.device == "cpu":
                self.model = self.model.to("cpu")
            
            self.is_vision_model = is_vision_model
            print(f"✓ Model loaded successfully on {self.device}")
            
        except ImportError:
            print("Error: Please install transformers: pip install transformers torch accelerate")
            raise
        except Exception as e:
            print(f"Error loading model with transformers: {e}")
            raise
    
    def _load_vllm(self):
        """使用vLLM加载模型（支持Qwen3-VL等MMLM模型，参考官方实现）"""
        try:
            from vllm import LLM, SamplingParams
            from transformers import AutoProcessor, AutoTokenizer
            import torch
            
            print(f"Loading model from {self.model_path} with vLLM...")
            
            # 加载tokenizer（用于文本处理）
            print("Loading tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=True
            )
            
            # 检查是否为视觉模型
            self.is_vision_model = False
            self.model_type = "unknown"
            
            try:
                # 尝试从 config.json 判断
                config_path = os.path.join(self.model_path, "config.json")
                if os.path.exists(config_path):
                    with open(config_path, 'r') as f:
                        config = json.load(f)
                        architectures = config.get("architectures", [])
                        
                        # 检测视觉模型
                        vision_keywords = ['Vision', 'VL', 'Visual', 'Multimodal', 'ImageText']
                        self.is_vision_model = any(
                            any(kw in arch for kw in vision_keywords) 
                            for arch in architectures
                        )
                        
                        # 识别具体模型类型
                        if any('Qwen2VL' in arch or 'Qwen3VL' in arch for arch in architectures):
                            self.model_type = "qwen2-vl"
                            self.is_vision_model = True
                        elif any('Qwen' in arch for arch in architectures):
                            self.model_type = "qwen"
                        elif any('LLaVA' in arch for arch in architectures):
                            self.model_type = "llava"
                            self.is_vision_model = True
                        elif any('InternVL' in arch for arch in architectures):
                            self.model_type = "internvl"
                            self.is_vision_model = True
                        
                        if self.is_vision_model:
                            print(f"✓ Detected vision model from config: {architectures}")
                            print(f"  Model type: {self.model_type}")
            except Exception as e:
                print(f"Could not read config, using name-based detection: {e}")
            
            # 如果 config 检测失败，使用名称判断
            if not self.is_vision_model:
                model_lower = self.model_path.lower()
                self.is_vision_model = any(
                    keyword in model_lower 
                    for keyword in ['vl', 'vision', 'visual', 'multimodal', 'qwen-vl', 'qwenvl', 
                                   'llava', 'internvl', 'cogvlm', 'blip', 'qwen3-vl', 'qwen2-vl']
                )
                
                # 识别具体模型类型
                if 'qwen3-vl' in model_lower or 'qwen2-vl' in model_lower:
                    self.model_type = "qwen2-vl"
                    self.is_vision_model = True
                elif 'llava' in model_lower:
                    self.model_type = "llava"
                elif 'internvl' in model_lower:
                    self.model_type = "internvl"
                elif 'qwen' in model_lower:
                    self.model_type = "qwen"
                
                if self.is_vision_model:
                    print(f"✓ Detected vision model from path name")
                    print(f"  Model type: {self.model_type}")
            
            # 加载 processor（对于视觉模型必需）
            self.processor = None
            if self.is_vision_model:
                try:
                    print("Loading processor for multimodal support...")
                    self.processor = AutoProcessor.from_pretrained(
                        self.model_path,
                        trust_remote_code=True
                    )
                    print(f"✓ Processor loaded successfully")
                except Exception as e:
                    print(f"Warning: Failed to load processor: {e}")
                    print("Multimodal features may not work correctly")
            
            # vLLM 初始化参数
            vllm_kwargs = {
                "model": self.model_path,
                "trust_remote_code": True,
                "dtype": "bfloat16",
                "gpu_memory_utilization": 0.9,
            }
            
            # 根据模型类型设置不同的参数
            if self.is_vision_model:
                print(f"Configuring vLLM for vision model ({self.model_type})...")
                
                if self.model_type == "qwen2-vl":
                    print("Applying Qwen2-VL/Qwen3-VL specific settings...")
                    vllm_kwargs.update({
                        "max_model_len": 254000,  # 长文档需要更长的上下文
                        "enforce_eager": True,  # Qwen-VL推荐使用eager模式
                    })
                    # 如果是多GPU，添加张量并行
                    if torch.cuda.device_count() > 1:
                        vllm_kwargs["tensor_parallel_size"] = torch.cuda.device_count()
                        
                elif self.model_type == "llava":
                    print("Applying LLaVA specific settings...")
                    vllm_kwargs.update({
                        "max_model_len": 81920,  # 长文档需要更长的上下文
                    })
                elif self.model_type == "internvl":
                    print("Applying InternVL specific settings...")
                    vllm_kwargs.update({
                        "max_model_len": 163840,  # 长文档需要更长的上下文
                    })
                else:
                    # 默认视觉模型配置
                    print("Applying default vision model settings...")
                    vllm_kwargs.update({
                        "max_model_len": 8192,  # 长文档需要更长的上下文
                    })
            else:
                # 纯文本模型
                vllm_kwargs["max_model_len"] = 16384  # 长文档需要更长的上下文
            
            # 初始化 vLLM 模型
            try:
                print("Initializing vLLM engine...")
                self.model = LLM(**vllm_kwargs)
                print(f"✓ vLLM model loaded successfully")
            except Exception as e:
                print(f"Failed with initial config: {e}")
                # 降低要求重试
                print("Retrying with reduced settings...")
                vllm_kwargs["gpu_memory_utilization"] = 0.8
                if "max_model_len" in vllm_kwargs:
                    vllm_kwargs["max_model_len"] = min(vllm_kwargs["max_model_len"], 4096)
                if "enforce_eager" in vllm_kwargs:
                    del vllm_kwargs["enforce_eager"]
                self.model = LLM(**vllm_kwargs)
                print(f"✓ vLLM model loaded with reduced settings")
            
            # 设置采样参数 - 确保greedy sampling (do_sample=False)
            # 使用最严格的greedy设置
            self.sampling_params = SamplingParams(
                temperature=0.0,       # 温度为0确保确定性
                top_p=1.0,             # top_p=1.0配合temperature=0确保greedy
                top_k=1,               # top_k=1确保只选择最高概率的token
                max_tokens=self.max_new_tokens,
                stop_token_ids=[],
            )
            
            print(f"{'='*60}")
            print(f"✓ vLLM setup completed")
            print(f"  - Model type: {self.model_type if self.is_vision_model else 'Text-only'}")
            print(f"  - Vision model: {self.is_vision_model}")
            print(f"  - Max model length: {vllm_kwargs.get('max_model_len', 'default')}")
            print(f"  - GPU memory utilization: {vllm_kwargs['gpu_memory_utilization']}")
            print(f"  - Greedy sampling: temperature=0.0, top_p=1.0, top_k=1")
            print(f"  - Processor available: {self.processor is not None}")
            if 'tensor_parallel_size' in vllm_kwargs:
                print(f"  - Tensor parallel size: {vllm_kwargs['tensor_parallel_size']}")
            print(f"{'='*60}")
            
        except ImportError as e:
            print("Error: Please install vllm: pip install vllm")
            print(f"Details: {e}")
            raise
        except Exception as e:
            print(f"Error loading model with vLLM: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    
    def _generate_transformers(self, messages: List[Dict[str, str]], stop: List[str] = None) -> str:
        """使用Transformers生成回复

        Args:
            messages: 输入消息列表
            stop: 停止字符串列表
        """
        try:
            import transformers
            import torch

            def create_stopping_criteria(stop_strings, tokenizer):
                """创建自定义停止条件"""
                class StopOnSequence(transformers.StoppingCriteria):
                    def __init__(self, target_sequences, tokenizer):
                        self.target_ids = [tokenizer.encode(target, add_special_tokens=False) for target in target_sequences]
                        self.target_lengths = [len(target_id) for target_id in self.target_ids]
                        self._tokenizer = tokenizer

                    def __call__(self, input_ids, scores, **kwargs):
                        if input_ids.shape[1] < min(self.target_lengths):
                            return False
                        for target, target_len in zip(self.target_ids, self.target_lengths):
                            if torch.equal(input_ids[0, -target_len:], target):
                                return True
                        return False

                return transformers.StoppingCriteriaList([StopOnSequence(stop_strings, tokenizer)])

            stopping_criteria = None
            if stop:
                stopping_criteria = create_stopping_criteria(stop, self.tokenizer)

            # 检查是否为视觉模型并有多模态输入
            has_images = False
            if self.is_vision_model and self.processor:
                for msg in messages:
                    if isinstance(msg.get('content'), list):
                        for item in msg['content']:
                            if isinstance(item, dict) and item.get('type') == 'image':
                                has_images = True
                                break

            if has_images and self.processor:
                # 使用 processor.apply_chat_template 处理多模态输入
                print(f"Processing multimodal input with processor.apply_chat_template...")

                converted_messages = []

                for msg in messages:
                    role = msg['role']
                    content = msg.get('content', '')

                    if role == 'system':
                        if isinstance(content, str):
                            converted_messages.append({
                                'role': 'system',
                                'content': [{'type': 'text', 'text': content}]
                            })
                        elif isinstance(content, list):
                            new_content = []
                            for item in content:
                                if isinstance(item, dict) and item.get('type') == 'text':
                                    new_content.append({'type': 'text', 'text': item.get('text', '')})
                            converted_messages.append({'role': 'system', 'content': new_content})

                    elif role == 'user':
                        if isinstance(content, list):
                            new_content = []
                            for item in content:
                                if isinstance(item, dict):
                                    if item.get('type') == 'image':
                                        img_path = item.get('path')
                                        if img_path and os.path.exists(img_path):
                                            new_content.append({
                                                'type': 'image',
                                                'image': os.path.abspath(img_path)
                                            })
                                        else:
                                            print(f"Warning: Image path not found: {img_path}")
                                    elif item.get('type') == 'text':
                                        new_content.append({
                                            'type': 'text',
                                            'text': item.get('text', '')
                                        })
                            converted_messages.append({'role': 'user', 'content': new_content})
                        elif isinstance(content, str):
                            converted_messages.append({
                                'role': 'user',
                                'content': [{'type': 'text', 'text': content}]
                            })

                inputs = self.processor.apply_chat_template(
                    converted_messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt"
                )
                inputs = inputs.to(self.model.device)

                gen_kwargs = {
                    **inputs,
                    "max_new_tokens": self.max_new_tokens,
                    "do_sample": False
                }
                if stopping_criteria:
                    gen_kwargs["stopping_criteria"] = stopping_criteria

                generated_ids = self.model.generate(**gen_kwargs)

                generated_ids_trimmed = [
                    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
                output_text = self.processor.batch_decode(
                    generated_ids_trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False
                )

                return output_text[0] if output_text else ""
            else:
                # 使用 tokenizer 处理纯文本输入
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )

                inputs = self.tokenizer(prompt, return_tensors="pt")
                if self.device == "cuda":
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}

                gen_kwargs = {
                    **inputs,
                    "max_new_tokens": self.max_new_tokens,
                    "temperature": 0.0,
                    "do_sample": False,
                    "pad_token_id": self.tokenizer.eos_token_id
                }
                if stopping_criteria:
                    gen_kwargs["stopping_criteria"] = stopping_criteria

                outputs = self.model.generate(**gen_kwargs)
                
                # 只解码新生成的部分
                response = self.tokenizer.decode(
                    outputs[0][inputs['input_ids'].shape[1]:], 
                    skip_special_tokens=True
                )
                
                return response.strip()
            
        except Exception as e:
            print(f"Error generating with transformers: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _generate_vllm(self, messages: List[Dict[str, str]], stop: List[str] = None) -> str:
        """使用vLLM生成回复（支持多模态，支持Qwen3-VL等MMLM模型）

        Args:
            messages: 输入消息列表
            stop: 停止字符串列表
        """
        try:
            from PIL import Image
            import base64
            from io import BytesIO

            # 检查是否为视觉模型并收集所有图片路径
            has_images = False
            image_paths = []
            if self.is_vision_model:
                for msg in messages:
                    if isinstance(msg.get('content'), list):
                        for item in msg['content']:
                            if isinstance(item, dict) and item.get('type') == 'image':
                                img_path = item.get('path')
                                if img_path and os.path.exists(img_path):
                                    has_images = True
                                    image_paths.append(img_path)

            # 根据模型类型选择不同的处理方式
            if has_images and self.is_vision_model:
                if self.model_type == "qwen2-vl":
                    return self._generate_vllm_qwen_vl(messages, image_paths, stop=stop)
                else:
                    return self._generate_vllm_multimodal_generic(messages, image_paths, stop=stop)
            else:
                return self._generate_vllm_text_only(messages, stop=stop)

        except Exception as e:
            print(f"Error generating with vLLM: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _generate_vllm_text_only(self, messages: List[Dict[str, str]], stop: List[str] = None) -> str:
        """vLLM纯文本生成"""
        try:
            print(f"Generating with vLLM (text mode)...")

            prompt_text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )

            # 构建带有 stop 参数的 sampling_params
            if stop:
                # 动态创建带 stop 的 SamplingParams
                from vllm import SamplingParams
                temp_sampling_params = SamplingParams(
                    temperature=0.0,
                    top_p=1.0,
                    top_k=1,
                    max_tokens=self.max_new_tokens,
                    stop=stop,
                )
                sampling_params = temp_sampling_params
            else:
                sampling_params = self.sampling_params

            outputs = self.model.generate(
                [prompt_text],
                sampling_params=sampling_params
            )
            
            if outputs and outputs[0].outputs:
                response = outputs[0].outputs[0].text
                print(f"✓ vLLM text response: {len(response)} chars")
                return response.strip()
            else:
                print("Warning: vLLM returned empty output")
                return None
                
        except Exception as e:
            print(f"Error in text-only generation: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _generate_vllm_qwen_vl(self, messages: List[Dict[str, str]], image_paths: List[str], stop: List[str] = None) -> str:
        """vLLM Qwen2-VL/Qwen3-VL 专用多模态生成方法

        Args:
            messages: 输入消息列表
            image_paths: 图片路径列表
            stop: 停止字符串列表
        """
        try:
            print(f"Processing Qwen-VL multimodal input with {len(image_paths)} image(s)...")

            from qwen_vl_utils import process_vision_info

            qwen_messages = []
            for msg in messages:
                role = msg['role']
                content = msg.get('content', '')

                if role == 'system':
                    # System message
                    if isinstance(content, str):
                        qwen_messages.append({
                            'role': 'system',
                            'content': content
                        })
                    elif isinstance(content, list):
                        text_parts = []
                        for item in content:
                            if isinstance(item, dict) and item.get('type') == 'text':
                                text_parts.append(item.get('text', ''))
                        qwen_messages.append({
                            'role': 'system',
                            'content': '\n'.join(text_parts)
                        })

                elif role == 'user':
                    # User message 处理
                    if isinstance(content, list):
                        new_content = []
                        for item in content:
                            if isinstance(item, dict):
                                if item.get('type') == 'image':
                                    img_path = item.get('path')
                                    if img_path and os.path.exists(img_path):
                                        new_content.append({
                                            'type': 'image',
                                            'image': os.path.abspath(img_path)
                                        })
                                elif item.get('type') == 'text':
                                    new_content.append({
                                        'type': 'text',
                                        'text': item.get('text', '')
                                    })
                        qwen_messages.append({
                            'role': 'user',
                            'content': new_content
                        })
                    elif isinstance(content, str):
                        qwen_messages.append({
                            'role': 'user',
                            'content': content
                        })

            # 使用 process_vision_info 提取图像和视频信息
            image_inputs, video_inputs, video_kwargs = process_vision_info(
                qwen_messages,
                image_patch_size=self.processor.image_processor.patch_size if hasattr(self.processor, 'image_processor') else None,
                return_video_kwargs=True,
                return_video_metadata=True
            )

            # 构建多模态数据
            mm_data = {}
            if image_inputs is not None:
                mm_data['image'] = image_inputs
            if video_inputs is not None:
                mm_data['video'] = video_inputs

            # 应用 chat template 生成 prompt
            prompt_text = self.processor.apply_chat_template(
                qwen_messages,
                tokenize=False,
                add_generation_prompt=True
            )

            if mm_data:
                print(f"✓ Prepared multimodal data: {list(mm_data.keys())}")

            # 创建带 stop 参数的 sampling_params
            from vllm import SamplingParams
            if stop:
                qwen_sampling_params = SamplingParams(
                    temperature=0.0,
                    top_p=1.0,
                    top_k=1,
                    max_tokens=self.max_new_tokens,
                    stop=stop,
                )
            else:
                qwen_sampling_params = self.sampling_params

            # vLLM 生成 - 使用 vLLM 0.14.0+ 的字典格式输入
            outputs = None
            error_msg = ""

            try:
                print("Using vLLM 0.11.0+ multi_modal_data API...")
                if mm_data:
                    request = {
                        "prompt": prompt_text,
                        "multi_modal_data": mm_data
                    }
                    if video_kwargs:
                        request["mm_processor_kwargs"] = video_kwargs
                    outputs = self.model.generate(
                        [request],
                        sampling_params=qwen_sampling_params
                    )
                else:
                    outputs = self.model.generate(
                        [prompt_text],
                        sampling_params=qwen_sampling_params
                    )
                print("✓ Successfully used dict format API")
            except Exception as e1:
                error_msg = str(e1)
                print(f"Dict format API failed: {e1}")

                # 降级方案：使用 multi_modal_data 参数
                try:
                    print("Trying multi_modal_data parameter...")
                    if mm_data:
                        outputs = self.model.generate(
                            [prompt_text],
                            sampling_params=qwen_sampling_params,
                            multi_modal_data=mm_data
                        )
                    else:
                        outputs = self.model.generate(
                            [prompt_text],
                            sampling_params=qwen_sampling_params
                        )
                    print("✓ Successfully used multi_modal_data parameter")
                except Exception as e2:
                    error_msg += f"\nmulti_modal_data parameter failed: {e2}"
                    print(f"multi_modal_data parameter failed: {e2}")
                    raise RuntimeError(
                        f"All vLLM multimodal APIs failed.\n"
                        f"Last error: {error_msg}\n\n"
                        f"建议解决方案:\n"
                        f"1. 确保 vLLM 版本 >= 0.11.0\n"
                        f"2. 使用 transformers 后端 (--backend transformers)"
                    )

            if outputs and outputs[0].outputs:
                response = outputs[0].outputs[0].text
                print(f"✓ Qwen-VL multimodal response: {len(response)} chars")
                return response.strip()
            else:
                print("Warning: Qwen-VL returned empty output")
                return None

        except ImportError:
            print("Warning: qwen_vl_utils not installed. Using legacy method.")
            print("Install with: pip install qwen-vl-utils>=0.0.14")
            return self._generate_vllm_qwen_vl_legacy(messages, image_paths, stop=stop)
        except Exception as e:
            print(f"Error in Qwen-VL generation: {e}")
            import traceback
            traceback.print_exc()
            raise

    def _generate_vllm_qwen_vl_legacy(self, messages: List[Dict[str, str]], image_paths: List[str], stop: List[str] = None) -> str:
        """vLLM Qwen2-VL/Qwen3-VL 专用多模态生成方法 (Legacy版本，无qwen_vl_utils)"""
        try:
            print(f"Processing Qwen-VL multimodal input (legacy) with {len(image_paths)} image(s)...")

            # 转换消息格式，构建符合Qwen-VL的输入
            converted_messages = []

            for msg in messages:
                role = msg['role']
                content = msg.get('content', '')

                if role == 'system':
                    if isinstance(content, str):
                        converted_messages.append({'role': 'system', 'content': content})
                    elif isinstance(content, list):
                        text_parts = []
                        for item in content:
                            if isinstance(item, dict) and item.get('type') == 'text':
                                text_parts.append(item.get('text', ''))
                        converted_messages.append({'role': 'system', 'content': '\n'.join(text_parts)})

                elif role == 'user':
                    if isinstance(content, list):
                        new_content = []
                        for item in content:
                            if isinstance(item, dict):
                                if item.get('type') == 'image':
                                    new_content.append(f"<|image_pad|>")
                                elif item.get('type') == 'text':
                                    new_content.append(item.get('text', ''))
                        combined_text = '\n'.join(new_content)
                        converted_messages.append({'role': 'user', 'content': combined_text})
                    elif isinstance(content, str):
                        converted_messages.append({'role': 'user', 'content': content})

            # 应用chat template
            prompt_text = self.tokenizer.apply_chat_template(
                converted_messages,
                tokenize=False,
                add_generation_prompt=True
            )

            # 加载图像
            images = []
            for img_path in image_paths:
                if os.path.exists(img_path):
                    img = Image.open(img_path)
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                    images.append(img)

            if images:
                print(f"✓ Prepared {len(images)} image(s) for Qwen-VL")

            # 创建带 stop 参数的 sampling_params
            from vllm import SamplingParams
            if stop:
                legacy_sampling_params = SamplingParams(
                    temperature=0.0,
                    top_p=1.0,
                    top_k=1,
                    max_tokens=self.max_new_tokens,
                    stop=stop,
                )
            else:
                legacy_sampling_params = self.sampling_params

            outputs = None
            if images:
                request = {"prompt": prompt_text, "multi_modal_data": {"image": images}}
                outputs = self.model.generate([request], sampling_params=legacy_sampling_params)
            else:
                outputs = self.model.generate([prompt_text], sampling_params=legacy_sampling_params)

            if outputs and outputs[0].outputs:
                response = outputs[0].outputs[0].text
                print(f"✓ Qwen-VL multimodal response: {len(response)} chars")
                return response.strip()
            else:
                return None

        except Exception as e:
            print(f"Error in Qwen-VL legacy generation: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _generate_vllm_multimodal_generic(self, messages: List[Dict[str, str]], image_paths: List[str], stop: List[str] = None) -> str:
        """vLLM通用多模态生成方法（非Qwen-VL模型）

        Args:
            messages: 输入消息列表
            image_paths: 图片路径列表
            stop: 停止字符串列表
        """
        try:
            print(f"Processing multimodal input with {len(image_paths)} image(s) (generic method)...")

            converted_messages = []

            for msg in messages:
                role = msg['role']
                content = msg.get('content', '')

                if role == 'system':
                    if isinstance(content, str):
                        converted_messages.append({
                            'role': 'system',
                            'content': content
                        })
                    elif isinstance(content, list):
                        text_parts = []
                        for item in content:
                            if isinstance(item, dict) and item.get('type') == 'text':
                                text_parts.append(item.get('text', ''))
                        converted_messages.append({
                            'role': 'system',
                            'content': '\n'.join(text_parts)
                        })
                
                elif role == 'user':
                    if isinstance(content, list):
                        text_parts = []
                        for item in content:
                            if isinstance(item, dict):
                                if item.get('type') == 'text':
                                    text_parts.append(item.get('text', ''))
                        
                        converted_messages.append({
                            'role': 'user',
                            'content': '\n'.join(text_parts)
                        })
                    elif isinstance(content, str):
                        converted_messages.append({
                            'role': 'user',
                            'content': content
                        })
            
            # 生成prompt
            prompt_text = self.tokenizer.apply_chat_template(
                converted_messages,
                tokenize=False,
                add_generation_prompt=True
            )
            
            # 加载图像数据
            images = []
            if image_paths:
                for img_path in image_paths:
                    if os.path.exists(img_path):
                        img = Image.open(img_path)
                        if img.mode != 'RGB':
                            img = img.convert('RGB')
                        images.append(img)
            
            if images:
                print(f"✓ Prepared {len(images)} image(s)")

            # 创建带 stop 参数的 sampling_params
            from vllm import SamplingParams
            if stop:
                generic_sampling_params = SamplingParams(
                    temperature=0.0,
                    top_p=1.0,
                    top_k=1,
                    max_tokens=self.max_new_tokens,
                    stop=stop,
                )
            else:
                generic_sampling_params = self.sampling_params

            # vLLM生成 - 使用vLLM 0.11.0+的正确API
            outputs = None
            error_msg = ""

            # 方案1: 使用字典格式的输入 (vLLM 0.11.0+推荐方式)
            try:
                print("Trying vLLM 0.11.0+ multi_modal_data API (dict format)...")
                if images:
                    request = {
                        "prompt": prompt_text,
                        "multi_modal_data": {"image": images}
                    }
                    outputs = self.model.generate(
                        [request],
                        sampling_params=generic_sampling_params
                    )
                    print("✓ Successfully used dict format API")
                else:
                    outputs = self.model.generate(
                        [prompt_text],
                        sampling_params=generic_sampling_params
                    )
                    print("✓ Text-only generation")
            except Exception as e1:
                error_msg = str(e1)
                print(f"Dict format API failed: {e1}")

                # 方案2: 尝试直接传入multi_modal_data参数
                try:
                    print("Trying multi_modal_data parameter...")
                    if images:
                        outputs = self.model.generate(
                            [prompt_text],
                            sampling_params=generic_sampling_params,
                            multi_modal_data={"image": images}
                        )
                    else:
                        outputs = self.model.generate(
                            [prompt_text],
                            sampling_params=generic_sampling_params
                        )
                    print("✓ Successfully used multi_modal_data parameter")
                except Exception as e2:
                    error_msg += f"\nmulti_modal_data parameter failed: {e2}"
                    print(f"multi_modal_data parameter failed: {e2}")

                    # 方案3: 降级到文本模式
                    print("All vLLM multimodal APIs failed. Falling back to text-only mode...")
                    return self._generate_vllm_text_only(messages, stop=stop)
            
            if outputs and outputs[0].outputs:
                response = outputs[0].outputs[0].text
                print(f"✓ vLLM multimodal response: {len(response)} chars")
                return response.strip()
            else:
                print("Warning: vLLM returned empty output")
                return None

        except Exception as e:
            print(f"Error in generic multimodal generation: {e}")
            import traceback
            traceback.print_exc()
            # vLLM多模态失败时降级到文本模式
            print("Falling back to text-only mode...")
            return self._generate_vllm_text_only(messages, stop=stop)
