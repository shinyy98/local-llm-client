"""
本地大模型调用工具类
设计原则：易用、灵活、可扩展、配置驱动
"""
import json
import os
import base64
from pathlib import Path
from typing import Dict, List, Optional, Union, Any
import httpx
from openai import OpenAI
from openai.types.chat import ChatCompletion

class LocalLLMClient:
    """本地大模型统一调用客户端"""
    
    def __init__(self, config_path: str = None):
        """
        初始化客户端，加载配置文件
        
        Args:
            config_path: 配置文件路径。如果为 None，则默认使用与本模块文件同目录下的 model_config.json。
        """
        if config_path is None:
            # 核心修改：获取当前.py文件所在的目录，并构造同级配置文件的绝对路径
            base_dir = Path(__file__).parent
            config_path = str(base_dir / "model_config.json")
        
        self.config_path = config_path
        self.models_config = self._load_config()
        self.clients = {}  # 缓存已创建的客户端
        self._init_clients()
    
    def _load_config(self) -> Dict:
        """加载配置文件"""
        config_file = Path(self.config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"配置文件 {self.config_path} 不存在")
        
        with open(config_file, 'r', encoding='utf-8') as f:
            config = json.load(f)
        return config
    
    def _create_http_client(self) -> httpx.Client:
        """创建自定义HTTP客户端（遵循用户要求）"""
        return httpx.Client(
            proxy=None,          # 规则1：不经过任何中转站
            timeout=30.0,        # 规则2：30秒没响应就放弃
            trust_env=False,     # 规则3：别听默认设置的
            transport=httpx.HTTPTransport(retries=3)  # 规则4：失败就重试3次
        )
    
    def _init_clients(self):
        """初始化所有模型的客户端"""
        for model_name, model_config in self.models_config.get("models", {}).items():
            if model_config.get("model_type") not in ["RERANKER", "reranker"]:
                # 为每个模型创建专用的OpenAI客户端
                self.clients[model_name] = OpenAI(
                    base_url=model_config["base_url"],
                    api_key=model_config.get("api_key") or self.models_config["defaults"]["api_key"],
                    http_client=self._create_http_client()
                )
    
    def list_models(self) -> Dict[str, Dict]:
        """
        列出所有可用的模型及其信息
        
        Returns:
            模型名称到模型配置的映射字典
        """
        return {
            name: {
                "description": config.get("description", ""),
                "model_type": config.get("model_type", ""),
                "base_url": config.get("base_url", ""),
                "supported_tasks": self._get_supported_tasks(config.get("model_type", ""))
            }
            for name, config in self.models_config.get("models", {}).items()
        }
    
    def _get_supported_tasks(self, model_type: str) -> List[str]:
        """根据模型类型返回支持的任务列表"""
        task_map = {
            "TEXT": ["文本生成", "对话", "问答", "摘要"],
            "text": ["文本生成", "对话", "问答", "摘要", "推理"],
            "MULTIMODAL": ["多模态理解", "图像分析", "图文问答"],
            "EMBEDDING": ["文本嵌入", "向量化"],
            "RERANKER": ["重排序", "相关性评分"],
            "reranker": ["重排序", "相关性评分"]
        }
        return task_map.get(model_type, ["通用任务"])
    
    def get_model_info(self, model_name: str) -> Optional[Dict]:
        """
        获取指定模型的详细信息
        
        Args:
            model_name: 模型名称
            
        Returns:
            模型配置信息，如果不存在则返回None
        """
        if model_name in self.models_config.get("models", {}):
            config = self.models_config["models"][model_name].copy()
            config["supported_tasks"] = self._get_supported_tasks(config.get("model_type", ""))
            return config
        return None
    
    def chat_completion(
        self,
        model_name: str,
        messages: List[Dict[str, str]],
        **kwargs
    ) -> Union[ChatCompletion, Dict]:
        """
        通用文本对话调用
        
        Args:
            model_name: 模型名称（如qwen3_instruct, deepseek_v3等）
            messages: 消息列表，格式如[{"role": "user", "content": "你好"}]
            **kwargs: 其他OpenAI API参数（如temperature, max_tokens等）
            
        Returns:
            OpenAI的ChatCompletion对象或错误信息
        """
        if model_name not in self.clients:
            raise ValueError(f"模型 {model_name} 不存在或未初始化")
        
        # 获取模型实际名称
        model_id = self.models_config["models"][model_name]["model"]
        
        # 默认参数
        default_params = {
            "model": model_id,
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": 2000
        }
        
        # 更新用户自定义参数
        default_params.update(kwargs)
        
        try:
            return self.clients[model_name].chat.completions.create(**default_params)
        except Exception as e:
            return {"error": str(e), "model": model_name}
    
    def multimodal_analysis(
        self,
        image_paths: Union[str, List[str]],
        prompt: str = "请描述这张图片",
        **kwargs
    ) -> Union[ChatCompletion, Dict]:
        """
        多模态模型分析图片
        
        Args:
            image_paths: 图片路径（单个字符串或路径列表）
            prompt: 分析提示词
            **kwargs: 其他OpenAI API参数
            
        Returns:
            分析结果
        """
        model_name = "qwen3_vl"
        if model_name not in self.clients:
            raise ValueError(f"多模态模型 {model_name} 未配置")
        
        # 确保image_paths是列表
        if isinstance(image_paths, str):
            image_paths = [image_paths]
        
        # 准备消息内容
        content = [{"type": "text", "text": prompt}]
        
        # 添加所有图片
        for img_path in image_paths:
            img_path = Path(img_path)
            if not img_path.exists():
                raise FileNotFoundError(f"图片文件不存在: {img_path}")
            
            # 读取图片并转换为base64
            with open(img_path, "rb") as img_file:
                base64_image = base64.b64encode(img_file.read()).decode('utf-8')
            
            # 根据图片类型确定MIME类型
            ext = img_path.suffix.lower()
            mime_type = f"image/{ext[1:]}" if ext in ['.jpg', '.jpeg', '.png', '.gif', '.bmp'] else "image/jpeg"
            
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{mime_type};base64,{base64_image}"
                }
            })
        
        messages = [{"role": "user", "content": content}]
        
        # 调用多模态模型
        return self.chat_completion(model_name, messages, **kwargs)
    
    def get_embeddings(
        self,
        texts: Union[str, List[str]],
        model_name: str = "bge_embedding",
        **kwargs
    ) -> Dict:
        """
        获取文本嵌入向量
        
        Args:
            texts: 文本或文本列表
            model_name: 嵌入模型名称
            **kwargs: 其他参数
            
        Returns:
            嵌入向量结果
        """
        if model_name not in self.models_config.get("models", {}):
            raise ValueError(f"嵌入模型 {model_name} 未配置")
        
        # 确保texts是列表
        if isinstance(texts, str):
            texts = [texts]
        
        config = self.models_config["models"][model_name]
        client = OpenAI(
            base_url=config["base_url"],
            api_key=config.get("api_key") or self.models_config["defaults"]["api_key"],
            http_client=self._create_http_client()
        )
        
        try:
            response = client.embeddings.create(
                model=config["model"],
                input=texts,
                **kwargs
            )
            return {
                "embeddings": [item.embedding for item in response.data],
                "model": model_name
            }
        except Exception as e:
            return {"error": str(e), "model": model_name}
    

    def rerank(
        self,
        query: str,
        documents: List[str],
        model_name: str = "bge_reranker",
        top_k: int = 3,
        **kwargs
    ) -> Dict:
        """
        文档重排序
        
        Args:
            query: 查询文本
            documents: 文档列表
            model_name: 重排序模型名称
            top_k: 返回top_k个结果
            **kwargs: 其他参数
            
        Returns:
            重排序结果
        """
        if model_name not in self.models_config.get("models", {}):
            raise ValueError(f"重排序模型 {model_name} 未配置")
        
        config = self.models_config["models"][model_name]
        
        # 为重排序模型创建专用的 HTTP 客户端
        http_client = self._create_http_client()
        base_url = config["base_url"]
        api_key = config.get("api_key") or self.models_config["defaults"]["api_key"]
        
        # 准备请求头
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
        
        # 构建重排序请求体
        request_data = {
            "model": config["model"],
            "query": query,
            "documents": documents,
            "top_n": top_k
        }
        
        try:
            # 发送 POST 请求到重排序 API
            # 注意：不同重排序模型的 API 端点可能不同
            # 这里假设端点格式为 {base_url}/rerank
            response = http_client.post(
                url=f"{base_url}/rerank",
                headers=headers,
                json=request_data,
                timeout=30.0
            )
            
            # 检查响应
            if response.status_code == 200:
                data = response.json()
                
                # 解析响应格式（根据实际 API 调整）
                results = []
                if "results" in data:
                    # 格式1: 有 results 字段
                    for result in data["results"]:
                        results.append({
                            "index": result.get("index", 0),
                            "document": documents[result.get("index", 0)],
                            "relevance_score": result.get("score", 0.0),
                            "rank": result.get("rank", 0)
                        })
                elif "data" in data:
                    # 格式2: 有 data 字段
                    for i, item in enumerate(data["data"]):
                        results.append({
                            "index": i,
                            "document": documents[i],
                            "relevance_score": item.get("score", 0.0),
                            "rank": i + 1
                        })
                else:
                    # 格式3: 直接返回数组
                    for i, score in enumerate(data):
                        results.append({
                            "index": i,
                            "document": documents[i],
                            "relevance_score": score,
                            "rank": i + 1
                        })
                
                # 按相关度分数排序
                results.sort(key=lambda x: x["relevance_score"], reverse=True)
                
                # 只保留 top_k
                results = results[:top_k]
                
                return {
                    "query": query,
                    "results": results,
                    "model": model_name,
                    "status": "success"
                }
            else:
                return {
                    "error": f"API请求失败: {response.status_code}",
                    "details": response.text,
                    "model": model_name
                }
                
        except Exception as e:
            return {"error": str(e), "model": model_name}
        finally:
            http_client.close()    


    def call_model(
        self,
        model_name: str,
        **kwargs
    ) -> Any:
        """
        通用模型调用方法（根据模型类型自动选择调用方式）
        
        Args:
            model_name: 模型名称
            **kwargs: 根据模型类型传入不同参数
            
        Returns:
            调用结果
        """
        model_config = self.get_model_info(model_name)
        if not model_config:
            raise ValueError(f"模型 {model_name} 不存在")
        
        model_type = model_config.get("model_type", "").upper()
        
        if model_type in ["MULTIMODAL"]:
            # 多模态模型调用
            if "image_paths" not in kwargs:
                raise ValueError("多模态模型需要提供image_paths参数")
            return self.multimodal_analysis(**kwargs)
        
        elif model_type in ["EMBEDDING"]:
            # 嵌入模型调用
            if "texts" not in kwargs:
                raise ValueError("嵌入模型需要提供texts参数")
            return self.get_embeddings(**kwargs)
        
        elif model_type in ["RERANKER", "reranker"]:
            # 重排序模型调用
            if "query" not in kwargs or "documents" not in kwargs:
                raise ValueError("重排序模型需要提供query和documents参数")
            return self.rerank(**kwargs)
        
        else:
            # 文本模型调用
            if "messages" not in kwargs:
                raise ValueError("文本模型需要提供messages参数")
            return self.chat_completion(model_name, **kwargs)

def create_global_client():
    """创建全局客户端实例的辅助函数"""
    try:
        return LocalLLMClient()
    except FileNotFoundError as e:
        print(f"警告: {e}")
        print("请确保 model_config.json 文件存在于当前目录")
        print("或者使用 LocalLLMClient(config_path='your_config_path') 指定配置文件路径")
        return None
    except Exception as e:
        print(f"初始化客户端时发生错误: {e}")
        return None

# 尝试创建全局客户端
llm_client = create_global_client()