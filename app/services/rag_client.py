"""
RAG 自动化测试系统 - RAG 服务客户端模块
提供 RAG 服务调用接口，支持 Mock 模式和真实 API 调用
"""
import time
import random
from typing import List, Optional
from abc import ABC, abstractmethod

from app.config import Config
from app.models.models import RAGResponse


class BaseRAGClient(ABC):
    """RAG 客户端抽象基类"""
    
    @abstractmethod
    def invoke(self, query: str) -> RAGResponse:
        """
        调用 RAG 服务
        
        Args:
            query: 用户问题
            
        Returns:
            RAGResponse: RAG 服务响应
        """
        pass


class MockRAGClient(BaseRAGClient):
    """
    Mock RAG 客户端（用于演示和测试）
    返回模拟的 RAG 响应数据
    """
    
    # 预定义的模拟答案库，用于生成更真实的响应
    MOCK_ANSWERS = [
        "根据检索到的文档，这个问题的答案是相关的信息内容。",
        "基于知识库的分析，我们可以得出以下结论：这是一个有效的回答示例。",
        "检索结果显示，该问题的标准答案包含关键信息点。",
        "综合多个文档片段，生成的答案应该准确反映原始信息。",
        "通过语义匹配和文档检索，我们找到了相关的答案内容。"
    ]
    
    # 预定义的模拟上下文
    MOCK_CONTEXTS = [
        "这是参考文档片段 1，包含相关背景信息。",
        "这是参考文档片段 2，提供了额外的细节说明。",
        "这是参考文档片段 3，补充了重要的上下文内容。"
    ]
    
    def invoke(self, query: str) -> RAGResponse:
        """
        模拟调用 RAG 服务
        
        Args:
            query: 用户问题
            
        Returns:
            RAGResponse: 模拟的 RAG 响应
        """
        start_time = time.time()
        
        try:
            # 模拟网络延迟 (100-500ms)
            time.sleep(random.uniform(0.1, 0.5))
            
            # 随机选择一个模拟答案
            answer = random.choice(self.MOCK_ANSWERS)
            
            # 随机选择 1-3 个模拟上下文
            num_contexts = random.randint(1, 3)
            contexts = random.sample(self.MOCK_CONTEXTS, num_contexts)
            
            # 计算延迟
            latency_ms = (time.time() - start_time) * 1000
            
            # 小概率模拟失败（用于测试错误处理）
            if random.random() < 0.05:  # 5% 失败率
                return RAGResponse(
                    answer="",
                    retrieved_contexts=[],
                    latency_ms=latency_ms,
                    success=False,
                    error_message="模拟的服务暂时不可用"
                )
            
            return RAGResponse(
                answer=answer,
                retrieved_contexts=contexts,
                latency_ms=latency_ms,
                success=True
            )
            
        except Exception as e:
            return RAGResponse(
                answer="",
                retrieved_contexts=[],
                success=False,
                error_message=f"Mock 调用失败：{str(e)}"
            )


class RealRAGClient(BaseRAGClient):
    """
    真实 RAG 服务客户端
    通过 HTTP 请求调用真实的 RAG API
    
    【重要】请在此处填入真实的 API URL 和 Header 配置
    """
    
    def __init__(self, api_url: Optional[str] = None, api_key: Optional[str] = None, timeout: int = 30):
        """
        初始化真实 RAG 客户端
        
        Args:
            api_url: RAG API 地址（若不提供则从 Config 读取）
            api_key: API Key（若不提供则从 Config 读取）
            timeout: 请求超时时间（秒）
        """
        # 【重要】请确保在 .env 文件中配置正确的 RAG_API_URL
        self.api_url = api_url or Config.RAG_API_URL
        # 【重要】如果 API 需要认证，请在 .env 文件中配置 RAG_API_KEY
        self.api_key = api_key or Config.RAG_API_KEY
        self.timeout = timeout or Config.RAG_TIMEOUT
        
        # 延迟导入 requests，避免不必要的依赖
        try:
            import requests
            self.requests = requests
        except ImportError:
            raise ImportError("请安装 requests 库：pip install requests")
    
    def invoke(self, query: str) -> RAGResponse:
        """
        调用真实的 RAG 服务 API
        
        Args:
            query: 用户问题
            
        Returns:
            RAGResponse: RAG 服务响应
            
        【重要】以下代码需要根据您实际的 RAG API 接口进行调整：
        - 请求 URL
        - 请求方法（POST/GET）
        - 请求体格式（JSON 字段名）
        - 响应解析逻辑
        - 认证方式（Header 中的 API Key）
        """
        start_time = time.time()
        
        try:
            # 构建请求头
            headers = {
                'Content-Type': 'application/json',
                # 【重要】如果需要 API Key 认证，取消下面这行的注释
                # 'Authorization': f'Bearer {self.api_key}',
                # 或者根据您的 API 要求使用其他 Header 名称
                # 'X-API-Key': self.api_key,
            }
            
            # 添加 API Key（如果配置了）
            if self.api_key:
                headers['Authorization'] = f'Bearer {self.api_key}'
            
            # 【重要】构建请求体，根据您的 API 接口调整字段名
            payload = {
                'query': query,
                # 可能还需要的其他字段：
                # 'top_k': 5,
                # 'max_tokens': 512,
            }
            
            # 发送 POST 请求
            # 【重要】如果您的 API 使用不同的 URL 或方法，请修改此处
            response = self.requests.post(
                self.api_url,
                json=payload,
                headers=headers,
                timeout=self.timeout
            )
            
            # 检查响应状态码
            response.raise_for_status()
            
            # 【重要】解析响应数据，根据您的 API 返回格式调整
            data = response.json()
            
            # 假设 API 返回格式为：{"answer": "...", "contexts": [...]}
            # 【重要】请根据实际 API 返回结构调整字段名
            answer = data.get('answer', data.get('response', ''))
            contexts = data.get('contexts', data.get('retrieved_docs', []))
            
            # 计算延迟
            latency_ms = (time.time() - start_time) * 1000
            
            return RAGResponse(
                answer=answer,
                retrieved_contexts=contexts if isinstance(contexts, list) else [contexts],
                latency_ms=latency_ms,
                success=True
            )
            
        except self.requests.exceptions.Timeout:
            return RAGResponse(
                answer="",
                retrieved_contexts=[],
                success=False,
                error_message=f"请求超时（>{self.timeout}秒）"
            )
        except self.requests.exceptions.ConnectionError as e:
            return RAGResponse(
                answer="",
                retrieved_contexts=[],
                success=False,
                error_message=f"连接失败：{str(e)}"
            )
        except self.requests.exceptions.HTTPError as e:
            return RAGResponse(
                answer="",
                retrieved_contexts=[],
                success=False,
                error_message=f"HTTP 错误：{str(e)}"
            )
        except Exception as e:
            return RAGResponse(
                answer="",
                retrieved_contexts=[],
                success=False,
                error_message=f"调用失败：{str(e)}"
            )


def get_rag_client() -> BaseRAGClient:
    """
    工厂函数：根据配置返回合适的 RAG 客户端实例
    
    Returns:
        BaseRAGClient: RAG 客户端实例
    """
    if Config.USE_MOCK_RAG:
        return MockRAGClient()
    else:
        return RealRAGClient()
