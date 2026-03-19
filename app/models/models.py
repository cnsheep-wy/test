"""
RAG 自动化测试系统 - 数据模型模块
定义测试用例、评估结果等核心数据结构
"""
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from datetime import datetime


@dataclass
class TestCase:
    """单个测试用例数据模型"""
    query: str  # 用户问题
    ground_truth_answer: str  # 标准答案
    ground_truth_context: Optional[str] = None  # 可选的标准参考文档片段
    case_id: int = 0  # 用例 ID
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            'case_id': self.case_id,
            'query': self.query,
            'ground_truth_answer': self.ground_truth_answer,
            'ground_truth_context': self.ground_truth_context or ''
        }


@dataclass
class RAGResponse:
    """RAG 服务响应数据模型"""
    answer: str  # 生成的答案
    retrieved_contexts: List[str] = field(default_factory=list)  # 检索到的文档片段
    latency_ms: float = 0.0  # 响应延迟（毫秒）
    success: bool = True  # 调用是否成功
    error_message: Optional[str] = None  # 错误信息（如果失败）
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            'answer': self.answer,
            'retrieved_contexts': self.retrieved_contexts,
            'latency_ms': self.latency_ms,
            'success': self.success,
            'error_message': self.error_message
        }


@dataclass
class EvaluationResult:
    """单个测试用例的评估结果"""
    test_case: TestCase  # 原始测试用例
    rag_response: RAGResponse  # RAG 响应
    accuracy_score: float = 0.0  # 准确率得分（0-1）
    recall_score: float = 0.0  # 召回率得分（0-1）
    is_correct: bool = False  # 是否判定为正确
    evaluation_details: Dict[str, Any] = field(default_factory=dict)  # 详细评估信息
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            'case_id': self.test_case.case_id,
            'query': self.test_case.query,
            'ground_truth_answer': self.test_case.ground_truth_answer,
            'rag_answer': self.rag_response.answer,
            'accuracy_score': round(self.accuracy_score, 4),
            'recall_score': round(self.recall_score, 4),
            'is_correct': self.is_correct,
            'latency_ms': round(self.rag_response.latency_ms, 2),
            'evaluation_details': self.evaluation_details
        }


@dataclass
class EvaluationReport:
    """完整评估报告数据模型"""
    report_id: str  # 报告唯一标识
    total_cases: int  # 总用例数
    successful_cases: int  # 成功处理的用例数
    failed_cases: int  # 失败的用例数
    average_accuracy: float  # 平均准确率
    average_recall: float  # 平均召回率
    total_latency_ms: float  # 总耗时（毫秒）
    results: List[EvaluationResult] = field(default_factory=list)  # 所有评估结果
    created_at: datetime = field(default_factory=datetime.now)  # 创建时间
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            'report_id': self.report_id,
            'total_cases': self.total_cases,
            'successful_cases': self.successful_cases,
            'failed_cases': self.failed_cases,
            'average_accuracy': round(self.average_accuracy, 4),
            'average_recall': round(self.average_recall, 4),
            'total_latency_ms': round(self.total_latency_ms, 2),
            'created_at': self.created_at.isoformat(),
            'results': [r.to_dict() for r in self.results]
        }
    
    def get_accuracy_distribution(self) -> Dict[str, int]:
        """获取准确率分布统计"""
        distribution = {'excellent': 0, 'good': 0, 'fair': 0, 'poor': 0}
        for result in self.results:
            if result.accuracy_score >= 0.9:
                distribution['excellent'] += 1
            elif result.accuracy_score >= 0.7:
                distribution['good'] += 1
            elif result.accuracy_score >= 0.5:
                distribution['fair'] += 1
            else:
                distribution['poor'] += 1
        return distribution
    
    def get_recall_distribution(self) -> Dict[str, int]:
        """获取召回率分布统计"""
        distribution = {'excellent': 0, 'good': 0, 'fair': 0, 'poor': 0}
        for result in self.results:
            if result.recall_score >= 0.9:
                distribution['excellent'] += 1
            elif result.recall_score >= 0.7:
                distribution['good'] += 1
            elif result.recall_score >= 0.5:
                distribution['fair'] += 1
            else:
                distribution['poor'] += 1
        return distribution
