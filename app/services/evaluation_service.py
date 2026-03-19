"""
RAG 自动化测试系统 - 评估服务模块
协调 RAG 调用、评估和报告生成的核心业务逻辑
支持并发处理和进度跟踪
"""
import uuid
import time
import json
import os
from typing import List, Dict, Any, Optional, Callable
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

from app.config import Config
from app.models.models import (
    TestCase, RAGResponse, EvaluationResult, EvaluationReport
)
from app.services.rag_client import get_rag_client, BaseRAGClient
from app.services.evaluator import Evaluator


class EvaluationService:
    """
    评估服务类
    负责协调整个评估流程：RAG 调用 -> 结果评估 -> 报告生成
    """
    
    def __init__(self):
        """初始化评估服务"""
        self.rag_client: Optional[BaseRAGClient] = None
        self.evaluator: Optional[Evaluator] = None
        self._progress_callbacks: Dict[str, Callable] = {}
    
    def _init_components(self):
        """懒加载初始化组件"""
        if self.rag_client is None:
            self.rag_client = get_rag_client()
        if self.evaluator is None:
            self.evaluator = Evaluator(
                similarity_threshold=Config.SIMILARITY_THRESHOLD
            )
    
    def evaluate_single(self, test_case: TestCase) -> EvaluationResult:
        """
        评估单个测试用例
        
        Args:
            test_case: 测试用例
            
        Returns:
            EvaluationResult: 评估结果
        """
        self._init_components()
        
        # 调用 RAG 服务
        rag_response = self.rag_client.invoke(test_case.query)
        
        # 如果 RAG 调用失败，返回失败的评估结果
        if not rag_response.success:
            return EvaluationResult(
                test_case=test_case,
                rag_response=rag_response,
                accuracy_score=0.0,
                recall_score=0.0,
                is_correct=False,
                evaluation_details={'error': rag_response.error_message}
            )
        
        # 执行评估
        eval_result = self.evaluator.evaluate_case(
            predicted_answer=rag_response.answer,
            retrieved_contexts=rag_response.retrieved_contexts,
            ground_truth_answer=test_case.ground_truth_answer,
            ground_truth_context=test_case.ground_truth_context
        )
        
        # 构建评估结果对象
        return EvaluationResult(
            test_case=test_case,
            rag_response=rag_response,
            accuracy_score=eval_result['accuracy_score'],
            recall_score=eval_result['recall_score'],
            is_correct=eval_result['is_correct'],
            evaluation_details=eval_result['evaluation_details']
        )
    
    def evaluate_batch(
        self,
        test_cases: List[TestCase],
        progress_callback: Optional[Callable[[int, int], None]] = None,
        use_concurrent: bool = True
    ) -> EvaluationReport:
        """
        批量评估测试用例
        
        Args:
            test_cases: 测试用例列表
            progress_callback: 进度回调函数 (current, total)
            use_concurrent: 是否使用并发处理
            
        Returns:
            EvaluationReport: 评估报告
        """
        self._init_components()
        
        report_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        
        results: List[EvaluationResult] = []
        successful_count = 0
        failed_count = 0
        total_latency = 0.0
        
        total_cases = len(test_cases)
        
        if use_concurrent and total_cases > 1:
            # 并发处理模式
            max_workers = min(Config.MAX_CONCURRENT_WORKERS, total_cases)
            
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # 提交所有任务
                future_to_case = {
                    executor.submit(self.evaluate_single, case): case
                    for case in test_cases
                }
                
                # 收集结果
                completed = 0
                for future in as_completed(future_to_case):
                    try:
                        result = future.result()
                        results.append(result)
                        
                        if result.rag_response.success:
                            successful_count += 1
                            total_latency += result.rag_response.latency_ms
                        else:
                            failed_count += 1
                        
                        # 更新进度
                        completed += 1
                        if progress_callback:
                            progress_callback(completed, total_cases)
                            
                    except Exception as e:
                        # 处理异常情况
                        case = future_to_case[future]
                        failed_count += 1
                        error_result = EvaluationResult(
                            test_case=case,
                            rag_response=RAGResponse(
                                answer="",
                                success=False,
                                error_message=f"评估异常：{str(e)}"
                            ),
                            accuracy_score=0.0,
                            recall_score=0.0,
                            is_correct=False
                        )
                        results.append(error_result)
                        
                        completed += 1
                        if progress_callback:
                            progress_callback(completed, total_cases)
        else:
            # 串行处理模式
            for i, case in enumerate(test_cases):
                try:
                    result = self.evaluate_single(case)
                    results.append(result)
                    
                    if result.rag_response.success:
                        successful_count += 1
                        total_latency += result.rag_response.latency_ms
                    else:
                        failed_count += 1
                    
                    # 更新进度
                    if progress_callback:
                        progress_callback(i + 1, total_cases)
                        
                except Exception as e:
                    failed_count += 1
                    error_result = EvaluationResult(
                        test_case=case,
                        rag_response=RAGResponse(
                            answer="",
                            success=False,
                            error_message=f"评估异常：{str(e)}"
                        ),
                        accuracy_score=0.0,
                        recall_score=0.0,
                        is_correct=False
                    )
                    results.append(error_result)
                    
                    if progress_callback:
                        progress_callback(i + 1, total_cases)
        
        # 计算平均指标
        valid_results = [r for r in results if r.rag_response.success]
        
        if valid_results:
            average_accuracy = sum(r.accuracy_score for r in valid_results) / len(valid_results)
            average_recall = sum(r.recall_score for r in valid_results) / len(valid_results)
        else:
            average_accuracy = 0.0
            average_recall = 0.0
        
        total_time_ms = (time.time() - start_time) * 1000
        
        # 构建评估报告
        report = EvaluationReport(
            report_id=report_id,
            total_cases=total_cases,
            successful_cases=successful_count,
            failed_cases=failed_count,
            average_accuracy=average_accuracy,
            average_recall=average_recall,
            total_latency_ms=total_time_ms,
            results=results
        )
        
        return report
    
    def save_report(self, report: EvaluationReport) -> str:
        """
        保存评估报告到文件
        
        Args:
            report: 评估报告对象
            
        Returns:
            str: 保存的文件路径
        """
        # 确保报告目录存在
        os.makedirs(Config.REPORTS_FOLDER, exist_ok=True)
        
        # 生成文件名
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"report_{report.report_id}_{timestamp}.json"
        file_path = os.path.join(Config.REPORTS_FOLDER, filename)
        
        # 保存为 JSON
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)
        
        return file_path
    
    def export_report_csv(self, report: EvaluationReport) -> str:
        """
        导出评估报告为 CSV 格式
        
        Args:
            report: 评估报告对象
            
        Returns:
            str: 保存的文件路径
        """
        import csv
        
        os.makedirs(Config.REPORTS_FOLDER, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"report_{report.report_id}_{timestamp}.csv"
        file_path = os.path.join(Config.REPORTS_FOLDER, filename)
        
        with open(file_path, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            
            # 写入表头
            writer.writerow([
                '用例 ID', '用户问题', '标准答案', 'RAG 回答',
                '准确率', '召回率', '是否正确', '延迟 (ms)', '错误信息'
            ])
            
            # 写入数据
            for result in report.results:
                writer.writerow([
                    result.test_case.case_id,
                    result.test_case.query,
                    result.test_case.ground_truth_answer,
                    result.rag_response.answer,
                    round(result.accuracy_score, 4),
                    round(result.recall_score, 4),
                    '是' if result.is_correct else '否',
                    round(result.rag_response.latency_ms, 2),
                    result.rag_response.error_message or ''
                ])
        
        return file_path
    
    def load_report(self, report_id: str) -> Optional[EvaluationReport]:
        """
        从文件加载评估报告
        
        Args:
            report_id: 报告 ID
            
        Returns:
            Optional[EvaluationReport]: 评估报告对象，如果不存在则返回 None
        """
        # 查找最新的匹配报告
        pattern = f"report_{report_id}_*.json"
        report_files = []
        
        for filename in os.listdir(Config.REPORTS_FOLDER):
            if filename.startswith(f"report_{report_id}_") and filename.endswith('.json'):
                report_files.append(filename)
        
        if not report_files:
            return None
        
        # 选择最新的文件
        report_files.sort(reverse=True)
        file_path = os.path.join(Config.REPORTS_FOLDER, report_files[0])
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 重建报告对象（简化处理，实际可能需要更复杂的反序列化）
            # 这里返回基本统计信息
            return None  # 简化实现，暂不支撑历史报告加载
            
        except Exception:
            return None


# 全局服务实例
_evaluation_service: Optional[EvaluationService] = None


def get_evaluation_service() -> EvaluationService:
    """获取评估服务单例实例"""
    global _evaluation_service
    if _evaluation_service is None:
        _evaluation_service = EvaluationService()
    return _evaluation_service
