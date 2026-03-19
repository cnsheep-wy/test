"""
RAG 自动化测试系统 - 评估算法模块
提供准确率、召回率等评估指标的计算逻辑
支持语义相似度和文本匹配两种方式
"""
import math
import re
from typing import List, Dict, Any, Optional
from collections import Counter


class TextSimilarity:
    """
    文本相似度计算工具类
    提供多种相似度计算方法，优先使用无依赖的数学计算方式
    """
    
    @staticmethod
    def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
        """
        计算两个向量的余弦相似度
        
        Args:
            vec1: 向量 1
            vec2: 向量 2
            
        Returns:
            float: 余弦相似度值（-1 到 1 之间）
        """
        if len(vec1) != len(vec2) or len(vec1) == 0:
            return 0.0
        
        # 计算点积
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        
        # 计算模长
        norm1 = math.sqrt(sum(a * a for a in vec1))
        norm2 = math.sqrt(sum(b * b for b in vec2))
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    @staticmethod
    def jaccard_similarity(text1: str, text2: str) -> float:
        """
        计算两个文本的 Jaccard 相似度（基于词集）
        
        Args:
            text1: 文本 1
            text2: 文本 2
            
        Returns:
            float: Jaccard 相似度值（0 到 1 之间）
        """
        # 分词并转为集合
        set1 = set(TextSimilarity._tokenize(text1))
        set2 = set(TextSimilarity._tokenize(text2))
        
        if not set1 and not set2:
            return 1.0
        if not set1 or not set2:
            return 0.0
        
        # 计算交集和并集
        intersection = set1 & set2
        union = set1 | set2
        
        return len(intersection) / len(union)
    
    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """
        简单的文本分词（支持中英文）
        
        Args:
            text: 输入文本
            
        Returns:
            List[str]: 分词结果
        """
        if not text:
            return []
        
        # 转小写并去除多余空格
        text = text.lower().strip()
        
        # 中文：按字符分割（简单处理）
        # 英文：按空格和标点分割
        words = re.findall(r'[\u4e00-\u9fa5]+|[a-zA-Z0-9]+', text)
        
        return words
    
    @staticmethod
    def lexical_overlap_score(pred: str, reference: str) -> float:
        """
        计算词汇重叠分数（类似简化的 BLEU）
        
        Args:
            pred: 预测文本
            reference: 参考文本
            
        Returns:
            float: 重叠分数（0 到 1 之间）
        """
        pred_tokens = TextSimilarity._tokenize(pred)
        ref_tokens = TextSimilarity._tokenize(reference)
        
        if not pred_tokens or not ref_tokens:
            return 0.0
        
        # 计算词频
        pred_counter = Counter(pred_tokens)
        ref_counter = Counter(ref_tokens)
        
        # 计算重叠词数
        overlap = 0
        for token in pred_counter:
            if token in ref_counter:
                overlap += min(pred_counter[token], ref_counter[token])
        
        # 返回重叠比例
        return overlap / len(pred_tokens)
    
    @staticmethod
    def rouge_like_score(pred: str, reference: str) -> float:
        """
        计算简化的 ROUGE-L 风格分数（基于最长公共子序列）
        
        Args:
            pred: 预测文本
            reference: 参考文本
            
        Returns:
            float: ROUGE-L 分数（0 到 1 之间）
        """
        pred_tokens = TextSimilarity._tokenize(pred)
        ref_tokens = TextSimilarity._tokenize(reference)
        
        if not pred_tokens or not ref_tokens:
            return 0.0
        
        # 计算最长公共子序列长度
        lcs_length = TextSimilarity._lcs_length(pred_tokens, ref_tokens)
        
        # 计算 precision 和 recall
        precision = lcs_length / len(pred_tokens) if pred_tokens else 0
        recall = lcs_length / len(ref_tokens) if ref_tokens else 0
        
        # 计算 F1 分数
        if precision + recall == 0:
            return 0.0
        
        f1 = 2 * precision * recall / (precision + recall)
        return f1
    
    @staticmethod
    def _lcs_length(seq1: List[str], seq2: List[str]) -> int:
        """
        计算最长公共子序列长度
        
        Args:
            seq1: 序列 1
            seq2: 序列 2
            
        Returns:
            int: LCS 长度
        """
        m, n = len(seq1), len(seq2)
        
        # 创建 DP 表
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        # 填充 DP 表
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq1[i-1] == seq2[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        
        return dp[m][n]


class Evaluator:
    """
    RAG 评估器
    负责计算准确率、召回率等评估指标
    """
    
    def __init__(self, similarity_threshold: float = 0.7):
        """
        初始化评估器
        
        Args:
            similarity_threshold: 判定为正确的相似度阈值
        """
        self.similarity_threshold = similarity_threshold
        self.similarity = TextSimilarity()
    
    def evaluate_answer(self, predicted_answer: str, ground_truth_answer: str) -> Dict[str, Any]:
        """
        评估生成答案的准确率
        
        Args:
            predicted_answer: RAG 生成的答案
            ground_truth_answer: 标准答案
            
        Returns:
            Dict: 包含准确率分数和详细信息的字典
        """
        # 计算多种相似度分数
        lexical_score = self.similarity.lexical_overlap_score(
            predicted_answer, ground_truth_answer
        )
        rouge_score = self.similarity.rouge_like_score(
            predicted_answer, ground_truth_answer
        )
        jaccard_score = self.similarity.jaccard_similarity(
            predicted_answer, ground_truth_answer
        )
        
        # 综合分数（加权平均）
        # 可以根据实际需求调整权重
        accuracy_score = (
            lexical_score * 0.4 +
            rouge_score * 0.4 +
            jaccard_score * 0.2
        )
        
        # 判定是否正确
        is_correct = accuracy_score >= self.similarity_threshold
        
        return {
            'accuracy_score': accuracy_score,
            'is_correct': is_correct,
            'details': {
                'lexical_score': lexical_score,
                'rouge_score': rouge_score,
                'jaccard_score': jaccard_score,
                'threshold': self.similarity_threshold
            }
        }
    
    def evaluate_retrieval(
        self, 
        retrieved_contexts: List[str], 
        ground_truth_context: Optional[str]
    ) -> Dict[str, Any]:
        """
        评估检索结果的召回率
        
        Args:
            retrieved_contexts: RAG 检索到的文档片段列表
            ground_truth_context: 标准参考文档片段
            
        Returns:
            Dict: 包含召回率分数和详细信息的字典
        """
        if not ground_truth_context:
            # 如果没有提供标准上下文，返回默认值
            return {
                'recall_score': 1.0,
                'details': {
                    'note': '未提供标准上下文，跳过检索评估'
                }
            }
        
        if not retrieved_contexts:
            return {
                'recall_score': 0.0,
                'details': {
                    'matched_count': 0,
                    'total_retrieved': 0
                }
            }
        
        # 计算每个检索片段与标准上下文的相似度
        similarities = []
        for context in retrieved_contexts:
            sim = self.similarity.rouge_like_score(context, ground_truth_context)
            similarities.append(sim)
        
        # Recall@K: 只要有一个检索片段的相似度超过阈值，就认为召回成功
        max_similarity = max(similarities) if similarities else 0.0
        recall_score = max_similarity
        
        # 统计匹配的片段数
        matched_count = sum(1 for s in similarities if s >= self.similarity_threshold)
        
        return {
            'recall_score': recall_score,
            'details': {
                'max_similarity': max_similarity,
                'matched_count': matched_count,
                'total_retrieved': len(retrieved_contexts),
                'similarities': similarities
            }
        }
    
    def evaluate_case(
        self,
        predicted_answer: str,
        retrieved_contexts: List[str],
        ground_truth_answer: str,
        ground_truth_context: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        综合评估单个测试用例
        
        Args:
            predicted_answer: RAG 生成的答案
            retrieved_contexts: RAG 检索到的文档片段
            ground_truth_answer: 标准答案
            ground_truth_context: 标准参考文档片段（可选）
            
        Returns:
            Dict: 包含所有评估指标的字典
        """
        # 评估答案准确率
        answer_eval = self.evaluate_answer(
            predicted_answer, ground_truth_answer
        )
        
        # 评估检索召回率
        retrieval_eval = self.evaluate_retrieval(
            retrieved_contexts, ground_truth_context
        )
        
        return {
            'accuracy_score': answer_eval['accuracy_score'],
            'recall_score': retrieval_eval['recall_score'],
            'is_correct': answer_eval['is_correct'],
            'evaluation_details': {
                'answer': answer_eval['details'],
                'retrieval': retrieval_eval['details']
            }
        }
