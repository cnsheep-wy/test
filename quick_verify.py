#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG 自动化测试系统 - 快速验证脚本
用途：在不启动 Web 服务的情况下，快速模拟一次完整的 RAG 评估流程
依赖：仅需 pandas (若未安装则使用标准库 csv 模块)
"""

import os
import sys
import time
import csv
import random
from datetime import datetime

# 尝试导入 pandas，若无则使用标准库
try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False
    print("[提示] 未检测到 pandas，将使用标准库模式运行")

# 添加项目根目录到路径，以便导入本地模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ==========================================
# 1. 简易评估逻辑 (无外部依赖)
# ==========================================

def simple_tokenize(text):
    """简单的中文分词/切分 (按字符和空格)"""
    if not text:
        return []
    return list(text.lower().replace(" ", ""))

def calculate_jaccard_similarity(str1, str2):
    """计算 Jaccard 相似度 (交集/并集)，无需外部模型"""
    set1 = set(simple_tokenize(str1))
    set2 = set(simple_tokenize(str2))
    
    if not set1 and not set2:
        return 1.0
    if not set1 or not set2:
        return 0.0
        
    intersection = set1.intersection(set2)
    union = set1.union(set2)
    
    return len(intersection) / len(union)

def calculate_recall(retrieved_context, ground_truth_context):
    """
    简化版召回率计算
    逻辑：检查标准答案中的关键词是否出现在检索上下文中
    """
    if not ground_truth_context:
        return 1.0 # 如果没有标准上下文，默认满分
    if not retrieved_context:
        return 0.0
    
    # 简单包含度检查
    gt_tokens = set(simple_tokenize(ground_truth_context))
    ret_tokens = set(simple_tokenize(retrieved_context))
    
    if not gt_tokens:
        return 1.0
        
    matched = len(gt_tokens.intersection(ret_tokens))
    return matched / len(gt_tokens)

# ==========================================
# 2. Mock RAG 服务客户端
# ==========================================

class MockRAGClient:
    """
    模拟 RAG 服务客户端
    用于快速验证流程，无需真实 API
    """
    def __init__(self):
        self.mock_responses = [
            "这是关于人工智能的模拟回答。",
            "根据检索到的文档，答案是肯定的。",
            "这是一个测试生成的回复内容。",
            "系统正在处理您的查询，结果如下...",
            "基于上下文，我们得出该结论。"
        ]
        self.mock_contexts = [
            "人工智能是计算机科学的一个分支。",
            "检索系统负责从数据库查找信息。",
            "测试文档片段包含关键数据。",
            "参考材料显示了相关背景知识。",
            "上下文信息用于增强生成质量。"
        ]

    def invoke(self, query):
        """
        模拟调用 RAG 接口
        返回格式：{"answer": str, "context": str}
        """
        # 模拟网络延迟 (0.1 - 0.5 秒)
        time.sleep(random.uniform(0.1, 0.3))
        
        # 随机返回一个模拟结果，或者基于 query 长度做简单伪随机
        idx = len(query) % len(self.mock_responses)
        
        # 为了让测试有点变化，如果 query 包含特定词，返回特定内容
        if "错误" in query or "fail" in query.lower():
            return {
                "answer": "模拟的错误回答，用于测试低分情况。",
                "context": "不相关的上下文信息。"
            }
            
        return {
            "answer": self.mock_responses[idx],
            "context": self.mock_contexts[idx]
        }

# ==========================================
# 3. 数据处理与执行流程
# ==========================================

def load_csv_data(file_path):
    """加载 CSV 数据，兼容 pandas 和标准库"""
    data = []
    
    if HAS_PANDAS:
        df = pd.read_csv(file_path)
        # 标准化列名
        required_cols = ['query', 'ground_truth_answer']
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"CSV 缺少必要列：{col}")
        
        for _, row in df.iterrows():
            data.append({
                'query': str(row['query']),
                'ground_truth_answer': str(row['ground_truth_answer']),
                'ground_truth_context': str(row.get('ground_truth_context', ''))
            })
    else:
        # 标准库模式
        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            if not rows:
                raise ValueError("CSV 文件为空")
            
            # 检查列名
            first_row_keys = rows[0].keys()
            if 'query' not in first_row_keys or 'ground_truth_answer' not in first_row_keys:
                raise ValueError("CSV 缺少必要列：query 或 ground_truth_answer")
                
            for row in rows:
                data.append({
                    'query': row['query'],
                    'ground_truth_answer': row['ground_truth_answer'],
                    'ground_truth_context': row.get('ground_truth_context', '')
                })
    
    return data

def run_evaluation(data, client):
    """执行评估逻辑"""
    results = []
    total_accuracy = 0
    total_recall = 0
    failed_count = 0
    
    print(f"\n开始评估 {len(data)} 条数据...")
    start_time = time.time()
    
    for i, item in enumerate(data):
        query = item['query']
        gt_answer = item['ground_truth_answer']
        gt_context = item['ground_truth_context']
        
        try:
            # 1. 调用 RAG
            response = client.invoke(query)
            rag_answer = response['answer']
            rag_context = response['context']
            
            # 2. 计算分数
            accuracy_score = calculate_jaccard_similarity(rag_answer, gt_answer)
            recall_score = calculate_recall(rag_context, gt_context)
            
            # 判定是否失败 (阈值设为 0.3)
            is_failed = accuracy_score < 0.3
            
            if is_failed:
                failed_count += 1
            
            total_accuracy += accuracy_score
            total_recall += recall_score
            
            results.append({
                'id': i + 1,
                'query': query,
                'rag_answer': rag_answer,
                'gt_answer': gt_answer,
                'accuracy': round(accuracy_score, 4),
                'recall': round(recall_score, 4),
                'status': 'FAIL' if is_failed else 'PASS'
            })
            
            # 进度反馈
            if (i + 1) % 5 == 0 or (i + 1) == len(data):
                print(f"进度：{i+1}/{len(data)} | 当前准确率：{accuracy_score:.2f}")
                
        except Exception as e:
            print(f"处理第 {i+1} 条数据时出错：{e}")
            failed_count += 1
            results.append({
                'id': i + 1,
                'query': query,
                'rag_answer': 'ERROR',
                'gt_answer': gt_answer,
                'accuracy': 0.0,
                'recall': 0.0,
                'status': 'ERROR'
            })
    
    end_time = time.time()
    duration = end_time - start_time
    
    # 计算平均值
    avg_accuracy = total_accuracy / len(data) if data else 0
    avg_recall = total_recall / len(data) if data else 0
    
    report = {
        'total_cases': len(data),
        'avg_accuracy': avg_accuracy,
        'avg_recall': avg_recall,
        'failed_count': failed_count,
        'duration': duration,
        'details': results
    }
    
    return report

def print_report(report):
    """打印简易报告"""
    print("\n" + "="*50)
    print("📊 RAG 快速评估报告")
    print("="*50)
    print(f"总用例数：   {report['total_cases']}")
    print(f"平均准确率： {report['avg_accuracy']:.4f} ({report['avg_accuracy']*100:.2f}%)")
    print(f"平均召回率： {report['avg_recall']:.4f} ({report['avg_recall']*100:.2f}%)")
    print(f"失败用例数： {report['failed_count']}")
    print(f"总耗时：     {report['duration']:.2f} 秒")
    print("="*50)
    
    print("\n📋 详细结果预览 (前 5 条):")
    print(f"{'ID':<4} {'Status':<6} {'Accuracy':<8} {'Query (截断)':<30}")
    print("-" * 50)
    
    for item in report['details'][:5]:
        q_preview = item['query'][:25] + "..." if len(item['query']) > 25 else item['query']
        print(f"{item['id']:<4} {item['status']:<6} {item['accuracy']:<8.4f} {q_preview:<30}")
        
    if len(report['details']) > 5:
        print(f"... 还有 {len(report['details']) - 5} 条结果未显示")

def generate_sample_csv(filename="sample_test_data.csv"):
    """生成一个示例 CSV 文件用于测试"""
    samples = [
        {"query": "什么是人工智能？", "ground_truth_answer": "人工智能是模拟人类智能的技术", "ground_truth_context": "AI 定义文档"},
        {"query": "如何学习 Python？", "ground_truth_answer": "通过练习项目和阅读文档", "ground_truth_context": "Python 学习指南"},
        {"query": "RAG 是什么？", "ground_truth_answer": "检索增强生成技术", "ground_truth_context": "RAG 架构说明"},
        {"query": "测试错误案例", "ground_truth_answer": "这是一个完全正确的答案", "ground_truth_context": "标准上下文"},
        {"query": "今天的天气如何？", "ground_truth_answer": "天气晴朗，适合出行", "ground_truth_context": "天气预报数据"},
    ]
    
    if HAS_PANDAS:
        df = pd.DataFrame(samples)
        df.to_csv(filename, index=False, encoding='utf-8-sig')
    else:
        with open(filename, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=["query", "ground_truth_answer", "ground_truth_context"])
            writer.writeheader()
            writer.writerows(samples)
    
    print(f"✅ 已生成示例数据文件：{filename}")
    return filename

# ==========================================
# 4. 主入口
# ==========================================

def main():
    print("🚀 RAG 自动化测试系统 - 快速验证脚本")
    print("依赖检查：Pandas =", "已安装" if HAS_PANDAS else "未安装 (使用标准库)")
    
    # 确定数据源
    csv_file = "test_data.csv"
    
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        if arg == "--gen-sample":
            generate_sample_csv()
            return
        elif arg.endswith(".csv"):
            csv_file = arg
        else:
            print(f"未知参数：{arg}")
            print("用法：python quick_verify.py [csv 文件路径] 或 --gen-sample")
            return

    # 如果文件不存在，生成示例
    if not os.path.exists(csv_file):
        print(f"\n⚠️  未找到文件 {csv_file}，正在生成示例数据...")
        csv_file = generate_sample_csv()
    
    try:
        # 1. 加载数据
        print(f"\n📂 正在加载数据：{csv_file}")
        data = load_csv_data(csv_file)
        print(f"✅ 成功加载 {len(data)} 条测试用例")
        
        # 2. 初始化客户端
        client = MockRAGClient()
        
        # 3. 执行评估
        report = run_evaluation(data, client)
        
        # 4. 打印报告
        print_report(report)
        
        # 5. 保存简要结果
        result_file = "quick_verify_result.csv"
        if HAS_PANDAS:
            pd.DataFrame(report['details']).to_csv(result_file, index=False, encoding='utf-8-sig')
        else:
            with open(result_file, 'w', newline='', encoding='utf-8-sig') as f:
                if report['details']:
                    writer = csv.DictWriter(f, fieldnames=report['details'][0].keys())
                    writer.writeheader()
                    writer.writerows(report['details'])
        
        print(f"\n💾 详细结果已保存至：{result_file}")
        print("\n✨ 验证完成！您可以查看上述指标或生成的 CSV 文件。")
        
    except Exception as e:
        print(f"\n❌ 运行出错：{e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
