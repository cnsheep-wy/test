"""
RAG 自动化测试系统 - 后端主程序
基于 Flask 的 Web 应用，用于评估 RAG 服务性能
"""

import os
import uuid
import requests
import pandas as pd
from flask import Flask, render_template, request, jsonify, redirect, url_for, send_file
from werkzeug.utils import secure_filename
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# 尝试导入 sentence-transformers，如果失败则使用降级方案
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print("警告：sentence-transformers 不可用，将使用简单的文本匹配作为降级方案")

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['SECRET_KEY'] = 'rag-eval-secret-key-change-in-production'

# 允许的上传文件扩展名
ALLOWED_EXTENSIONS = {'csv'}

# 全局模型缓存
embedding_model = None

def get_embedding_model():
    """获取或初始化句子嵌入模型"""
    global embedding_model
    if not SENTENCE_TRANSFORMERS_AVAILABLE:
        return None
    if embedding_model is None:
        try:
            # 尝试加载轻量级模型
            embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        except Exception as e:
            print(f"无法加载 sentence-transformers 模型：{e}")
            embedding_model = None
    return embedding_model

def allowed_file(filename):
    """检查文件扩展名是否允许"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def calculate_semantic_similarity(text1, text2):
    """计算两个文本之间的语义相似度"""
    model = get_embedding_model()
    if model is not None:
        try:
            embeddings = model.encode([text1, text2])
            similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
            return float(similarity)
        except Exception as e:
            print(f"语义相似度计算失败：{e}")
    
    # 降级方案：简单的文本匹配
    text1_lower = text1.lower().strip()
    text2_lower = text2.lower().strip()
    
    if text1_lower == text2_lower:
        return 1.0
    
    # 计算词重叠率
    words1 = set(text1_lower.split())
    words2 = set(text2_lower.split())
    
    if not words1 or not words2:
        return 0.0
    
    intersection = words1 & words2
    union = words1 | words2
    
    return len(intersection) / len(union) if union else 0.0

def evaluate_rag_response(query, rag_response, standard_answer, similarity_threshold=0.7):
    """
    评估单个 RAG 响应
    
    参数:
        query: 用户查询
        rag_response: RAG 服务返回的答案
        standard_answer: 标准答案
        similarity_threshold: 判定为正确的相似度阈值
    
    返回:
        dict: 包含评估结果
    """
    similarity = calculate_semantic_similarity(rag_response, standard_answer)
    is_correct = similarity >= similarity_threshold
    
    return {
        'query': query,
        'rag_response': rag_response,
        'standard_answer': standard_answer,
        'similarity': round(similarity, 4),
        'is_correct': is_correct
    }

def call_rag_service(query, rag_api_url, rag_api_key=None):
    """
    调用 RAG 服务 API
    
    参数:
        query: 用户查询
        rag_api_url: RAG 服务 API URL
        rag_api_key: API 密钥 (可选)
    
    返回:
        str: RAG 服务返回的答案
    """
    headers = {'Content-Type': 'application/json'}
    if rag_api_key:
        headers['Authorization'] = f'Bearer {rag_api_key}'
    
    payload = {
        'query': query,
        'top_k': 3
    }
    
    try:
        response = requests.post(rag_api_url, json=payload, headers=headers, timeout=30)
        response.raise_for_status()
        result = response.json()
        
        # 尝试从不同格式的响应中提取答案
        if isinstance(result, dict):
            if 'answer' in result:
                return result['answer']
            elif 'response' in result:
                return result['response']
            elif 'result' in result:
                return result['result']
            elif 'data' in result:
                data = result['data']
                if isinstance(data, dict):
                    return data.get('answer', data.get('response', str(data)))
                return str(data)
        
        return str(result)
    except requests.exceptions.RequestException as e:
        return f"Error calling RAG service: {str(e)}"

def process_test_dataset(file_path, rag_api_url, rag_api_key=None, similarity_threshold=0.7):
    """
    处理测试数据集并执行评估
    
    参数:
        file_path: CSV 文件路径
        rag_api_url: RAG 服务 API URL
        rag_api_key: API 密钥 (可选)
        similarity_threshold: 相似度阈值
    
    返回:
        dict: 评估报告
    """
    # 读取 CSV 文件
    df = pd.read_csv(file_path)
    
    # 验证必需的列
    required_columns = ['query', 'standard_answer']
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"CSV 文件缺少必需列：{col}")
    
    results = []
    total_queries = len(df)
    correct_count = 0
    total_similarity = 0.0
    
    for index, row in df.iterrows():
        query = str(row['query'])
        standard_answer = str(row['standard_answer'])
        
        # 调用 RAG 服务
        rag_response = call_rag_service(query, rag_api_url, rag_api_key)
        
        # 评估响应
        eval_result = evaluate_rag_response(query, rag_response, standard_answer, similarity_threshold)
        results.append(eval_result)
        
        if eval_result['is_correct']:
            correct_count += 1
        total_similarity += eval_result['similarity']
    
    # 计算指标
    accuracy = correct_count / total_queries if total_queries > 0 else 0.0
    avg_similarity = total_similarity / total_queries if total_queries > 0 else 0.0
    
    # Recall 在此场景下与 Accuracy 相同（二分类：正确/错误）
    recall = accuracy
    
    report = {
        'total_queries': total_queries,
        'correct_count': correct_count,
        'accuracy': round(accuracy, 4),
        'recall': round(recall, 4),
        'avg_similarity': round(avg_similarity, 4),
        'similarity_threshold': similarity_threshold,
        'results': results,
        'rag_api_url': rag_api_url
    }
    
    return report

@app.route('/')
def index():
    """首页 - 显示评估表单"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """上传测试数据集并执行评估"""
    if 'file' not in request.files:
        return jsonify({'error': '没有上传文件'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': '没有选择文件'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': '只允许上传 CSV 文件'}), 400
    
    rag_api_url = request.form.get('rag_api_url', '')
    rag_api_key = request.form.get('rag_api_key', '')
    similarity_threshold = float(request.form.get('similarity_threshold', 0.7))
    
    if not rag_api_url:
        return jsonify({'error': '请提供 RAG 服务 API URL'}), 400
    
    # 保存上传的文件
    filename = secure_filename(file.filename)
    unique_filename = f"{uuid.uuid4()}_{filename}"
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
    file.save(file_path)
    
    try:
        # 执行评估
        report = process_test_dataset(file_path, rag_api_url, rag_api_key, similarity_threshold)
        
        # 清理上传的文件
        os.remove(file_path)
        
        return render_template('report.html', report=report)
    
    except Exception as e:
        # 清理上传的文件
        if os.path.exists(file_path):
            os.remove(file_path)
        return jsonify({'error': f'评估失败：{str(e)}'}), 500

@app.route('/sample-dataset')
def download_sample():
    """下载示例数据集"""
    sample_data = {
        'query': [
            '什么是机器学习？',
            '深度学习与机器学习有什么区别？',
            '神经网络的基本组成部分是什么？',
            '如何防止过拟合？',
            '什么是监督学习？'
        ],
        'standard_answer': [
            '机器学习是人工智能的一个分支，它使计算机能够从数据中学习并做出决策或预测，而无需明确编程。',
            '深度学习是机器学习的一个子集，使用多层神经网络来学习数据的层次化表示，而机器学习包括更广泛的算法和技术。',
            '神经网络的基本组成部分包括输入层、隐藏层、输出层、神经元（节点）和连接权重。',
            '防止过拟合的方法包括：增加训练数据、使用正则化、早停法、Dropout、交叉验证等。',
            '监督学习是一种机器学习方法，使用标记的训练数据来学习输入到输出的映射函数，目标是预测新数据的输出。'
        ]
    }
    
    df = pd.DataFrame(sample_data)
    
    # 创建临时文件
    filename = 'sample_dataset.csv'
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    df.to_csv(file_path, index=False, encoding='utf-8-sig')
    
    return send_file(file_path, as_attachment=True, mimetype='text/csv')

if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.run(debug=True, host='0.0.0.0', port=5000)
