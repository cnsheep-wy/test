# RAG 自动化测试系统

一个基于 Web 的自动化测试系统，用于评估检索增强生成（RAG）服务的性能。

## 🚀 功能特性

- **文件上传与解析**: 支持 CSV 格式测试数据集上传，自动验证文件格式和列名
- **RAG 服务调用**: 可配置的 RAG 客户端，支持 Mock 模式和真实 API 调用
- **评估逻辑核心**: 
  - 检索评估：计算 Recall@K
  - 生成评估：使用多种文本相似度算法（Jaccard、ROUGE-L、词汇重叠）
  - 综合指标：平均准确率、平均召回率、失败用例统计
- **结果展示**: 
  - 概览卡片显示关键指标
  - Chart.js 可视化图表
  - 详细结果表格
  - CSV 报告导出

## 📁 项目结构

```
/workspace
├── app/                      # 应用主目录
│   ├── __init__.py          # 应用工厂
│   ├── config.py            # 配置管理
│   ├── models/              # 数据模型
│   │   └── models.py        # TestCase, RAGResponse, EvaluationResult 等
│   ├── services/            # 业务服务
│   │   ├── rag_client.py    # RAG 服务客户端（Mock + Real）
│   │   ├── evaluator.py     # 评估算法
│   │   ├── csv_parser.py    # CSV 文件解析
│   │   └── evaluation_service.py  # 评估服务协调器
│   ├── routes/              # HTTP 路由
│   │   └── main.py          # 主路由定义
│   └── utils/               # 工具函数
├── templates/               # HTML 模板
│   ├── index.html          # 首页（上传表单）
│   ├── report.html         # 报告页面
│   └── error.html          # 错误页面
├── static/                  # 静态资源
│   ├── css/style.css       # 样式表
│   ├── js/main.js          # 前端交互脚本
│   └── sample_dataset.csv  # 示例数据集
├── uploads/                 # 上传文件存储
├── reports/                 # 评估报告存储
├── .env                     # 环境配置
├── .env.example             # 配置模板
├── requirements.txt         # Python 依赖
├── run.py                   # 启动脚本
└── README.md                # 本文档
```

## 🔧 安装与运行

### 1. 安装依赖

```bash
cd /workspace
pip install -r requirements.txt
```

### 2. 配置环境变量

复制配置模板并修改：

```bash
cp .env.example .env
```

编辑 `.env` 文件：

```ini
# Flask 配置
FLASK_ENV=development
SECRET_KEY=your-secret-key-here

# RAG 服务配置
RAG_API_URL=http://localhost:8080/api/generate  # 【重要】替换为真实的 RAG API 地址
RAG_API_KEY=your-api-key-here                   # 【重要】如果需要认证
RAG_TIMEOUT=30
USE_MOCK_RAG=true                               # 演示模式设为 true，生产环境设为 false

# 评估配置
SIMILARITY_THRESHOLD=0.7
MAX_CONCURRENT_WORKERS=5
```

### 3. 启动服务

```bash
python run.py
```

访问 http://localhost:5000

## 📊 CSV 文件格式

### 必需列

| 标准列名 | 支持的变体 |
|---------|-----------|
| query | query, question, queries, questions, 用户问题，问题 |
| ground_truth_answer | ground_truth_answer, standard_answer, answer, expected_answer, 标准答案，答案，参考答案 |

### 可选列

| 标准列名 | 支持的变体 |
|---------|-----------|
| ground_truth_context | ground_truth_context, context, reference_context, document, 参考文档，上下文，标准上下文 |

### 示例

```csv
query,ground_truth_answer,ground_truth_context
什么是机器学习？,机器学习是人工智能的一个分支...,机器学习是一种让计算机系统通过经验自动改进的技术。
如何训练神经网络？,训练神经网络需要以下步骤...,神经网络训练包括前向传播和反向传播...
```

## 🔌 集成真实 RAG API

在 `app/services/rag_client.py` 中，找到 `RealRAGClient` 类：

```python
class RealRAGClient(BaseRAGClient):
    def invoke(self, query: str) -> RAGResponse:
        # 【重要】根据您的 API 接口调整以下配置：
        
        # 1. 请求头
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {self.api_key}',  # 如果需要认证
        }
        
        # 2. 请求体
        payload = {
            'query': query,
            # 添加其他需要的字段...
        }
        
        # 3. 发送请求
        response = self.requests.post(
            self.api_url,
            json=payload,
            headers=headers,
            timeout=self.timeout
        )
        
        # 4. 解析响应
        data = response.json()
        answer = data.get('answer', '')      # 根据实际返回结构调整
        contexts = data.get('contexts', [])  # 根据实际返回结构调整
        
        return RAGResponse(answer=answer, retrieved_contexts=contexts, ...)
```

然后在 `.env` 中设置：

```ini
USE_MOCK_RAG=false
RAG_API_URL=https://your-rag-api.com/generate
RAG_API_KEY=your-actual-api-key
```

## 📈 评估指标说明

### 准确率 (Accuracy)
综合以下算法计算：
- **词汇重叠分数**: 类似简化的 BLEU，计算预测和参考文本的词频重叠
- **ROUGE-L 分数**: 基于最长公共子序列的 F1 分数
- **Jaccard 相似度**: 基于词集的交集/并集比率

### 召回率 (Recall)
- 计算检索到的文档片段与标准上下文的最高相似度
- 使用 ROUGE-L 作为相似度度量

### 判定阈值
默认相似度阈值为 0.7，可在 `.env` 中通过 `SIMILARITY_THRESHOLD` 调整。

## ⚠️ 注意事项

1. **安全性**: 系统已限制上传文件类型，仅允许 CSV 格式
2. **并发处理**: 默认最大 5 个并发工作线程，可根据服务器性能调整
3. **文件大小**: 默认最大 16MB，可在配置中修改
4. **Mock 模式**: 默认启用，用于演示。生产环境请设置为 `false` 并配置真实 API

## 🛠️ 扩展开发

### 添加新的评估算法

在 `app/services/evaluator.py` 中的 `TextSimilarity` 类添加新方法：

```python
@staticmethod
def your_new_metric(text1: str, text2: str) -> float:
    # 实现你的算法
    return score
```

然后在 `Evaluator.evaluate_answer` 中使用。

### 添加新的导出格式

在 `app/services/evaluation_service.py` 中添加导出方法：

```python
def export_report_pdf(self, report: EvaluationReport) -> str:
    # 实现 PDF 导出逻辑
    return file_path
```

## 📄 License

MIT License
