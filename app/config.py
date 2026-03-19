"""
RAG 自动化测试系统 - 配置模块
负责加载和管理系统配置，支持从环境变量和 .env 文件读取
"""
import os
from dotenv import load_dotenv

# 加载 .env 文件中的环境变量
load_dotenv()


class Config:
    """系统配置类，集中管理所有配置项"""
    
    # Flask 基础配置
    SECRET_KEY = os.getenv('SECRET_KEY', 'dev-secret-key-change-in-production')
    FLASK_ENV = os.getenv('FLASK_ENV', 'development')
    
    # 文件上传配置
    UPLOAD_FOLDER = os.getenv('UPLOAD_FOLDER', 'uploads')
    MAX_CONTENT_LENGTH = int(os.getenv('MAX_CONTENT_LENGTH', '16777216'))  # 16MB (字节)
    ALLOWED_EXTENSIONS = set(os.getenv('ALLOWED_EXTENSIONS', 'csv').split(','))
    
    # RAG 服务配置
    # 【重要】真实的 RAG API URL 请在此配置或通过环境变量设置
    RAG_API_URL = os.getenv('RAG_API_URL', 'http://localhost:8080/api/generate')
    # 【重要】真实的 API Key 请在此配置或通过环境变量设置
    RAG_API_KEY = os.getenv('RAG_API_KEY', '')
    RAG_TIMEOUT = int(os.getenv('RAG_TIMEOUT', '30'))
    USE_MOCK_RAG = os.getenv('USE_MOCK_RAG', 'true').lower() == 'true'
    
    # 评估配置
    SIMILARITY_THRESHOLD = float(os.getenv('SIMILARITY_THRESHOLD', '0.7'))
    MAX_CONCURRENT_WORKERS = int(os.getenv('MAX_CONCURRENT_WORKERS', '5'))
    
    # 报告存储路径
    REPORTS_FOLDER = os.getenv('REPORTS_FOLDER', 'reports')
    
    @classmethod
    def init_app(cls, app):
        """初始化 Flask 应用配置"""
        app.config['SECRET_KEY'] = cls.SECRET_KEY
        app.config['UPLOAD_FOLDER'] = cls.UPLOAD_FOLDER
        app.config['MAX_CONTENT_LENGTH'] = cls.MAX_CONTENT_LENGTH
        app.config['REPORTS_FOLDER'] = cls.REPORTS_FOLDER
        
        # 确保目录存在
        os.makedirs(cls.UPLOAD_FOLDER, exist_ok=True)
        os.makedirs(cls.REPORTS_FOLDER, exist_ok=True)
