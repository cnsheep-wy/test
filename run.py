#!/usr/bin/env python3
"""
RAG 自动化测试系统 - 启动脚本

使用方法:
    python run.py
    
或者使用 Flask 命令:
    export FLASK_APP=run.py
    flask run --host=0.0.0.0 --port=5000
"""
import os
import sys

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app import create_app
from app.config import Config

# 创建 Flask 应用
app = create_app()

if __name__ == '__main__':
    print("=" * 60)
    print("🤖 RAG 自动化测试系统")
    print("=" * 60)
    print(f"📁 运行模式：{Config.FLASK_ENV}")
    print(f"🔧 RAG 模式：{'Mock (演示)' if Config.USE_MOCK_RAG else 'Real API'}")
    
    if not Config.USE_MOCK_RAG:
        print(f"🌐 RAG API URL: {Config.RAG_API_URL}")
    
    print(f"📂 上传目录：{os.path.abspath(Config.UPLOAD_FOLDER)}")
    print(f"📊 报告目录：{os.path.abspath(Config.REPORTS_FOLDER)}")
    print("=" * 60)
    print("🚀 服务启动中...")
    print("📍 访问地址：http://localhost:5000")
    print("=" * 60)
    
    # 启动开发服务器
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=Config.FLASK_ENV == 'development',
        threaded=True
    )
