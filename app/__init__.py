"""
RAG 自动化测试系统 - 应用初始化模块
"""
from flask import Flask


def create_app(config_class=None):
    """
    应用工厂函数
    
    Args:
        config_class: 配置类（可选，默认使用 app.config.Config）
        
    Returns:
        Flask: 配置好的 Flask 应用实例
    """
    app = Flask(__name__)
    
    # 导入配置
    if config_class is None:
        from app.config import Config as config_class
    
    # 初始化配置
    config_class.init_app(app)
    
    # 注册蓝图
    from app.routes.main import main_bp
    app.register_blueprint(main_bp)
    
    # 注册错误处理器（可选的额外处理）
    @app.errorhandler(404)
    def not_found_error(error):
        from flask import render_template
        return render_template('error.html', error='页面未找到'), 404
    
    @app.errorhandler(500)
    def internal_error(error):
        from flask import render_template
        return render_template('error.html', error='服务器内部错误'), 500
    
    return app
