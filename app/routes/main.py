"""
RAG 自动化测试系统 - Flask 路由模块
定义 Web 应用的所有 HTTP 端点
"""
import os
import json
from flask import Blueprint, render_template, request, redirect, url_for, flash, jsonify, send_file
from werkzeug.utils import secure_filename

from app.config import Config
from app.models.models import EvaluationReport
from app.services.csv_parser import CSVParser
from app.services.evaluation_service import get_evaluation_service
from app.services.rag_client import get_rag_client

# 创建蓝图
main_bp = Blueprint('main', __name__)


@main_bp.route('/')
def index():
    """首页：显示文件上传表单"""
    csv_parser = CSVParser()
    column_requirements = csv_parser.get_column_requirements()
    
    return render_template('index.html', 
                         column_requirements=column_requirements,
                         is_mock_mode=Config.USE_MOCK_RAG)


@main_bp.route('/upload', methods=['POST'])
def upload_file():
    """处理文件上传和评估请求"""
    # 检查是否有文件
    if 'file' not in request.files:
        flash('请选择要上传的文件', 'error')
        return redirect(url_for('main.index'))
    
    file = request.files['file']
    
    if file.filename == '':
        flash('未选择文件', 'error')
        return redirect(url_for('main.index'))
    
    try:
        # 解析 CSV 文件
        csv_parser = CSVParser()
        
        # 保存并验证文件
        file_path, error = csv_parser.save_uploaded_file(file, file.filename)
        
        if error:
            flash(error, 'error')
            return redirect(url_for('main.index'))
        
        # 解析文件内容
        test_cases, parse_error = csv_parser.parse_file(file_path)
        
        if parse_error:
            flash(parse_error, 'error')
            # 删除上传的文件
            if os.path.exists(file_path):
                os.remove(file_path)
            return redirect(url_for('main.index'))
        
        if not test_cases:
            flash('CSV 文件中没有有效的测试用例', 'error')
            if os.path.exists(file_path):
                os.remove(file_path)
            return redirect(url_for('main.index'))
        
        # 存储测试用例信息到 session（简化实现，生产环境建议使用 Redis）
        # 这里直接执行评估
        flash(f'成功加载 {len(test_cases)} 个测试用例，开始评估...', 'info')
        
        # 执行评估
        evaluation_service = get_evaluation_service()
        
        # 简单的进度跟踪（实际项目中可以使用 WebSocket 或轮询）
        progress_data = {'current': 0, 'total': len(test_cases)}
        
        def progress_callback(current, total):
            progress_data['current'] = current
            progress_data['total'] = total
        
        # 执行批量评估
        report = evaluation_service.evaluate_batch(
            test_cases=test_cases,
            progress_callback=progress_callback,
            use_concurrent=True
        )
        
        # 保存报告
        report_path = evaluation_service.save_report(report)
        
        # 导出 CSV
        csv_export_path = evaluation_service.export_report_csv(report)
        
        # 重定向到报告页面
        flash(f'评估完成！共 {report.total_cases} 个用例，'
              f'平均准确率：{report.average_accuracy:.2%}, '
              f'平均召回率：{report.average_recall:.2%}', 'success')
        
        return redirect(url_for('main.report', report_id=report.report_id))
        
    except Exception as e:
        flash(f'评估过程中发生错误：{str(e)}', 'error')
        return redirect(url_for('main.index'))


@main_bp.route('/report/<report_id>')
def report(report_id: str):
    """显示评估报告页面"""
    try:
        # 从文件系统加载报告
        reports_folder = Config.REPORTS_FOLDER
        
        # 查找匹配的报告文件
        report_file = None
        for filename in os.listdir(reports_folder):
            if filename.startswith(f"report_{report_id}_") and filename.endswith('.json'):
                report_file = os.path.join(reports_folder, filename)
                break
        
        if not report_file or not os.path.exists(report_file):
            flash('报告不存在或已过期', 'error')
            return redirect(url_for('main.index'))
        
        # 加载报告数据
        with open(report_file, 'r', encoding='utf-8') as f:
            report_data = json.load(f)
        
        # 计算分布统计
        accuracy_dist = {
            'excellent': 0, 'good': 0, 'fair': 0, 'poor': 0
        }
        recall_dist = {
            'excellent': 0, 'good': 0, 'fair': 0, 'poor': 0
        }
        
        for result in report_data.get('results', []):
            acc_score = result.get('accuracy_score', 0)
            rec_score = result.get('recall_score', 0)
            
            # 准确率分布
            if acc_score >= 0.9:
                accuracy_dist['excellent'] += 1
            elif acc_score >= 0.7:
                accuracy_dist['good'] += 1
            elif acc_score >= 0.5:
                accuracy_dist['fair'] += 1
            else:
                accuracy_dist['poor'] += 1
            
            # 召回率分布
            if rec_score >= 0.9:
                recall_dist['excellent'] += 1
            elif rec_score >= 0.7:
                recall_dist['good'] += 1
            elif rec_score >= 0.5:
                recall_dist['fair'] += 1
            else:
                recall_dist['poor'] += 1
        
        return render_template('report.html',
                             report=report_data,
                             accuracy_dist=accuracy_dist,
                             recall_dist=recall_dist)
        
    except Exception as e:
        flash(f'加载报告失败：{str(e)}', 'error')
        return redirect(url_for('main.index'))


@main_bp.route('/export/<report_id>/csv')
def export_csv(report_id: str):
    """导出评估报告为 CSV 文件"""
    try:
        reports_folder = Config.REPORTS_FOLDER
        
        # 查找匹配的报告文件
        report_file = None
        for filename in os.listdir(reports_folder):
            if filename.startswith(f"report_{report_id}_") and filename.endswith('.json'):
                report_file = os.path.join(reports_folder, filename)
                break
        
        if not report_file or not os.path.exists(report_file):
            flash('报告不存在', 'error')
            return redirect(url_for('main.index'))
        
        # 加载报告并重新生成 CSV
        with open(report_file, 'r', encoding='utf-8') as f:
            report_data = json.load(f)
        
        # 构建临时报告对象
        report = EvaluationReport(
            report_id=report_data['report_id'],
            total_cases=report_data['total_cases'],
            successful_cases=report_data['successful_cases'],
            failed_cases=report_data['failed_cases'],
            average_accuracy=report_data['average_accuracy'],
            average_recall=report_data['average_recall'],
            total_latency_ms=report_data['total_latency_ms'],
            results=[]
        )
        
        # 导出 CSV
        evaluation_service = get_evaluation_service()
        csv_path = evaluation_service.export_report_csv(report)
        
        return send_file(
            csv_path,
            as_attachment=True,
            download_name=f"rag_evaluation_{report_id}.csv",
            mimetype='text/csv'
        )
        
    except Exception as e:
        flash(f'导出失败：{str(e)}', 'error')
        return redirect(url_for('main.report', report_id=report_id))


@main_bp.route('/api/progress')
def get_progress():
    """API: 获取当前评估进度（用于前端轮询）"""
    # 简化实现，实际项目需要使用 Redis 或其他共享存储
    return jsonify({'status': 'not_implemented', 'message': '进度跟踪功能待实现'})


@main_bp.route('/health')
def health_check():
    """健康检查端点"""
    return jsonify({
        'status': 'healthy',
        'mock_mode': Config.USE_MOCK_RAG,
        'rag_api_url': Config.RAG_API_URL if not Config.USE_MOCK_RAG else 'N/A'
    })


# 错误处理
@main_bp.errorhandler(413)
def too_large(e):
    """处理文件过大错误"""
    flash('上传的文件过大', 'error')
    return redirect(url_for('main.index'))


@main_bp.errorhandler(404)
def not_found(e):
    """处理 404 错误"""
    return render_template('error.html', error='页面未找到'), 404


@main_bp.errorhandler(500)
def server_error(e):
    """处理服务器错误"""
    return render_template('error.html', error='服务器内部错误'), 500
