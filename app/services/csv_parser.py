"""
RAG 自动化测试系统 - CSV 文件解析模块
负责上传文件的验证、解析和数据转换
"""
import os
import csv
from typing import List, Optional, Tuple, Dict, Any
from werkzeug.utils import secure_filename

from app.config import Config
from app.models.models import TestCase


class CSVParser:
    """CSV 文件解析器"""
    
    # 必需的列名（支持多种命名变体）
    REQUIRED_COLUMNS = {
        'query': ['query', 'question', 'queries', 'questions', '用户问题', '问题'],
        'ground_truth_answer': ['ground_truth_answer', 'standard_answer', 'answer', 
                                'expected_answer', '标准答案', '答案', '参考答案']
    }
    
    # 可选的列名
    OPTIONAL_COLUMNS = {
        'ground_truth_context': ['ground_truth_context', 'context', 'reference_context',
                                 'document', '参考文档', '上下文', '标准上下文']
    }
    
    def __init__(self):
        """初始化解析器"""
        self.allowed_extensions = Config.ALLOWED_EXTENSIONS
        self.max_file_size = Config.MAX_CONTENT_LENGTH
    
    def validate_file(self, filename: str) -> Tuple[bool, str]:
        """
        验证文件是否合法
        
        Args:
            filename: 文件名
            
        Returns:
            Tuple[bool, str]: (是否合法，错误信息)
        """
        if not filename:
            return False, "未选择文件"
        
        # 检查文件扩展名
        ext = filename.rsplit('.', 1)[1].lower() if '.' in filename else ''
        if ext not in self.allowed_extensions:
            return False, f"不支持的文件格式：.{ext}，请上传 CSV 文件"
        
        return True, ""
    
    def parse_file(self, file_path: str) -> Tuple[List[TestCase], Optional[str]]:
        """
        解析 CSV 文件并转换为测试用例列表
        
        Args:
            file_path: CSV 文件路径
            
        Returns:
            Tuple[List[TestCase], Optional[str]]: (测试用例列表，错误信息)
        """
        try:
            test_cases = []
            
            with open(file_path, 'r', encoding='utf-8') as f:
                # 尝试检测编码，如果失败则使用 utf-8-sig
                reader = csv.DictReader(f)
                
                if not reader.fieldnames:
                    return [], "CSV 文件为空或格式不正确"
                
                # 映射实际列名到标准列名
                column_mapping = self._map_columns(reader.fieldnames)
                
                if 'error' in column_mapping:
                    return [], column_mapping['error']
                
                # 解析每一行数据
                for row_idx, row in enumerate(reader, start=2):  # 从第 2 行开始（第 1 行是表头）
                    try:
                        query = row.get(column_mapping['query'], '').strip()
                        ground_truth_answer = row.get(column_mapping['ground_truth_answer'], '').strip()
                        
                        # 验证必需字段
                        if not query:
                            continue  # 跳过空查询的行
                        
                        if not ground_truth_answer:
                            return [], f"第 {row_idx} 行的标准答案为空"
                        
                        # 获取可选字段
                        ground_truth_context = None
                        if 'ground_truth_context' in column_mapping:
                            ground_truth_context = row.get(
                                column_mapping['ground_truth_context'], ''
                            ).strip() or None
                        
                        # 创建测试用例
                        test_case = TestCase(
                            case_id=row_idx - 1,
                            query=query,
                            ground_truth_answer=ground_truth_answer,
                            ground_truth_context=ground_truth_context
                        )
                        test_cases.append(test_case)
                        
                    except Exception as e:
                        return [], f"解析第 {row_idx} 行时出错：{str(e)}"
                
                if not test_cases:
                    return [], "CSV 文件中没有有效的测试用例数据"
                
                return test_cases, None
                
        except UnicodeDecodeError:
            # 尝试其他编码
            try:
                return self._parse_with_encoding(file_path, 'gbk')
            except Exception:
                return [], "文件编码错误，请使用 UTF-8 或 GBK 编码的 CSV 文件"
        except Exception as e:
            return [], f"文件解析失败：{str(e)}"
    
    def _parse_with_encoding(self, file_path: str, encoding: str) -> Tuple[List[TestCase], Optional[str]]:
        """
        使用指定编码解析 CSV 文件
        
        Args:
            file_path: 文件路径
            encoding: 编码格式
            
        Returns:
            Tuple[List[TestCase], Optional[str]]: (测试用例列表，错误信息)
        """
        test_cases = []
        
        with open(file_path, 'r', encoding=encoding) as f:
            reader = csv.DictReader(f)
            
            if not reader.fieldnames:
                return [], "CSV 文件为空或格式不正确"
            
            # 映射实际列名到标准列名
            column_mapping = self._map_columns(reader.fieldnames)
            
            if 'error' in column_mapping:
                return [], column_mapping['error']
            
            # 解析每一行数据
            for row_idx, row in enumerate(reader, start=2):
                try:
                    query = row.get(column_mapping['query'], '').strip()
                    ground_truth_answer = row.get(column_mapping['ground_truth_answer'], '').strip()
                    
                    if not query:
                        continue
                    
                    if not ground_truth_answer:
                        return [], f"第 {row_idx} 行的标准答案为空"
                    
                    ground_truth_context = None
                    if 'ground_truth_context' in column_mapping:
                        ground_truth_context = row.get(
                            column_mapping['ground_truth_context'], ''
                        ).strip() or None
                    
                    test_case = TestCase(
                        case_id=row_idx - 1,
                        query=query,
                        ground_truth_answer=ground_truth_answer,
                        ground_truth_context=ground_truth_context
                    )
                    test_cases.append(test_case)
                    
                except Exception as e:
                    return [], f"解析第 {row_idx} 行时出错：{str(e)}"
            
            if not test_cases:
                return [], "CSV 文件中没有有效的测试用例数据"
            
            return test_cases, None
    
    def _map_columns(self, fieldnames: List[str]) -> Dict[str, str]:
        """
        将 CSV 的实际列名映射到标准列名
        
        Args:
            fieldnames: CSV 文件的列名列表
            
        Returns:
            Dict: 列名映射字典，如果出错则包含 'error' 键
        """
        mapping = {}
        fieldnames_lower = [f.strip().lower() for f in fieldnames]
        
        # 查找必需列
        for standard_name, variants in self.REQUIRED_COLUMNS.items():
            variants_lower = [v.lower() for v in variants]
            
            found = False
            for idx, field in enumerate(fieldnames_lower):
                if field in variants_lower:
                    mapping[standard_name] = fieldnames[idx]
                    found = True
                    break
            
            if not found:
                return {
                    'error': f"缺少必需的列：{standard_name}。"
                             f"请确保 CSV 包含以下列之一：{', '.join(self.REQUIRED_COLUMNS[standard_name])}"
                }
        
        # 查找可选列
        for standard_name, variants in self.OPTIONAL_COLUMNS.items():
            variants_lower = [v.lower() for v in variants]
            
            for idx, field in enumerate(fieldnames_lower):
                if field in variants_lower:
                    mapping[standard_name] = fieldnames[idx]
                    break
        
        return mapping
    
    def save_uploaded_file(self, file_storage, filename: str) -> Tuple[str, Optional[str]]:
        """
        保存上传的文件
        
        Args:
            file_storage: Werkzeug FileStorage 对象
            filename: 原始文件名
            
        Returns:
            Tuple[str, Optional[str]]: (保存的文件路径，错误信息)
        """
        try:
            # 验证文件
            is_valid, error_msg = self.validate_file(filename)
            if not is_valid:
                return '', error_msg
            
            # 生成安全的文件名
            safe_filename = secure_filename(filename)
            
            # 添加时间戳避免重名
            import time
            timestamp = int(time.time())
            unique_filename = f"{timestamp}_{safe_filename}"
            
            # 构建完整路径
            file_path = os.path.join(Config.UPLOAD_FOLDER, unique_filename)
            
            # 保存文件
            file_storage.save(file_path)
            
            return file_path, None
            
        except Exception as e:
            return '', f"文件保存失败：{str(e)}"
    
    def get_column_requirements(self) -> Dict[str, Any]:
        """
        获取 CSV 文件的列要求说明
        
        Returns:
            Dict: 列要求说明
        """
        return {
            'required_columns': {
                name: variants for name, variants in self.REQUIRED_COLUMNS.items()
            },
            'optional_columns': {
                name: variants for name, variants in self.OPTIONAL_COLUMNS.items()
            },
            'example': {
                'query': '什么是机器学习？',
                'ground_truth_answer': '机器学习是人工智能的一个分支...',
                'ground_truth_context': '机器学习，也称为 ML，是一种...'
            }
        }
