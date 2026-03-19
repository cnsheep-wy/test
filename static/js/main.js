// RAG 自动化测试系统 - 前端交互脚本

document.addEventListener('DOMContentLoaded', function() {
    // 文件拖拽上传支持
    const fileInputWrapper = document.querySelector('.file-input-wrapper');
    const fileInput = document.getElementById('file');
    
    if (fileInputWrapper && fileInput) {
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            fileInputWrapper.addEventListener(eventName, preventDefaults, false);
        });
        
        function preventDefaults(e) {
            e.preventDefault();
            e.stopPropagation();
        }
        
        ['dragenter', 'dragover'].forEach(eventName => {
            fileInputWrapper.addEventListener(eventName, () => {
                fileInputWrapper.style.borderColor = '#4A90D9';
                fileInputWrapper.style.background = '#f0f7ff';
            });
        });
        
        ['dragleave', 'drop'].forEach(eventName => {
            fileInputWrapper.addEventListener(eventName, () => {
                fileInputWrapper.style.borderColor = '#dee2e6';
                fileInputWrapper.style.background = 'white';
            });
        });
        
        fileInputWrapper.addEventListener('drop', (e) => {
            const dt = e.dataTransfer;
            const files = dt.files;
            
            if (files.length > 0) {
                fileInput.files = files;
                updateFileText(files[0].name);
            }
        });
        
        fileInput.addEventListener('change', () => {
            if (fileInput.files.length > 0) {
                updateFileText(fileInput.files[0].name);
            }
        });
        
        function updateFileText(filename) {
            const textElement = document.querySelector('.file-input-text');
            if (textElement) {
                textElement.textContent = `已选择：${filename}`;
                textElement.style.color = '#28a745';
            }
        }
    }
    
    // 自动隐藏闪现消息
    const flashMessages = document.querySelectorAll('.flash-message');
    flashMessages.forEach(msg => {
        setTimeout(() => {
            msg.style.opacity = '0';
            msg.style.transform = 'translateX(100%)';
            setTimeout(() => msg.remove(), 300);
        }, 5000);
    });
    
    // 表格行点击展开详情（可选功能）
    const tableRows = document.querySelectorAll('.results-table tbody tr');
    tableRows.forEach(row => {
        row.addEventListener('click', function() {
            // 可以在这里添加展开详情的逻辑
            console.log('Row clicked:', this.cells[0]?.textContent);
        });
    });
});

// 进度轮询函数（用于未来实现异步评估）
function startProgressPolling(reportId) {
    const progressInterval = setInterval(() => {
        fetch(`/api/progress/${reportId}`)
            .then(response => response.json())
            .then(data => {
                if (data.completed) {
                    clearInterval(progressInterval);
                    window.location.href = `/report/${reportId}`;
                } else {
                    updateProgressBar(data.current, data.total);
                }
            })
            .catch(err => console.error('Progress polling error:', err));
    }, 1000);
}

function updateProgressBar(current, total) {
    const progressBar = document.getElementById('progress-bar');
    const progressText = document.getElementById('progress-text');
    
    if (progressBar && progressText) {
        const percentage = Math.round((current / total) * 100);
        progressBar.style.width = percentage + '%';
        progressText.textContent = `${current}/${total} (${percentage}%)`;
    }
}

// 导出功能的确认提示
function confirmExport(format) {
    return confirm(`确定要导出 ${format.toUpperCase()} 格式的报告吗？`);
}
