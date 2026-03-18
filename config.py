import os
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()


class Config:
    # Moonshot API
    MOONSHOT_API_KEY = os.getenv('MOONSHOT_API_KEY')

    # Baidu Speech API
    BAIDU_API_KEY = os.getenv('BAIDU_API_KEY')
    BAIDU_SECRET_KEY = os.getenv('BAIDU_SECRET_KEY')

    # Model Paths
    LOCAL_MODEL_PATH = os.getenv('LOCAL_MODEL_PATH',
                                 r"C:\Users\86157\.cache\huggingface\hub\models--BAAI--bge-large-zh-v1.5\snapshots\79e7739b6ab944e86d6171e44d24c997fc1e0116")
    FAISS_INDEX_PATH = os.getenv('FAISS_INDEX_PATH', 'faiss_index')

    # Flask Settings
    SECRET_KEY = os.getenv('SECRET_KEY', 'dev-secret-key-change-in-production')
    FLASK_HOST = os.getenv('FLASK_HOST', '0.0.0.0')
    FLASK_PORT = int(os.getenv('FLASK_PORT', 5000))
    FLASK_DEBUG = os.getenv('FLASK_DEBUG', 'True').lower() == 'true'

    # 验证必要的配置
    @classmethod
    def validate(cls):
        required_vars = ['MOONSHOT_API_KEY']
        missing = [var for var in required_vars if not getattr(cls, var)]
        if missing:
            print(f"警告: 缺少环境变量: {', '.join(missing)}")
            print("请复制 .env.example 为 .env 并填写必要的配置")