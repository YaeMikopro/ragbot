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
    LOCAL_MODEL_PATH = os.getenv('LOCAL_MODEL_PATH')
    FAISS_INDEX_PATH = os.getenv('FAISS_INDEX_PATH', 'faiss_index')

    # Flask Settings
    FLASK_HOST = os.getenv('FLASK_HOST', '0.0.0.0')
    FLASK_PORT = int(os.getenv('FLASK_PORT', 5000))
    FLASK_DEBUG = os.getenv('FLASK_DEBUG', 'True').lower() == 'true'

    # 验证必要的配置
    @classmethod
    def validate(cls):
        required_vars = ['MOONSHOT_API_KEY']
        missing = [var for var in required_vars if not getattr(cls, var)]
        if missing:
            raise ValueError(f"Missing required environment variables: {', '.join(missing)}")