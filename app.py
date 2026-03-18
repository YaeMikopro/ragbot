import os
import sqlite3
import time
from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from flask_login import LoginManager, login_user, login_required, logout_user, current_user, UserMixin
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.llms.moonshot import Moonshot
from langchain.chains import RetrievalQA
from dotenv import load_dotenv
from api_client import ChatBot
from audio_processing import audio_record, get_access_token, baidu_yuyin
from tts import speak_text
from config import Config

# 加载环境变量
load_dotenv()

app = Flask(__name__)

# 配置
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'default-secret-key-change-in-production')
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['DATABASE'] = 'users.db'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
ALLOWED_EXTENSIONS = {'pdf', 'doc', 'docx', 'ppt', 'pptx', 'txt'}

# 验证配置
Config.validate()

# 初始化 Flask-Login
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"
login_manager.login_message = "请先登录后再访问此页面"


# 初始化数据库
def init_db():
    with sqlite3.connect(app.config['DATABASE']) as conn:
        # 用户表
        conn.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                is_admin BOOLEAN DEFAULT FALSE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # 反馈表
        conn.execute('''
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                feedback_type TEXT NOT NULL,
                feedback TEXT NOT NULL,
                status TEXT DEFAULT '待处理',
                admin_reply TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        ''')

        # 聊天历史表（可选）
        conn.execute('''
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        ''')

        conn.commit()

        # 创建默认管理员（如果不存在）
        create_default_admin()


def create_default_admin():
    """创建默认管理员账户"""
    with sqlite3.connect(app.config['DATABASE']) as conn:
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM users WHERE is_admin = 1')
        admin = cursor.fetchone()

        if not admin:
            cursor.execute('''
                INSERT INTO users (username, password, is_admin)
                VALUES (?, ?, ?)
            ''', ('admin', 'admin123', True))
            conn.commit()
            print("默认管理员已创建 - 用户名: admin, 密码: admin123")


# 用户模型
class User(UserMixin):
    def __init__(self, id, username, is_admin=False):
        self.id = id
        self.username = username
        self.is_admin = is_admin

    @staticmethod
    def get(user_id):
        with sqlite3.connect(app.config['DATABASE']) as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT id, username, is_admin FROM users WHERE id = ?', (user_id,))
            user_data = cursor.fetchone()
            if user_data:
                return User(id=user_data[0], username=user_data[1], is_admin=user_data[2])
        return None

    @staticmethod
    def find_by_username(username):
        with sqlite3.connect(app.config['DATABASE']) as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT id, username, password, is_admin FROM users WHERE username = ?', (username,))
            user_data = cursor.fetchone()
            if user_data:
                return {'id': user_data[0], 'username': user_data[1], 'password': user_data[2],
                        'is_admin': user_data[3]}
        return None


# 加载用户
@login_manager.user_loader
def load_user(user_id):
    return User.get(user_id)


# 检查文件扩展名
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# 初始化RAG组件
def init_rag_components():
    """初始化RAG相关组件"""
    global retriever, chatbot, baidu_token

    try:
        # 初始化嵌入模型和检索器
        embeddings = SentenceTransformerEmbeddings(model_name=Config.LOCAL_MODEL_PATH)
        if os.path.exists(Config.FAISS_INDEX_PATH):
            vector_db = FAISS.load_local(Config.FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
            retriever = vector_db.as_retriever(search_kwargs={"k": 3})
        else:
            retriever = None
            print(f"FAISS索引不存在: {Config.FAISS_INDEX_PATH}")

        # 初始化聊天机器人
        chatbot = ChatBot(Config.MOONSHOT_API_KEY)

        # 获取百度语音token
        if Config.BAIDU_API_KEY and Config.BAIDU_SECRET_KEY:
            baidu_token = get_access_token(Config.BAIDU_API_KEY, Config.BAIDU_SECRET_KEY)
        else:
            baidu_token = None

        print("RAG组件初始化完成")
    except Exception as e:
        print(f"RAG组件初始化失败: {e}")
        retriever = None
        chatbot = None
        baidu_token = None


# 全局变量
retriever = None
chatbot = None
baidu_token = None


# 处理上传的PDF并保存FAISS文件
def process_pdfs_to_faiss(file_path, output_path, chunk_size=1024, chunk_overlap=200):
    """处理上传的文件并更新FAISS索引"""
    try:
        # 根据文件类型选择加载器
        file_ext = os.path.splitext(file_path)[1].lower()

        if file_ext == '.pdf':
            loader = PyPDFLoader(file_path)
            text_result = loader.load()
        else:
            # 可以添加其他文件类型的支持
            raise ValueError(f"不支持的文件类型: {file_ext}")

        # 分割文本
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        all_documents = []

        for page in text_result:
            if page.page_content.strip():
                documents = text_splitter.split_text(page.page_content)
                all_documents.extend(documents)

        print(f"提取文档数量: {len(all_documents)}")

        # 加载嵌入模型
        embeddings = SentenceTransformerEmbeddings(model_name=Config.LOCAL_MODEL_PATH)

        # 创建或更新FAISS向量数据库
        if os.path.exists(output_path):
            # 加载现有数据库并添加新文档
            vectorDB = FAISS.load_local(output_path, embeddings, allow_dangerous_deserialization=True)
            vectorDB.add_texts(texts=all_documents)
        else:
            # 创建新数据库
            vectorDB = FAISS.from_texts(texts=all_documents, embedding=embeddings)

        # 保存FAISS数据库
        vectorDB.save_local(output_path)
        print(f"FAISS数据库已保存到: {output_path}")

        return True, f"成功处理 {len(all_documents)} 个文档片段"

    except Exception as e:
        print(f"处理文件失败: {e}")
        return False, str(e)


# 路由：首页
@app.route('/')
def main():
    if current_user.is_authenticated:
        return redirect(url_for('upload_page'))
    return redirect(url_for('login'))


# 路由：用户登录
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        user_data = User.find_by_username(username)
        if user_data and user_data['password'] == password:
            user = User(id=user_data['id'], username=user_data['username'], is_admin=user_data['is_admin'])
            login_user(user)
            flash('登录成功!', 'success')

            # 根据用户角色跳转
            if user.is_admin:
                return redirect(url_for('admin_dashboard'))
            return redirect(url_for('upload_page'))
        else:
            flash('用户名或密码错误!', 'danger')

    return render_template('login.html')


# 路由：管理员登录
@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        user_data = User.find_by_username(username)
        if user_data and user_data['password'] == password and user_data['is_admin']:
            user = User(id=user_data['id'], username=user_data['username'], is_admin=True)
            login_user(user)
            flash('管理员登录成功!', 'success')
            return redirect(url_for('admin_dashboard'))
        else:
            flash('管理员用户名或密码错误!', 'danger')

    return render_template('admin_login.html')


# 路由：微信登录页面
@app.route('/wechat/login')
def wechat_login():
    return render_template('wechat_login.html')


# 路由：用户注册
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        with sqlite3.connect(app.config['DATABASE']) as conn:
            cursor = conn.cursor()
            try:
                cursor.execute('INSERT INTO users (username, password, is_admin) VALUES (?, ?, ?)',
                               (username, password, False))
                conn.commit()
                flash('注册成功! 请登录!', 'success')
                return redirect(url_for('login'))
            except sqlite3.IntegrityError:
                flash('用户名已存在!', 'danger')

    return render_template('register.html')


# 路由：上传文件页面
@app.route('/upload', methods=['GET', 'POST'])
@login_required
def upload_page():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('请选择要上传的文件', 'danger')
            return redirect(request.url)

        file = request.files['file']
        if file.filename == '':
            flash('请选择要上传的文件', 'danger')
            return redirect(request.url)

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)

            # 确保目录存在
            os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)

            try:
                # 处理文件并更新FAISS索引
                success, message = process_pdfs_to_faiss(file_path, Config.FAISS_INDEX_PATH)

                if success:
                    flash(f'文件上传成功! {message}', 'success')
                    # 重新初始化RAG组件
                    init_rag_components()
                else:
                    flash(f'文件处理失败: {message}', 'danger')

            except Exception as e:
                flash(f'文件处理出错: {str(e)}', 'danger')
            finally:
                # 可选：删除上传的文件以节省空间
                # os.remove(file_path)
                pass

            return redirect(url_for('upload_page'))
        else:
            flash('不支持的文件类型! 请上传PDF、Word、PPT或TXT文件', 'danger')

    return render_template('upload.html')


# 路由：问答界面
@app.route('/qa')
@login_required
def qa_interface():
    return render_template('qa_interface.html', username=current_user.username)


# 路由：问答API
@app.route('/ask', methods=['POST'])
@login_required
def ask():
    """处理问答请求"""
    data = request.json
    question = data.get('question', '')

    if not question:
        return jsonify({'error': '问题不能为空'}), 400

    try:
        # 加载 FAISS 向量数据库
        embeddings = SentenceTransformerEmbeddings(model_name=Config.LOCAL_MODEL_PATH)

        if not os.path.exists(Config.FAISS_INDEX_PATH):
            return jsonify({'error': '请先上传文件构建知识库'}), 400

        loaded_vectorDB = FAISS.load_local(Config.FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
        retriever = loaded_vectorDB.as_retriever(search_kwargs={"k": 3})

        # 检索相关文档
        retrieved_docs = retriever.get_relevant_documents(question)

        # 使用流式回复
        bot_replies = chatbot.reply_stream(question, retrieved_docs)
        accumulated_reply = ""

        for partial_reply in bot_replies:
            accumulated_reply = partial_reply

        # 保存聊天历史
        with sqlite3.connect(app.config['DATABASE']) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO chat_history (user_id, question, answer)
                VALUES (?, ?, ?)
            ''', (current_user.id, question, accumulated_reply))
            conn.commit()

        return jsonify({
            'answer': accumulated_reply,
            'status': 'success'
        })

    except Exception as e:
        print(f"问答处理错误: {e}")
        return jsonify({'error': str(e)}), 500


# 路由：语音识别API
@app.route('/speech-to-text', methods=['POST'])
@login_required
def speech_to_text():
    """语音转文本"""
    if 'audio' not in request.files:
        return jsonify({'error': '没有音频文件'}), 400

    audio_file = request.files['audio']
    temp_path = os.path.join(app.config['UPLOAD_FOLDER'], 'temp_audio.wav')
    audio_file.save(temp_path)

    try:
        if baidu_token:
            text = baidu_yuyin(temp_path, baidu_token)
            return jsonify({'text': text})
        else:
            return jsonify({'error': '语音识别服务未配置'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


# 路由：文本转语音API
@app.route('/text-to-speech', methods=['POST'])
@login_required
def text_to_speech():
    """文本转语音"""
    data = request.json
    text = data.get('text', '')

    if not text:
        return jsonify({'error': '文本不能为空'}), 400

    try:
        # 这里可以返回音频文件或使用浏览器的TTS
        return jsonify({'status': 'success'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# 路由：获取聊天历史
@app.route('/chat-history')
@login_required
def get_chat_history():
    """获取用户的聊天历史"""
    with sqlite3.connect(app.config['DATABASE']) as conn:
        cursor = conn.cursor()
        cursor.execute('''
            SELECT question, answer, created_at 
            FROM chat_history 
            WHERE user_id = ? 
            ORDER BY created_at DESC 
            LIMIT 50
        ''', (current_user.id,))
        history = cursor.fetchall()

    return jsonify([{
        'question': h[0],
        'answer': h[1],
        'time': h[2]
    } for h in history])


# 路由：清空聊天历史
@app.route('/clear-history', methods=['POST'])
@login_required
def clear_history():
    """清空用户的聊天历史"""
    with sqlite3.connect(app.config['DATABASE']) as conn:
        cursor = conn.cursor()
        cursor.execute('DELETE FROM chat_history WHERE user_id = ?', (current_user.id,))
        conn.commit()

    return jsonify({'status': 'success'})


# 路由：管理员仪表盘
@app.route('/admin/dashboard', methods=['GET', 'POST'])
@login_required
def admin_dashboard():
    if not current_user.is_admin:
        flash('您没有权限访问此页面', 'danger')
        return redirect(url_for('upload_page'))

    # 获取所有用户
    with sqlite3.connect(app.config['DATABASE']) as conn:
        cursor = conn.cursor()
        cursor.execute('SELECT id, username, is_admin, created_at FROM users')
        users = cursor.fetchall()

    # 获取所有反馈
    with sqlite3.connect(app.config['DATABASE']) as conn:
        cursor = conn.cursor()
        cursor.execute('''
            SELECT feedback.id, users.username, feedback.feedback_type, 
                   feedback.feedback, feedback.status, feedback.admin_reply, 
                   feedback.created_at
            FROM feedback
            JOIN users ON feedback.user_id = users.id
            ORDER BY feedback.created_at DESC
        ''')
        feedbacks = cursor.fetchall()

    # 处理添加用户
    if request.method == 'POST' and 'add_user' in request.form:
        username = request.form['username']
        password = request.form['password']
        is_admin = 'is_admin' in request.form

        with sqlite3.connect(app.config['DATABASE']) as conn:
            cursor = conn.cursor()
            try:
                cursor.execute('INSERT INTO users (username, password, is_admin) VALUES (?, ?, ?)',
                               (username, password, is_admin))
                conn.commit()
                flash('用户添加成功!', 'success')
            except sqlite3.IntegrityError:
                flash('用户名已存在!', 'danger')

        return redirect(url_for('admin_dashboard'))

    # 处理删除用户
    if request.method == 'POST' and 'delete_user' in request.form:
        user_id = request.form['user_id']

        if int(user_id) == current_user.id:
            flash('不能删除当前登录的管理员账户', 'danger')
        else:
            with sqlite3.connect(app.config['DATABASE']) as conn:
                cursor = conn.cursor()
                cursor.execute('DELETE FROM users WHERE id = ?', (user_id,))
                cursor.execute('DELETE FROM feedback WHERE user_id = ?', (user_id,))
                cursor.execute('DELETE FROM chat_history WHERE user_id = ?', (user_id,))
                conn.commit()
                flash('用户删除成功!', 'success')

        return redirect(url_for('admin_dashboard'))

    # 处理反馈回复
    if request.method == 'POST' and 'reply_feedback' in request.form:
        feedback_id = request.form['feedback_id']
        admin_reply = request.form['admin_reply']
        status = request.form.get('status', '已处理')

        with sqlite3.connect(app.config['DATABASE']) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                UPDATE feedback 
                SET admin_reply = ?, status = ? 
                WHERE id = ?
            ''', (admin_reply, status, feedback_id))
            conn.commit()
            flash('反馈回复已保存!', 'success')

        return redirect(url_for('admin_dashboard'))

    # 处理删除反馈
    if request.method == 'POST' and 'delete_feedback' in request.form:
        feedback_id = request.form['feedback_id']

        with sqlite3.connect(app.config['DATABASE']) as conn:
            cursor = conn.cursor()
            cursor.execute('DELETE FROM feedback WHERE id = ?', (feedback_id,))
            conn.commit()
            flash('反馈删除成功!', 'success')

        return redirect(url_for('admin_dashboard'))

    return render_template('admin_dashboard.html', users=users, feedbacks=feedbacks)


# 路由：用户反馈
@app.route('/feedback', methods=['GET', 'POST'])
@login_required
def feedback():
    if request.method == 'POST':
        feedback_type = request.form.get('feedback_type', '其他')
        feedback_text = request.form['feedback']
        user_id = current_user.id

        with sqlite3.connect(app.config['DATABASE']) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO feedback (user_id, feedback_type, feedback)
                VALUES (?, ?, ?)
            ''', (user_id, feedback_type, feedback_text))
            conn.commit()

        flash('反馈提交成功! 感谢您的建议', 'success')
        return redirect(url_for('feedback'))

    return render_template('feedback.html')


# 路由：退出登录
@app.route('/logout')
@login_required
def logout():
    logout_user()
    session.clear()
    flash('您已成功退出登录', 'info')
    return redirect(url_for('login'))


# 路由：静态文件
@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory('static', filename)


# 错误处理
@app.errorhandler(404)
def not_found_error(error):
    return render_template('404.html'), 404


@app.errorhandler(500)
def internal_error(error):
    return render_template('500.html'), 500


if __name__ == '__main__':
    # 初始化数据库
    init_db()

    # 创建上传文件夹
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

    # 初始化RAG组件
    init_rag_components()

    # 启动应用
    app.run(
        host=Config.FLASK_HOST,
        port=Config.FLASK_PORT,
        debug=Config.FLASK_DEBUG
    )