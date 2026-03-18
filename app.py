from flask import Flask, render_template, request, jsonify, send_from_directory
import time
from faiss_loader import load_faiss
from api_client import ChatBot
from config import Config
import os

# 验证配置
Config.validate()

app = Flask(__name__)

# Initialize components
retriever = load_faiss(Config.LOCAL_MODEL_PATH, Config.FAISS_INDEX_PATH)
chatbot = ChatBot(Config.MOONSHOT_API_KEY)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory('static', filename)

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    user_input = data['message']
    history = data.get('history', [])

    retrieved_docs = retriever.invoke(user_input) if retriever else []
    bot_replies = chatbot.reply_stream(user_input, retrieved_docs)

    accumulated_reply = ""
    for partial_reply in bot_replies:
        accumulated_reply = partial_reply
        time.sleep(0.1)

    history.append({"role": "user", "content": user_input})
    history.append({"role": "assistant", "content": accumulated_reply})

    return jsonify({
        'reply': accumulated_reply,
        'history': history
    })

if __name__ == '__main__':
    app.run(
        host=Config.FLASK_HOST,
        port=Config.FLASK_PORT,
        debug=Config.FLASK_DEBUG
    )