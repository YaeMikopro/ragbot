import gradio as gr
import time
from faiss_loader import load_faiss
from api_client import ChatBot
from tts import speak_text
from audio_processing import audio_record, get_access_token, baidu_yuyin
from config import Config

# 验证配置
Config.validate()

# 初始化
retriever = load_faiss(Config.LOCAL_MODEL_PATH, Config.FAISS_INDEX_PATH)
chatbot = ChatBot(Config.MOONSHOT_API_KEY)

# 获取百度语音 token
TOKEN = get_access_token(Config.BAIDU_API_KEY, Config.BAIDU_SECRET_KEY)

def chat_interface(user_input, history):
    history = history or []
    retrieved_docs = retriever.invoke(user_input) if retriever else []

    # 流式输出 bot 的回复
    bot_replies = chatbot.reply_stream(user_input, retrieved_docs)
    accumulated_reply = ""

    for partial_reply in bot_replies:
        # 更新历史记录并逐步传递给前端
        accumulated_reply = partial_reply
        display_history = history + [{"role": "user", "content": user_input},
                                     {"role": "assistant", "content": accumulated_reply}]
        yield display_history, display_history
        time.sleep(0.05)  # 控制字符显示速度

    # 最终回复更新到历史记录中
    history.append({"role": "user", "content": user_input})
    history.append({"role": "assistant", "content": accumulated_reply})
    # speak_text(accumulated_reply)


def record_and_transcribe(rec_time, history):
    history = history or []
    audio_file = "recorded_audio.wav"
    audio_record(rec_time, audio_file)
    transcribed_text = baidu_yuyin(audio_file, TOKEN)

    # 更新聊天记录
    history.append({"role": "user", "content": f"[录音内容] ({audio_file})"})
    history.append({"role": "assistant", "content": transcribed_text})
    return history, history


# Gradio UI
with gr.Blocks() as demo:
    gr.Markdown("### 🌕 RAG思政聊天系统管理员模板 ")
    chatbot_ui = gr.Chatbot(label="聊天记录", type="messages")
    user_input = gr.Textbox(label="请输入您的问题：", placeholder="开始与 AI 对话...")
    send_button = gr.Button("发送")
    record_button = gr.Button("录音并识别")
    clear_button = gr.Button("清除记录")

    send_button.click(chat_interface, inputs=[user_input, chatbot_ui],
                     outputs=[chatbot_ui, chatbot_ui], queue=True)
    record_button.click(record_and_transcribe,
                       inputs=[gr.Slider(minimum=1, maximum=10, label="录音时间（秒）"), chatbot_ui],
                       outputs=[chatbot_ui, chatbot_ui], queue=True)
    clear_button.click(lambda: [], inputs=[], outputs=[chatbot_ui])

if __name__ == "__main__":
    demo.launch(share=True)