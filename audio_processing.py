import pyaudio
import wave
import requests
import json
import base64
import os

# 音频录制
def audio_record(rec_time, filename):
    """
    录制音频生成 WAV 文件
    :param rec_time: 录制时长（秒）
    :param filename: 输出的文件名
    """
    CHUNK = 1024  # 数据流块大小
    FORMAT = pyaudio.paInt16  # 16bit PCM 编码格式
    CHANNELS = 1  # 单声道
    RATE = 16000  # 采样率 16kHz

    p = pyaudio.PyAudio()
    stream = p.open(format=FORMAT,
                    channels=CHANNELS,
                    rate=RATE,
                    input=True,
                    frames_per_buffer=CHUNK)
    print("🎙️ 开始录音...")
    frames = []
    for _ in range(0, int(RATE / CHUNK * rec_time)):
        data = stream.read(CHUNK)
        frames.append(data)

    print("🎙️ 录音完成！")
    stream.stop_stream()
    stream.close()
    p.terminate()

    with wave.open(filename, 'wb') as f:
        f.setnchannels(CHANNELS)
        f.setsampwidth(p.get_sample_size(FORMAT))
        f.setframerate(RATE)
        f.writeframes(b''.join(frames))


# 获取百度语音 API 的 Access Token
def get_access_token(api_key, secret_key):
    """
    获取百度语音 API 的 access token
    :param api_key: 应用的 API_KEY
    :param secret_key: 应用的 SECRET_KEY
    :return: access token
    """
    url = "https://aip.baidubce.com/oauth/2.0/token"
    params = {"grant_type": "client_credentials", "client_id": api_key, "client_secret": secret_key}
    response = requests.post(url, params=params)
    return response.json().get("access_token")


# 百度语音识别
def baidu_yuyin(file_path, token):
    """
    使用百度语音 API 将语音文件转换为文本
    :param file_path: 音频文件路径
    :param token: 百度 API 的 Access Token
    :return: 识别文本
    """
    try:
        RATE = "16000"
        FORMAT = "wav"
        DEV_PID = "1536"  # 普通话识别
        CUID = "123456PYTHON"

        with open(file_path, "rb") as f:
            speech = base64.b64encode(f.read()).decode("utf-8")
        size = os.path.getsize(file_path)

        headers = {"Content-Type": "application/json"}
        url = "https://vop.baidu.com/server_api"
        data = {
            "format": FORMAT,
            "rate": RATE,
            "dev_pid": DEV_PID,
            "speech": speech,
            "cuid": CUID,
            "len": size,
            "channel": 1,
            "token": token,
        }
        response = requests.post(url, json=data, headers=headers)
        result = response.json()
        return result.get("result", ["识别失败"])[0]
    except Exception as e:
        return f"识别错误: {e}"
