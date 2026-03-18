import requests
import json

class ChatBot:
    def __init__(self, api_key, model="moonshot-v1-128k", temperature=0.3, top_p=1.0,
                 base_url="https://api.moonshot.cn/v1/chat/completions"):
        if not api_key:
            raise ValueError("API key is required")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.base_url = base_url

    def reply_stream(self, user_query, retrieved_docs):
        # 将检索到的文档整合为上下文
        context = [{"role": "system", "content": doc.page_content} for doc in retrieved_docs]
        messages = context + [{"role": "user", "content": user_query}]
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "messages": messages,
            "stream": True  # 启用流式输出
        }

        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + self.api_key
        }

        try:
            response = requests.post(self.base_url, headers=headers, json=body, stream=True)
            if response.status_code == 200:
                accumulated_text = ""
                for line in response.iter_lines():
                    if line:
                        line = line.decode("utf-8").strip()
                        if line == "data: [DONE]":
                            break
                        if line.startswith("data:"):
                            line_data = line[len("data:"):].strip()
                            try:
                                json_data = json.loads(line_data)
                                delta_content = json_data.get("choices", [{}])[0].get("delta", {}).get("content", "")
                                if delta_content:
                                    accumulated_text += delta_content
                                    yield accumulated_text
                            except json.JSONDecodeError:
                                continue
            else:
                yield f"请求失败: {response.status_code}, {response.text}"
        except Exception as e:
            yield f"调用模型失败: {e}"