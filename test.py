import requests, os
from dotenv import load_dotenv
load_dotenv()

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
NVIDIA_API_URL = os.getenv("NVIDIA_API_URL")
NVIDIA_MODEL = os.getenv("NVIDIA_MODEL")


payload = {
    "model": NVIDIA_MODEL,
    "messages": [
        {
            "role": "user",
            "content": "whats 1+1?"
        }
    ],
    "temperature": 0.6,
    "top_p": 0.7,
    "frequency_penalty": 0,
    "presence_penalty": 0,
    "max_tokens": 4096,
    "stream": False
}
headers = {
    "accept": "application/json",
    "content-type": "application/json",
    "authorization": "Bearer "+NVIDIA_API_KEY
}

response = requests.post(NVIDIA_API_URL, json=payload, headers=headers)

print(response.text)