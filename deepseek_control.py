DEEPSEEK_API_KEY = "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"  # Replace with your DeepSeek API key
DEEPSEEK_API_URL = "https://openrouter.ai/api/v1/chat/completions"  # DeepSeek API endpoint
import requests
import json
import os

def call_deepseek_api(prompt, max_tokens=800):
    """
    Sends a prompt to the DeepSeek API with controlled parameters.
    Adjust parameters (temperature, top_p, etc.) as needed.
    """
    headers = {
        'Authorization': f'Bearer {DEEPSEEK_API_KEY}',
        'Content-Type': 'application/json'
    }
    data = {
        "model": "deepseek/deepseek-chat:free",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.6,
        "top_p": 0.8,
        "frequency_penalty": 0.8,
        "presence_penalty": 1.2,
        "stop": ["END"],
        "user": "user12345"
    }
    response = requests.post(DEEPSEEK_API_URL, headers=headers, json=data)
    try:
        res_json = response.json()
    except Exception as e:
        print("Failed to decode JSON response:", e)
        print("Response text:", response.text)
        return "Error: Unable to decode API response."
    if 'choices' in res_json:
        return res_json['choices'][0]['message']['content']
    else:
        print("API response missing 'choices' key. Full response:")
        print(json.dumps(res_json, indent=4))
        return "Error: API response did not contain choices."
