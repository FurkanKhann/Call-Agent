import os
import requests

def analyze_file_with_gpt(audio, prompt, 
                                api_key="1691756e93b5488a9d15d3454dc483a4",
                                endpoint="https://testtimesassist1.openai.azure.com",
                                deployment="gpt-4.1-mini",
                                api_version="2025-01-01-preview"):
    
    

    # Build full prompt
    full_prompt = f"{prompt}\n\nCONTENT:\n{audio}"

    # Azure OpenAI endpoint
    url = f"{endpoint}/openai/deployments/{deployment}/chat/completions?api-version={api_version}"

    headers = {
        "Content-Type": "application/json",
        "api-key": api_key
    }

    body = {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": full_prompt}
        ]
    }

    response = requests.post(url, headers=headers, json=body)

    if response.status_code != 200:
        raise Exception(f"Request failed: {response.status_code} - {response.text}")

    data = response.json()
    return data["choices"][0]["message"]["content"]


# Usage example:
# result = analyze_file_with_azure_gpt("High_1_hin.txt", "Summarize this conversation")
# print(result)
