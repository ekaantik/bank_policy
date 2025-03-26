import json
import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("⚠️ GROQ_API_KEY is missing. Set it in the .env file.")

client = Groq(api_key=api_key)

def generate_llm_response(prompt):
    """
    Sends a prompt to Groq's Llama-3.1-8B model and extracts the response.
    """
    try:
        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",#llama3-70b-8192",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,              
            max_tokens=4096,              
            top_p=1.0,                    
            frequency_penalty=0.0,        
            presence_penalty=0.0,         
            stop=None,                   
            #stream=True
        )
        
        response_text = completion.choices[0].message.content.strip()
        
        try:
            return json.loads(response_text)
        except json.JSONDecodeError:
            print("⚠️ LLM response is not valid JSON. Returning raw text.")
            return response_text

    except Exception as e:
        print(f"⚠️ Error calling Groq API: {e}")
        return None
