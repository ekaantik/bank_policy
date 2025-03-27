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
            model="llama3-70b-8192",#llama3-70b-8192",Mixtral-8x7B-32768,llama-3.1-8b-instant
            messages=[{"role": "user", "content": prompt}],
            temperature=0.05,              
            max_tokens=1200,              
            top_p=0.9,                    
            frequency_penalty=0.0,        
            presence_penalty=0.0,         
            stop=None,                    # No stop sequence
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
