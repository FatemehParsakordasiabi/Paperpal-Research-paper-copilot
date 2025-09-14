
import os
from transformers import pipeline

class LocalLLM:
    def __init__(self):
        self.generator = pipeline("text2text-generation", model="google/flan-t5-base")

    def generate(self, prompt: str, max_tokens=512, temperature=0.2):
        out = self.generator(prompt, max_length=max_tokens)[0]["generated_text"]
        return out

def get_llm():
    provider = os.getenv("LLM_PROVIDER", "local").lower()
    if provider == "local":
        return LocalLLM()
    elif provider == "openai":
        import openai
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set")
        openai.api_key = os.getenv("OPENAI_API_KEY")
        class OpenAIWrap:
            def generate(self, prompt, max_tokens=512, temperature=0.2):
                resp = openai.ChatCompletion.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens, temperature=temperature
                )
                return resp.choices[0].message.content
        return OpenAIWrap()
    elif provider == "openrouter":
        import openai
        openai.api_key = os.getenv("OPENROUTER_API_KEY")
        openai.api_base = "https://openrouter.ai/api/v1"
        class ORWrap:
            def generate(self, prompt, max_tokens=512, temperature=0.2):
                resp = openai.ChatCompletion.create(
                    model="meta-llama/Meta-Llama-3.1-8B-Instruct:free",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens, temperature=temperature
                )
                return resp.choices[0].message.content
        return ORWrap()
    else:
        return LocalLLM()
