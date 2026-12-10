"""Any OpenAI SDK works unchanged: only base_url and api_key change."""
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="pk-dev-support")
reply = client.chat.completions.create(
    model="mock",  # or gpt-4o-mini / claude-haiku / llama-local from your config
    messages=[{"role": "user", "content": "Customer PAN ABCPE1234F wants a refund to asha@okicici"}],
)
print(reply.choices[0].message.content)
