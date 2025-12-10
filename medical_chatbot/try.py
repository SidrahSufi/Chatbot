from huggingface_hub import InferenceClient
import os
from dotenv import load_dotenv

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")

client = InferenceClient(
    model="google/flan-t5-small",
    token=HF_TOKEN
)

response = client.post(json={"inputs": "Translate 'Hello' to French."}, task="text2text-generation")
print(response.content.decode("utf-8"))
