from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os

# load .env from variable
load_dotenv()

# get token from enviroment
api_key = os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")

llm=HuggingFaceEndpoint(
  repo_id="deepseek-ai/DeepSeek-V3.2-Exp",
  task="text-generation",
  huggingfacehub_api_token=api_key
)

model = ChatHuggingFace(llm=llm)

result = model.invoke("What is the capital of russia")

print(result.content)
