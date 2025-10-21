from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

LLM = HuggingFacePipeline.from_model_id(
  model_id="deepseek-ai/DeepSeek-V3.2-Exp",
  task="text-generation",
  pipeline_kwargs=dict(
    tempreture=0.5,
    max_new_tokens=100
  )
)

model = ChatHuggingFace(llm=LLM)

result = model.invoke("what is the capital of England")
print(result.content)