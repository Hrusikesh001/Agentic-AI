from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).with_name(".env"))

from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tracers.langchain import wait_for_all_tracers

# Prompt
prompt = PromptTemplate.from_template("{question}")

# Local LLM
model = ChatOllama(model="llama3.2")

# Parser
parser = StrOutputParser()

# Chain
chain = prompt | model | parser

# Execute
result = chain.invoke({
    "question": "What is the capital of India?"
})

print(result)

# Wait for LangSmith traces
wait_for_all_tracers()