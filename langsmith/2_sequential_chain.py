import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tracers.langchain import wait_for_all_tracers

# Load environment variables
load_dotenv(Path(__file__).with_name(".env"))

# Set valid LangSmith agent ID
os.environ["LANGSMITH_AGENT_ID"] = "sequential-llm-app"
os.environ["LANGSMITH_AGENT_ENVIRONMENT"] = "local"

prompt1 = PromptTemplate(
    template="Generate a detailed report on {topic}",
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template="Generate a 5 pointer summary from the following text\n{text}",
    input_variables=["text"]
)

model = ChatOllama(model="llama3.2")

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser

config = {
    "run_name": "Sequential Chain",
    "tags": ["llm app", "report generation", "summarization"],
    "metadata": {
        "model": "llama3.2",
        "parser": "StrOutputParser"
    }
}

result = chain.invoke(
    {"topic": "Unemployment in Pakistan"},
    config=config
)

print(result)

# Wait for background tracing to complete
wait_for_all_tracers()