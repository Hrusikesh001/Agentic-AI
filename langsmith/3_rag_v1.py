import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

os.environ["LANGSMITH_AGENT_ID"] = "rag-chatbot"
os.environ["LANGSMITH_AGENT_ENVIRONMENT"] = "local"


load_dotenv()

PDF_PATH = "islr.pdf"

# 1) Load PDF
loader = PyPDFLoader(PDF_PATH)
docs = loader.load()

# 2) Chunk
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)

splits = splitter.split_documents(docs)

# 3) Embed + index

emb = OllamaEmbeddings(model="bge-m3:latest")

batch_size = 4
vs = None

print(f"Total chunks: {len(splits)}")

for i in range(0, len(splits), batch_size):

    batch = splits[i:i + batch_size]

    if vs is None:
        vs = FAISS.from_documents(batch, emb)
    else:
        vs.add_documents(batch)

    print(f"Processed {min(i + batch_size, len(splits))}/{len(splits)} chunks")

print("FAISS index created successfully!")

retriever = vs.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

# 4) Prompt
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer ONLY from the provided context. "
        "If not found, say you don't know."
    ),
    (
        "human",
        "Question: {question}\n\nContext:\n{context}"
    )
])

# 5) Chain
llm = ChatOllama(
    model="llama3.2",
    temperature=0
)

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

parallel = RunnableParallel({
    "context": retriever | RunnableLambda(format_docs),
    "question": RunnablePassthrough()
})

chain = parallel | prompt | llm | StrOutputParser()

# 6) Ask questions
print("PDF RAG ready. Ask a question (or Ctrl+C to exit).")

q = input("\nQ: ")

ans = chain.invoke(q.strip())

print("\nA:", ans)