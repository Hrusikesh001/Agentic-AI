import os
from pathlib import Path
from dotenv import load_dotenv
from langsmith import traceable

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tracers.langchain import wait_for_all_tracers


# ---------- LangSmith configuration ----------

load_dotenv()

os.environ["LANGSMITH_AGENT_ID"] = "rag-chatbot"

PDF_PATH = str(Path(__file__).resolve().parent / "islr.pdf")


# ---------- Traced setup steps ----------

@traceable(name="load_pdf")
def load_pdf(path: str):
    loader = PyPDFLoader(path)
    return loader.load()


@traceable(name="split_documents")
def split_documents(docs, chunk_size=1000, chunk_overlap=150):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    return splitter.split_documents(docs)


@traceable(name="build_vectorstore")
def build_vectorstore(splits):

    emb = OllamaEmbeddings(model="bge-m3:latest")

    batch_size = 4
    vs = None

    print(f"Total chunks: {len(splits)}")

    if not splits:
        raise ValueError("No document chunks found")

    for i in range(0, len(splits), batch_size):

        batch = splits[i:i + batch_size]

        if vs is None:
            vs = FAISS.from_documents(batch, emb)
        else:
            vs.add_documents(batch)

        print(
            f"Processed "
            f"{min(i + batch_size, len(splits))}/{len(splits)} chunks"
        )

    print("FAISS index created successfully!")

    return vs


@traceable(name="setup_pipeline")
def setup_pipeline(pdf_path: str):

    docs = load_pdf(pdf_path)

    splits = split_documents(docs)

    vs = build_vectorstore(splits)

    return vs


# ---------- Pipeline ----------

llm = ChatOllama(
    model="llama3.2",
    temperature=0
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a PDF question-answering assistant. "
        "Answer the user's question using only the provided context. "
        "Carefully examine all retrieved documents. "
        "If the answer is not present in the context, "
        "say you don't know."
    ),
    (
        "human",
        "Question: {question}\n\nContext:\n{context}"
    )
])


# Format and display retrieved documents
def format_docs(docs):

    formatted_docs = []

    print("\n========== Retrieved Documents ==========")

    for i, doc in enumerate(docs, start=1):

        page = doc.metadata.get("page", 0) + 1

        print(f"\nChunk {i} | PDF Page {page}")
        print(doc.page_content)

        formatted_docs.append(
            f"[PDF Page {page}]\n{doc.page_content}"
        )

    return "\n\n".join(formatted_docs)


# Build the index under traced setup
vectorstore = setup_pipeline(PDF_PATH)

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 8}
)

parallel = RunnableParallel({
    "context": retriever | RunnableLambda(format_docs),
    "question": RunnablePassthrough(),
})

chain = parallel | prompt | llm | StrOutputParser()


# ---------- Run queries ----------

print("\nPDF RAG ready. Type 'exit' to stop.")

config = {
    "run_name": "pdf_rag_query",
    "tags": ["rag", "pdf", "ollama"],
    "metadata": {
        "model": "llama3.2",
        "embedding": "bge-m3:latest",
        "retriever_k": 8
    }
}

try:

    while True:

        q = input("\nQ: ").strip()

        if q.lower() in ["exit", "quit"]:
            break

        if not q:
            continue

        ans = chain.invoke(q, config=config)

        print("\nA:", ans)

except KeyboardInterrupt:
    print("\nExiting...")

finally:
    wait_for_all_tracers()