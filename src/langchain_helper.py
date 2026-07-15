import os
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain_community.document_loaders.csv_loader import CSVLoader
# Switched to the standard HuggingFaceEmbeddings to completely bypass the internal version bug
from langchain_community.embeddings import HuggingFaceEmbeddings


from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import RetrievalQA

# Load environment variables
load_dotenv()


# Uses a highly optimized model compatible with any sentence-transformers version
instructor_embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
# Changed from llama3 to llama3.2 for a 3x speed boost
llm = Ollama(model="llama3.2", temperature=0.1)
vectordb_file_path = "faiss_index"

def create_vector_db():
    """Reads dataset.csv and compiles it into local FAISS vector index files."""
    loader = CSVLoader(file_path="dataset/dataset.csv", source_column="prompt")
    data = loader.load()
    vectordb = FAISS.from_documents(data, instructor_embeddings)
    vectordb.save_local(vectordb_file_path)

def get_qa_chain():
    """Loads local FAISS files and returns the sentiment-aware retrieval pipeline."""
    vectordb = FAISS.load_local(
        vectordb_file_path, 
        instructor_embeddings, 
        allow_dangerous_deserialization=True
    )
    retriever = vectordb.as_retriever(score_threshold=0.7)

    prompt_template = """Given the following context and a customer question, first analyze the underlying sentiment.
    
    You must format your response exactly like this:
    [SENTIMENT DETECTED]: (Positive, Negative, or Neutral)
    [EMOTION CHARACTERIZATION]: (Brief description of tone, e.g., Frustrated, Grateful, Calm, Enquiring)
    [BOT ANSWER]: (Provide the actual answer derived strictly from the context. If the user sentiment is Negative, adapt with an empathetic apology first. If Positive, match their enthusiasm.)

    CONTEXT: {context}
    QUESTION: {question}
    """

    PROMPT = PromptTemplate(
        template=prompt_template, input_variables=["context", "question"]
    )

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        input_key="query",
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )
    return chain