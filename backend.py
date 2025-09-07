import os
import pickle
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
import torch

# -------------------------------
# Load PDFs from a folder
# -------------------------------
def load_documents(path="docs/"):
    docs = []
    for file in os.listdir(path):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(path, file))
            docs.extend(loader.load())
    return docs

# -------------------------------
# Build or load FAISS vectorstore
# -------------------------------
def build_vectorstore(docs, save_path="vectorstore.pkl"):
    # Load if already saved
    if os.path.exists(save_path):
        with open(save_path, "rb") as f:
            vectorstore = pickle.load(f)
        return vectorstore

    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = text_splitter.split_documents(docs)

    # HuggingFace embeddings (fast & free)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        cache_folder="./models"
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)

    # Save vectorstore for later
    with open(save_path, "wb") as f:
        pickle.dump(vectorstore, f)

    return vectorstore

# -------------------------------
# Build Retrieval QA chain
# -------------------------------
def build_qa_chain(vectorstore):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Use public Falcon 7B model
    model_id = "tiiuae/falcon-7b-instruct"

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",          # auto GPU/CPU placement
        torch_dtype=torch.float16,  # half precision to save VRAM
        low_cpu_mem_usage=True
    )

    # HuggingFace pipeline for text generation
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        temperature=0.2,
        top_p=0.9,
    )

    # Wrap the pipeline for LangChain
    llm = HuggingFacePipeline(pipeline=pipe)

    # Build RetrievalQA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        return_source_documents=True,
    )
    return qa_chain
