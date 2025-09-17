from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
import os
import json
import numpy as np
import faiss

from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores.faiss import FAISS as FAISS_LC
from langchain.vectorstores.base import VectorStoreRetriever
from google.generativeai import GenerativeModel
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))

# Embedding model
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Constants
PDF_DIRECTORY = "./pdfs/"
INDEX_FILE = "faiss_index"
MAX_CONTEXT_CHARS = 16000


def cosine_similarity(vec1, vec2):
    vec1, vec2 = np.array(vec1), np.array(vec2)
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))


def load_documents_from_directory(directory):
    docs = []
    for filename in os.listdir(directory):
        if filename.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(directory, filename))
            docs.extend(loader.load())
    return docs


def build_vector_index(docs):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    split_docs = text_splitter.split_documents(docs)
    return FAISS_LC.from_documents(split_docs, embedding_model)


def load_indexes():
    if os.path.exists(INDEX_FILE):
        return FAISS_LC.load_local(INDEX_FILE, embedding_model)
    else:
        docs = load_documents_from_directory(PDF_DIRECTORY)
        db = build_vector_index(docs)
        db.save_local(INDEX_FILE)
        return db


def get_top_ranked_documents(query, retrieved_docs, top_k=5):
    query_vec = embedding_model.embed_query(query)

    seen_contents = set()
    ranked_docs = []

    for doc in retrieved_docs:
        if doc.page_content in seen_contents:
            continue
        seen_contents.add(doc.page_content)

        doc_vec = embedding_model.embed_query(doc.page_content)
        sim = cosine_similarity(query_vec, doc_vec)
        ranked_docs.append((doc, sim))

    ranked_docs = sorted(ranked_docs, key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in ranked_docs[:top_k]]


def trim_documents_to_context(docs, max_chars=MAX_CONTEXT_CHARS):
    context = ""
    for doc in docs:
        if len(context) + len(doc.page_content) + 2 > max_chars:
            break
        context += doc.page_content.strip() + "\n\n"
    return context


@csrf_exempt
def Compliance_chatbot(request):
    if request.method != "POST":
        return JsonResponse({"error": "Only POST method allowed"}, status=405)

    try:
        data = json.loads(request.body)
        user_query = data.get("query", "").strip()

        if not user_query:
            return JsonResponse({
                "query": "",
                "answer": "",
                "answer_found_in_context": False,
                "matched_contexts": []
            })

        db = load_indexes()

        retriever = db.as_retriever(search_type="mmr", search_kwargs={"k": 10})
        retrieved_docs = retriever.get_relevant_documents(user_query)
        ranked_docs = get_top_ranked_documents(user_query, retrieved_docs)

        context = trim_documents_to_context(ranked_docs)

        prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template="""
You are a compliance assistant specializing in banking regulations. 
Answer the question using ONLY the context provided.

Rules:
- Be concise and clear
- Use bullet points if multiple facts are relevant
- Do NOT guess or assume; if the answer is not found in the context, say: 
  "Answer is not available in the context."

Context:
{context}

Question:
{question}

Answer:
""")

        qa_chain = RetrievalQA.from_chain_type(
            llm=GenerativeModel(model_name="gemini-pro"),
            chain_type="stuff",
            retriever=VectorStoreRetriever(vectorstore=db),
            chain_type_kwargs={"prompt": prompt_template},
            return_source_documents=True
        )

        result = qa_chain({"query": user_query, "context": context})
        answer = result["result"].strip()

        answer_found = "not available in the context" not in answer.lower()

        return JsonResponse({
            "query": user_query,
            "answer": answer,
            "answer_found_in_context": answer_found,
            "matched_contexts": [doc.page_content for doc in ranked_docs]
        })

    except Exception as e:
        return JsonResponse({
            "error": str(e),
            "query": data.get("query", ""),
            "answer": "",
            "answer_found_in_context": False,
            "matched_contexts": []
        }, status=500)
