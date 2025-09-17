import os
import json
import pandas as pd
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from dotenv import load_dotenv
from deep_translator import GoogleTranslator

from langchain.schema import Document
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

FULL_CONTENT_JSON = "merged_content.json"
SUMMARY_FAISS_PATH = "chatapp/faiss_index_summary"
CONTENT_FAISS_PATH = "chatapp/faiss_index_content"
CACHE_FILE = "cache3.json"
LANGUAGE_CSV = "language_code.csv"

SIMILARITY_THRESHOLD = 0.85
MAX_CONTEXT_CHARS = 8000

ALLOWED_COUNTRIES = {"india", "china", "us", "uae"}
ALLOWED_SECTORS = {"banking", "finance", "healthcare", "environment"}



def clean_text(text: str) -> str:
    return ' '.join(text.split())

def get_language_code(language):
    if not os.path.exists(LANGUAGE_CSV):
        return None
    df = pd.read_csv(LANGUAGE_CSV)
    result = df[df["Language"].str.lower() == language.lower()]
    return result["Code"].values[0] if not result.empty else None

def find_similar_question(question_en, qa_cache):
    if not qa_cache:
        return None
    questions = list(qa_cache.keys())
    vect = TfidfVectorizer().fit(questions + [question_en])
    sims = cosine_similarity(vect.transform([question_en]), vect.transform(questions))[0]
    max_sim = sims.max()
    return questions[sims.argmax()] if max_sim >= SIMILARITY_THRESHOLD else None

def load_or_build_faiss(path, docs, embedding):
    if os.path.exists(path):
        return FAISS.load_local(path, embedding, allow_dangerous_deserialization=True)
    vectordb = FAISS.from_documents(docs, embedding)
    vectordb.save_local(path)
    return vectordb

qa_cache = {}
if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE, "r", encoding="utf-8") as f:
        qa_cache = json.load(f)

with open(FULL_CONTENT_JSON, "r", encoding="utf-8") as f:
    full_data = json.load(f)

embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


summary_docs = [
    Document(
        page_content=clean_text(item.get("summary", "")),
        metadata={
            "index": idx,
            "country": item.get("country", "").lower(),
            "sector": item.get("sector", "").lower()
        },
    )
    for idx, item in enumerate(full_data)
]

content_docs = [
    Document(
        page_content=clean_text(item.get("content", "")),
        metadata={
            "index": idx,
            "country": item.get("country", "").lower(),
            "sector": item.get("sector", "").lower()
        },
    )
    for idx, item in enumerate(full_data)
]

summary_vectordb = load_or_build_faiss(SUMMARY_FAISS_PATH, summary_docs, embedding)
content_vectordb = load_or_build_faiss(CONTENT_FAISS_PATH, content_docs, embedding)

prompt_template = """
Your task is to provide quick and accurate answers to users questions.
Use the provided tools to retrieve relevant documents and respond based on the retrieved information.


### How to Think:
1. **Understand the Question**  
     
   - Break down complex queries into simpler parts.  
   - Pay attention to the country and sector.

2. **Check Context**  
   - Read the provided context carefully.  
   - Extract only the information that matches the country, sector, and query.  
   - If context is missing → say clearly: *“No relevant information is available in the documents.”*

3. **Formulate Response**  
   - Be clear, professional, and easy to understand.  
   - Always answer in **bullet points** for clarity.  
    
   - Never add facts not found in the context.  
   - Keep tone formal.

### Output Format:
- **User Intent (1–2 lines)** – what the user is really asking.  
- **Answer (bullet points)** – clear and structured explanation.  
- **References** – official docs/policies mentioned in context.  
- **Note (if applicable)** – if data is missing or limited.

---

### Context:
{context}

### User Question:
{question}

Now follow the steps above and generate the response.
"""

prompt = PromptTemplate(input_variables=["context", "question", "country", "sector"], template=prompt_template)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash-lite",
    google_api_key=GOOGLE_API_KEY,
    temperature=0.3,
)

@csrf_exempt
def Compliance_chatbot(request):
    if request.method != "POST":
        return JsonResponse({"error": "Use POST method"}, status=405)

    try:
        data = json.loads(request.body.decode("utf-8"))

        question = data.get("question", "").strip()
        language = data.get("language", "").strip()
        country = data.get("country", "").strip().lower()
        sector = data.get("sector", "").strip().lower()

        if not question or not language or not country or not sector:
            return JsonResponse({"error": "Missing 'question', 'language', 'country' or 'sector'."}, status=400)

        if country not in ALLOWED_COUNTRIES:
            return JsonResponse({"error": f"Country '{country}' not supported. Supported: {', '.join(ALLOWED_COUNTRIES)}."}, status=400)

        if sector not in ALLOWED_SECTORS:
            return JsonResponse({"error": f"Sector '{sector}' not supported. Supported: {', '.join(ALLOWED_SECTORS)}."}, status=400)

        lang_code = get_language_code(language)
        if not lang_code:
            return JsonResponse({"error": "Language not supported."}, status=400)

      
        question_en = GoogleTranslator(source="auto", target="en").translate(question) if lang_code != "en" else question

        
        similar_q = find_similar_question(question_en.lower(), qa_cache)
        if similar_q:
            english_answer = qa_cache[similar_q]
        else:
            
            filtered_summary_docs = [doc for doc in summary_docs if doc.metadata["country"] == country and doc.metadata["sector"] == sector]

            if not filtered_summary_docs:
                return JsonResponse({"response": f"Sorry, no relevant data found for {country.upper()} - {sector.title()}."}, status=200)

            temp_summary_index = FAISS.from_documents(filtered_summary_docs, embedding)
            sum_docs = temp_summary_index.as_retriever(search_kwargs={"k": 5}).get_relevant_documents(question_en)

            if not sum_docs:
                return JsonResponse({"response": "Sorry, no relevant information found in summaries."}, status=200)

            idxs = [doc.metadata["index"] for doc in sum_docs]
            filtered_content_docs = [doc for doc in content_docs if doc.metadata["index"] in idxs and doc.metadata["country"] == country and doc.metadata["sector"] == sector]

            if not filtered_content_docs:
                return JsonResponse({"response": "Sorry, no relevant detailed content found for your query."}, status=200)

            temp_content_index = FAISS.from_documents(filtered_content_docs, embedding)
            content_docs_found = temp_content_index.as_retriever(search_kwargs={"k": 20}).get_relevant_documents(question_en)

            if content_docs_found:
                context = "\n\n".join(doc.page_content for doc in content_docs_found)
                full_prompt = prompt.format(context=context[:MAX_CONTEXT_CHARS], question=question_en, country=country.upper(), sector=sector.title())
                result = llm.invoke(full_prompt)
                english_answer = result.content
            else:
                english_answer = "Sorry, no detailed content found to answer your question."

            qa_cache[question_en.lower()] = english_answer
            with open(CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump(qa_cache, f, indent=4, ensure_ascii=False)

        
        final_answer = GoogleTranslator(source="en", target=lang_code).translate(english_answer) if lang_code != "en" else english_answer

        return JsonResponse({"response": final_answer}, status=200)

    except Exception as e:
        return JsonResponse({"error": str(e)}, status=500)
