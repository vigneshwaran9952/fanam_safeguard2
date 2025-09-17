import requests
import json
from django.views.decorators.csrf import csrf_exempt
from django.http import JsonResponse

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
OLLAMA_MODEL = "phi3"

@csrf_exempt
def Compliance_chatbot(request):
    if request.method != 'POST':
        return JsonResponse({"error": "Only POST requests allowed"}, status=405)

    try:
        body = json.loads(request.body.decode("utf-8"))
        country = body.get("country")
        sector = body.get("sector")
        question = body.get("question")

        if not all([country, sector, question]):
            return JsonResponse({"error": "country, sector, and question are required"}, status=400)

        # Build enhanced prompt with strict instructions to focus on selected country and sector
        prompt = (
            f"You are a compliance expert. Answer the following question with information "
            f"that is strictly relevant to the specified country and sector only.\n\n"
            f"Country: {country}\n"
            f"Sector: {sector}\n"
            f"Question: {question}\n\n"
            f"Guidelines:\n"
            f"- Only provide information that applies specifically to the country and sector mentioned.\n"
            f"- Do not include general or unrelated global regulations.\n"
            f"- If no country-specific or sector-specific information is available, clearly state that.\n\n"
            f"Answer:"
        )

        data = {
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False
        }

        try:
            res = requests.post(OLLAMA_URL, json=data, timeout=180)  # extended timeout
            res.raise_for_status()
            ollama_response = res.json().get("response", "").strip()
        except requests.exceptions.ConnectTimeout:
            return JsonResponse({"error": "Ollama server timed out. Try increasing timeout or check model performance."}, status=504)
        except requests.exceptions.ConnectionError:
            return JsonResponse({"error": "Cannot connect to Ollama. Make sure 'ollama serve' is running."}, status=502)
        except requests.exceptions.ReadTimeout:
            return JsonResponse({"error": "Ollama response took too long. Increase timeout."}, status=504)

        if not ollama_response:
            return JsonResponse({"error": "No response from Ollama."}, status=500)

        return JsonResponse({"response": ollama_response})

    except json.JSONDecodeError:
        return JsonResponse({"error": "Invalid JSON payload"}, status=400)
    except Exception as e:
        return JsonResponse({"error": str(e)}, status=500)
