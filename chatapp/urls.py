from django.urls import path
from chatapp.new import Compliance_chatbot

urlpatterns = [
    path("Compliance_chatbot/", Compliance_chatbot, name="Compliance_chatbot"),
]
