from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

app = Flask(__name__)

# Knowledge Base
documents = [
    "Diabetes is a disease where blood sugar levels are high.",
    "Symptoms of flu include fever, cough, and body pain.",
    "Regular exercise helps maintain good health.",
    "A balanced diet includes proteins, vitamins, and minerals.",
    "Hypertension is a condition where blood pressure is high."
]

# Create TF-IDF embeddings
vectorizer = TfidfVectorizer()
doc_vectors = vectorizer.fit_transform(documents)

# Retrieval function
def retrieve_docs(query, k=2):
    query_vec = vectorizer.transform([query])
    similarity = cosine_similarity(query_vec, doc_vectors)

    top_indices = np.argsort(similarity[0])[-k:]
    results = [documents[i] for i in top_indices]

    return results


# RAG Chatbot function
def chatbot_response(question):

    context_docs = retrieve_docs(question)

    context = " ".join(context_docs)

    answer = f"Based on medical knowledge: {context}"

    return answer


@app.route("/")
def home():
    return render_template("index1.html")


@app.route("/chat", methods=["POST"])
def chat():

    user_message = request.json["message"]

    reply = chatbot_response(user_message)

    return jsonify({"response": reply})


if __name__ == "__main__":
    app.run(debug=True)


