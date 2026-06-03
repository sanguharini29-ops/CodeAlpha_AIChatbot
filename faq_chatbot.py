import nltk
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt')

faq_questions = [
    "what is ai",
    "what is python",
    "what is machine learning",
    "what is chatbot"
]

faq_answers = [
    "AI stands for Artificial Intelligence.",
    "Python is a programming language.",
    "Machine Learning is a branch of AI.",
    "A chatbot is a software that interacts with users."
]

vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(faq_questions)

while True:
    user_input = input("You: ").lower()

    if user_input == "exit":
        print("Bot: Goodbye!")
        break

    tokens = word_tokenize(user_input)
    processed_text = " ".join(tokens)

    user_vector = vectorizer.transform([processed_text])

    similarity = cosine_similarity(user_vector, faq_vectors)

    best_match = similarity.argmax()

    print("Bot:", faq_answers[best_match])