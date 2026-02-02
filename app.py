from flask import Flask, render_template, request
import pickle
import re

app = Flask(__name__)

# Load trained model and vectorizer
model = pickle.load(open("model/model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

# Text cleaning function (same as training)
def clean_text(text):
    text = str(text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.lower()
    return text

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        news_text = request.form['news']

        # Clean and vectorize input
        cleaned_text = clean_text(news_text)
        vectorized_text = vectorizer.transform([cleaned_text])

        # Prediction
        prediction = model.predict(vectorized_text)[0]

        # Probability (confidence)
        probabilities = model.predict_proba(vectorized_text)[0]
        confidence = round(max(probabilities) * 100, 2)

        # Result message
        if prediction == 1:
            result = f"REAL NEWS ✅ (Confidence: {confidence}%)"
        else:
            result = f"FAKE NEWS ❌ (Confidence: {confidence}%)"

        return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)
