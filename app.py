"""
app.py
Main Flask application. Run with: python app.py
"""
from flask import Flask, render_template, request, jsonify
from detector import detect_with_model
from scraper import scrape_text

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()
    input_type = data.get("type", "text")

    # Get the text (either directly or by scraping)
    if input_type == "url":
        url = data.get("content", "").strip()
        text = scrape_text(url)
        if text.startswith("ERROR"):
            return jsonify({"error": text})
    else:
        text = data.get("content", "").strip()

    if not text or len(text) < 20:
        return jsonify({"error": "Please provide at least 20 characters of text."})

    result = {
        "scraped_text": text[:500] + "..." if len(text) > 500 else text,
        "model_result": detect_with_model(text),
    }

    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, port=5000)