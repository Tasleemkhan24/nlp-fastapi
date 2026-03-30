
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline, AutoModelForSeq2SeqLM, AutoTokenizer

app = FastAPI(title="NLP Pipelines API")

# Request schema
class TextRequest(BaseModel):
    text: str
    max_length: int = 50

# Load models
sentiment_model = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
text_generator = pipeline("text-generation", model="gpt2")
tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-fr")
translation_model = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-en-fr")

# Endpoints
@app.post("/sentiment")
def analyze_sentiment(req: TextRequest):
    result = sentiment_model(req.text)[0]
    return {"label": result['label'], "score": result['score']}

@app.post("/generate")
def generate_text(req: TextRequest):
    output = text_generator(req.text, max_length=req.max_length, num_return_sequences=1)[0]
    return {"generated_text": output['generated_text']}

@app.post("/translate")
def translate_en_to_fr(req: TextRequest):
    inputs = tokenizer(req.text, return_tensors="pt")
    outputs = translation_model.generate(**inputs)
    translation = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return {"french_translation": translation}
