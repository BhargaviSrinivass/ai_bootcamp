from flask import Flask, request, jsonify
from flask_cors import CORS  # Add this import
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import torch
import librosa
import os
import numpy as np

app = Flask(__name__)
# Enable CORS for all routes
CORS(app)  # Add this line

# ==========================================
# Load fine-tuned Whisper model
# ==========================================
MODEL_DIR = "./finetuned_whisper"  # Path to your saved model
print("🔄 Loading fine-tuned Whisper model...")
processor = WhisperProcessor.from_pretrained(MODEL_DIR)
model = WhisperForConditionalGeneration.from_pretrained(MODEL_DIR)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()
print("✅ Model loaded successfully!")

# ==========================================
# Route: Health Check
# ==========================================
@app.route("/health")
def health_check():
    return jsonify({
        "status": "healthy", 
        "message": "Whisper Fine-Tuned Model API is running",
        "model_loaded": True
    })

# ==========================================
# Route: Home
# ==========================================
@app.route("/")
def home():
    return jsonify({"message": "🎧 Whisper Fine-Tuned Model is Running!"})

# ==========================================
# Route: Transcribe Audio
# ==========================================
@app.route("/transcribe", methods=["POST"])
def transcribe_audio():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided!"}), 400

    file = request.files["audio"]
    filename = file.filename
    filepath = os.path.join("uploads", filename)
    os.makedirs("uploads", exist_ok=True)
    file.save(filepath)

    # Load and preprocess audio
    try:
        speech_array, _ = librosa.load(filepath, sr=16000)
    except Exception as e:
        return jsonify({"error": f"Failed to load audio: {str(e)}"}), 400

    inputs = processor(speech_array, sampling_rate=16000, return_tensors="pt").to(device)

    # Generate transcription
    with torch.no_grad():
        predicted_ids = model.generate(inputs.input_features)
        transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

    # Cleanup file (optional)
    os.remove(filepath)

    return jsonify({"transcription": transcription})

# ==========================================
# Route: Analyze Audio (for speech scoring)
# ==========================================
@app.route("/analyze", methods=["POST"])
def analyze_audio():
    if "audio_file" not in request.files:
        return jsonify({"error": "No audio file provided!"}), 400
    
    expected_text = request.form.get("expected_text", "")
    
    file = request.files["audio_file"]
    filename = file.filename
    filepath = os.path.join("uploads", filename)
    os.makedirs("uploads", exist_ok=True)
    file.save(filepath)

    try:
        # Load and preprocess audio
        speech_array, _ = librosa.load(filepath, sr=16000)
        
        # Normalize audio
        if np.max(np.abs(speech_array)) > 0:
            speech_array = speech_array / (np.max(np.abs(speech_array)) + 1e-8)
        
        # Process audio
        inputs = processor(speech_array, sampling_rate=16000, return_tensors="pt").to(device)

        # Generate transcription
        with torch.no_grad():
            predicted_ids = model.generate(inputs.input_features)
            predicted_text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

        # Simple word comparison for scoring
        expected_words = expected_text.lower().split()
        predicted_words = predicted_text.lower().split()
        
        # Find correct and wrong words
        correct_words = []
        wrong_words = []
        
        for word in expected_words:
            if word in predicted_words:
                correct_words.append(word)
            else:
                wrong_words.append(word)

        total_words = len(expected_words)
        correct_count = len(correct_words)
        accuracy_percent = round((correct_count / total_words) * 100) if total_words > 0 else 0

        # Cleanup file
        os.remove(filepath)

        return jsonify({
            "word_lists": {
                "correct_words": correct_words,
                "wrong_words": wrong_words
            },
            "accuracy_percent": accuracy_percent,
            "total_words": total_words,
            "correct_count": correct_count,
            "wrong_count": len(wrong_words),
            "predicted_text": predicted_text,
            "expected_text": expected_text
        })

    except Exception as e:
        # Cleanup file in case of error
        if os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({"error": f"Analysis failed: {str(e)}"}), 500

# ==========================================
# Run Server
# ==========================================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)