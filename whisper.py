# pronunciation_coach.py
from data_loader import load_librispeech_small
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import torch
import numpy as np
import re
from difflib import SequenceMatcher
import nltk
from g2p_en import G2p

print("🎯 PRE-TRAINED PRONUNCIATION COACH (NO TRAINING NEEDED)")

# 1. Load data for testing
dataset_path = r"C:\Users\Bhargavi Srinivas\Downloads\archive (1)\LibriSpeech\dev-clean"
dataset = load_librispeech_small(dataset_path, num_samples=10)

print(f"📊 Test Dataset: {len(dataset)} samples")

# 2. Load Whisper model (90%+ accuracy out-of-the-box)
processor = WhisperProcessor.from_pretrained("openai/whisper-small.en")
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small.en")

# Set language for English transcription
forced_decoder_ids = processor.get_decoder_prompt_ids(language="en", task="transcribe")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

print("✅ Whisper model loaded - ready for pronunciation assessment!")

def transcribe_audio(audio):
    """Transcribe audio to text using Whisper"""
    if isinstance(audio, list):
        audio = np.array(audio)
    
    # Normalize audio
    if len(audio) > 0 and np.max(np.abs(audio)) > 0:
        audio = audio / (np.max(np.abs(audio)) + 1e-8)
    
    # Process with Whisper
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    input_features = inputs.input_features.to(device)
    
    with torch.no_grad():
        # Generate transcription with forced English
        predicted_ids = model.generate(
            input_features, 
            forced_decoder_ids=forced_decoder_ids,
            max_length=448
        )
        predicted_text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    
    return predicted_text.upper()

def clean_text(text):
    """Clean and normalize text for comparison"""
    text = re.sub(r'[^\w\s]', '', text.upper())
    words = text.split()
    return [word for word in words if word]

def calculate_word_accuracy(expected_text, predicted_text):
    """Calculate word-level accuracy"""
    expected_words = clean_text(expected_text)
    predicted_words = clean_text(predicted_text)
    
    # Find matching words
    matches = 0
    mispronounced = []
    
    for i, expected_word in enumerate(expected_words):
        if i < len(predicted_words) and expected_word == predicted_words[i]:
            matches += 1
        else:
            mispronounced.append(expected_word)
    
    accuracy = matches / len(expected_words) if expected_words else 0
    return accuracy, mispronounced, expected_words, predicted_words

def advanced_pronunciation_analysis(expected_text, predicted_text):
    """Advanced analysis using phoneme comparison"""
    try:
        g2p = G2p()
        
        # Convert to phonemes
        expected_phonemes = g2p(expected_text.lower())
        predicted_phonemes = g2p(predicted_text.lower())
        
        # Clean phonemes (remove stress markers)
        expected_clean = [p[:-1] if p[-1].isdigit() else p for p in expected_phonemes if p != ' ']
        predicted_clean = [p[:-1] if p[-1].isdigit() else p for p in predicted_phonemes if p != ' ']
        
        # Calculate phoneme accuracy
        min_len = min(len(expected_clean), len(predicted_clean))
        phoneme_matches = sum(1 for i in range(min_len) if expected_clean[i] == predicted_clean[i])
        phoneme_accuracy = phoneme_matches / len(expected_clean) if expected_clean else 0
        
        return phoneme_accuracy, expected_clean, predicted_clean
    except:
        return 0, [], []

def assess_pronunciation(audio, expected_text):
    """Main function to assess pronunciation"""
    # Step 1: Transcribe audio
    predicted_text = transcribe_audio(audio)
    
    # Step 2: Calculate word accuracy
    word_accuracy, mispronounced_words, expected_words, predicted_words = calculate_word_accuracy(expected_text, predicted_text)
    
    # Step 3: Advanced phoneme analysis
    phoneme_accuracy, expected_phonemes, predicted_phonemes = advanced_pronunciation_analysis(expected_text, predicted_text)
    
    return {
        "expected_text": expected_text,
        "predicted_text": predicted_text,
        "word_accuracy": word_accuracy,
        "phoneme_accuracy": phoneme_accuracy,
        "mispronounced_words": mispronounced_words,
        "expected_words": expected_words,
        "predicted_words": predicted_words,
        "expected_phonemes": expected_phonemes,
        "predicted_phonemes": predicted_phonemes
    }

# TEST THE SYSTEM
print("\n" + "="*60)
print("🧪 PRONUNCIATION ASSESSMENT RESULTS")
print("="*60)

for i, example in enumerate(dataset):
    if "audio" in example and isinstance(example["audio"], dict):
        audio = example["audio"]["array"]
        expected_text = example["text"]
        
        print(f"\n📝 SAMPLE {i+1}")
        print(f"Expected: {expected_text}")
        
        result = assess_pronunciation(audio, expected_text)
        
        print(f"🗣️  Predicted: {result['predicted_text']}")
        print(f"📊 Word Accuracy: {result['word_accuracy']:.1%}")
        print(f"🎵 Phoneme Accuracy: {result['phoneme_accuracy']:.1%}")
        
        if result['mispronounced_words']:
            print(f"❌ Mispronounced: {', '.join(result['mispronounced_words'])}")
        else:
            print("✅ Perfect pronunciation!")
        
        # Show detailed comparison
        print(f"\n🔍 Word Comparison:")
        print(f"   Expected: {' '.join(result['expected_words'][:10])}{'...' if len(result['expected_words']) > 10 else ''}")
        print(f"   Predicted: {' '.join(result['predicted_words'][:10])}{'...' if len(result['predicted_words']) > 10 else ''}")
        
        if result['phoneme_accuracy'] > 0:
            print(f"\n🎵 Phoneme Comparison (first 20):")
            print(f"   Expected: {' '.join(result['expected_phonemes'][:20])}")
            print(f"   Predicted: {' '.join(result['predicted_phonemes'][:20])}")

# SUMMARY STATISTICS
print("\n" + "="*60)
print("📈 SUMMARY STATISTICS")
print("="*60)

word_accuracies = []
phoneme_accuracies = []

for example in dataset:
    if "audio" in example and isinstance(example["audio"], dict):
        audio = example["audio"]["array"]
        expected_text = example["text"]
        
        result = assess_pronunciation(audio, expected_text)
        word_accuracies.append(result['word_accuracy'])
        phoneme_accuracies.append(result['phoneme_accuracy'])

if word_accuracies:
    avg_word_accuracy = np.mean(word_accuracies)
    avg_phoneme_accuracy = np.mean(phoneme_accuracies)
    
    print(f"📊 Average Word Accuracy: {avg_word_accuracy:.1%}")
    print(f"🎵 Average Phoneme Accuracy: {avg_phoneme_accuracy:.1%}")
    print(f"✅ Samples with >90% accuracy: {sum(1 for acc in word_accuracies if acc >= 0.9)}/{len(word_accuracies)}")
    
    if avg_word_accuracy >= 0.9:
        print("🎉 EXCELLENT! 90%+ accuracy achieved with pre-trained model!")
    elif avg_word_accuracy >= 0.7:
        print("👍 GOOD! Model works well for pronunciation assessment!")
    else:
        print("💡 Model works but consider using whisper-medium.en for better accuracy")

print("\n💡 TIPS FOR BETTER ACCURACY:")
print("   - Use 'openai/whisper-medium.en' for even higher accuracy")
print("   - Ensure clear audio input")
print("   - Speak at normal pace and volume")
print("   - No training needed - model is ready for production!")