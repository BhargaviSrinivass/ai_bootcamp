# test_custom_audio.py
import torch
import librosa
import numpy as np
from pathlib import Path
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import re
import json

class CustomAudioTester:
    def __init__(self, model_path):
        """Initialize with fine-tuned model"""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        print(f"🔄 Loading model from {model_path}...")
        self.processor = WhisperProcessor.from_pretrained(model_path)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        print(f"✅ Model loaded on {self.device}")
        
        self.forced_decoder_ids = self.processor.get_decoder_prompt_ids(language="en", task="transcribe")
    
    def transcribe_audio(self, audio_path):
        """Transcribe a single audio file"""
        try:
            audio, _ = librosa.load(audio_path, sr=16000)
            
            # Normalize audio
            if np.max(np.abs(audio)) > 0:
                audio = audio / (np.max(np.abs(audio)) + 1e-8)
            
            # Process with Whisper
            inputs = self.processor(audio, sampling_rate=16000, return_tensors="pt")
            input_features = inputs.input_features.to(self.device)
            
            with torch.no_grad():
                predicted_ids = self.model.generate(
                    input_features,
                    forced_decoder_ids=self.forced_decoder_ids,
                    max_length=448
                )
                predicted_text = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
            
            return predicted_text.strip()
        except Exception as e:
            print(f"❌ Error processing {audio_path}: {e}")
            return None
    
    def clean_text(self, text):
        """Normalize text for comparison"""
        text = text.upper()
        text = re.sub(r'[^\w\s]', '', text)
        return text.strip()
    
    def calculate_accuracy(self, predicted, reference):
        """Calculate word-level and character-level accuracy"""
        pred_clean = self.clean_text(predicted)
        ref_clean = self.clean_text(reference)
        
        # Word-level accuracy
        pred_words = pred_clean.split()
        ref_words = ref_clean.split()
        
        correct_words = 0
        if len(ref_words) > 0:
            for i, ref_word in enumerate(ref_words):
                if i < len(pred_words) and pred_words[i] == ref_word:
                    correct_words += 1
            word_accuracy = (correct_words / len(ref_words)) * 100
        else:
            word_accuracy = 0
        
        # Character-level accuracy
        pred_chars = list(pred_clean.replace(" ", ""))
        ref_chars = list(ref_clean.replace(" ", ""))
        
        correct_chars = 0
        if len(ref_chars) > 0:
            for i, ref_char in enumerate(ref_chars):
                if i < len(pred_chars) and pred_chars[i] == ref_char:
                    correct_chars += 1
            char_accuracy = (correct_chars / len(ref_chars)) * 100
        else:
            char_accuracy = 0
        
        return {
            'word_accuracy': word_accuracy,
            'char_accuracy': char_accuracy,
            'correct_words': correct_words,
            'total_words': len(ref_words),
            'wrong_words': len(ref_words) - correct_words,
            'pred_words': pred_words,
            'ref_words': ref_words
        }
    
    def test_single_file(self, audio_path, expected_text):
        """Test a single audio file"""
        print(f"\n{'='*80}")
        print(f"🎵 Testing: {Path(audio_path).name}")
        print(f"{'='*80}")
        
        # Transcribe
        predicted_text = self.transcribe_audio(audio_path)
        
        if predicted_text is None:
            return None
        
        # Calculate accuracy
        metrics = self.calculate_accuracy(predicted_text, expected_text)
        
        # Print results
        print(f"\n📝 Expected Text:")
        print(f"   {expected_text}")
        print(f"\n🤖 Predicted Text:")
        print(f"   {predicted_text}")
        print(f"\n📊 Accuracy Metrics:")
        print(f"   Word Accuracy:      {metrics['word_accuracy']:.2f}%")
        print(f"   Character Accuracy: {metrics['char_accuracy']:.2f}%")
        print(f"   Correct Words:      {metrics['correct_words']}/{metrics['total_words']}")
        print(f"   Wrong Words:        {metrics['wrong_words']}")
        
        # Show word-by-word comparison
        print(f"\n🔍 Word-by-Word Comparison:")
        for i, ref_word in enumerate(metrics['ref_words']):
            if i < len(metrics['pred_words']):
                pred_word = metrics['pred_words'][i]
                if pred_word == ref_word:
                    print(f"   ✅ '{ref_word}' = '{pred_word}'")
                else:
                    print(f"   ❌ '{ref_word}' ≠ '{pred_word}'")
            else:
                print(f"   ❌ '{ref_word}' = [MISSING]")
        
        # Extra words
        if len(metrics['pred_words']) > len(metrics['ref_words']):
            print(f"\n   ⚠️  Extra words predicted: {metrics['pred_words'][len(metrics['ref_words']):]}")
        
        return {
            'audio_file': Path(audio_path).name,
            'expected': expected_text,
            'predicted': predicted_text,
            'metrics': metrics
        }
    
    def test_multiple_files(self, test_data):
        """
        Test multiple audio files
        test_data format: [
            {"audio": "path/to/file1.wav", "text": "expected text"},
            {"audio": "path/to/file2.wav", "text": "expected text"},
        ]
        """
        results = []
        
        print(f"\n🎯 Testing {len(test_data)} audio files...")
        
        for i, item in enumerate(test_data, 1):
            print(f"\n{'#'*80}")
            print(f"Test {i}/{len(test_data)}")
            print(f"{'#'*80}")
            
            result = self.test_single_file(item['audio'], item['text'])
            if result:
                results.append(result)
        
        # Overall summary
        if results:
            self.print_summary(results)
        
        return results
    
    def print_summary(self, results):
        """Print overall summary of all tests"""
        print(f"\n{'='*80}")
        print(f"📊 OVERALL SUMMARY")
        print(f"{'='*80}")
        
        total_files = len(results)
        avg_word_acc = np.mean([r['metrics']['word_accuracy'] for r in results])
        avg_char_acc = np.mean([r['metrics']['char_accuracy'] for r in results])
        
        total_words = sum(r['metrics']['total_words'] for r in results)
        total_correct = sum(r['metrics']['correct_words'] for r in results)
        total_wrong = sum(r['metrics']['wrong_words'] for r in results)
        
        print(f"\n📈 Overall Statistics:")
        print(f"   Total Files Tested:     {total_files}")
        print(f"   Average Word Accuracy:  {avg_word_acc:.2f}%")
        print(f"   Average Char Accuracy:  {avg_char_acc:.2f}%")
        print(f"   Total Words:            {total_words}")
        print(f"   Correct Words:          {total_correct}")
        print(f"   Wrong Words:            {total_wrong}")
        
        # Best and worst
        best = max(results, key=lambda x: x['metrics']['word_accuracy'])
        worst = min(results, key=lambda x: x['metrics']['word_accuracy'])
        
        print(f"\n🏆 Best Result:")
        print(f"   File: {best['audio_file']}")
        print(f"   Accuracy: {best['metrics']['word_accuracy']:.2f}%")
        
        print(f"\n❌ Worst Result:")
        print(f"   File: {worst['audio_file']}")
        print(f"   Accuracy: {worst['metrics']['word_accuracy']:.2f}%")
        
        # Files with perfect accuracy
        perfect = [r for r in results if r['metrics']['word_accuracy'] == 100]
        print(f"\n✨ Perfect Transcriptions: {len(perfect)}/{total_files}")
        
        print(f"\n{'='*80}")
    
    def load_from_json(self, json_path):
        """Load test data from JSON file"""
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data

# Main execution
if __name__ == "__main__":
    MODEL_PATH = "./finetuned_whisper"  # Your fine-tuned model
    
    print("🎯 CUSTOM AUDIO ACCURACY TESTER")
    print("="*80)
    
    # Check if model exists
    if not Path(MODEL_PATH).exists():
        print(f"❌ Model not found at {MODEL_PATH}")
        print("   Options:")
        print("   1. Use base model: change MODEL_PATH to 'openai/whisper-small.en'")
        print("   2. Run fine-tuning first to create finetuned_whisper")
        exit(1)
    
    # Initialize tester
    tester = CustomAudioTester(MODEL_PATH)
    
    print("\n" + "="*80)
    print("Choose testing mode:")
    print("   1. Test single audio file")
    print("   2. Test multiple audio files (from list)")
    print("   3. Load test data from JSON file")
    print("="*80)
    
    choice = input("\nEnter choice (1, 2, or 3): ").strip()
    
    if choice == "1":
        # Single file test
        audio_path = input("\nEnter audio file path (e.g., audio/test.wav): ").strip()
        expected_text = input("Enter expected text: ").strip()
        
        if Path(audio_path).exists():
            tester.test_single_file(audio_path, expected_text)
        else:
            print(f"❌ Audio file not found: {audio_path}")
    
    elif choice == "2":
        # Multiple files test
        print("\nEnter test data (type 'done' when finished):")
        test_data = []
        
        while True:
            audio_path = input(f"\nAudio file {len(test_data)+1} (or 'done'): ").strip()
            if audio_path.lower() == 'done':
                break
            
            if not Path(audio_path).exists():
                print(f"⚠️  File not found: {audio_path}")
                continue
            
            expected_text = input("Expected text: ").strip()
            test_data.append({"audio": audio_path, "text": expected_text})
        
        if test_data:
            tester.test_multiple_files(test_data)
        else:
            print("No test data provided!")
    
    elif choice == "3":
        # Load from JSON
        json_path = input("\nEnter JSON file path (e.g., test_data.json): ").strip()
        
        if Path(json_path).exists():
            test_data = tester.load_from_json(json_path)
            tester.test_multiple_files(test_data)
        else:
            print(f"❌ JSON file not found: {json_path}")
            print("\nCreate a JSON file like this:")
            print("""
[
    {"audio": "audio/file1.wav", "text": "hello world"},
    {"audio": "audio/file2.wav", "text": "this is a test"}
]
            """)
    
    else:
        print("Invalid choice!")
    
    print("\n✅ Testing complete!")