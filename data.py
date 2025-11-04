# fine_tune_librispeech.py
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from torch.optim import AdamW
import librosa
import numpy as np
from tqdm import tqdm
import os
from pathlib import Path

class LibriSpeechDataset(Dataset):
    """Dataset for LibriSpeech data"""
    def __init__(self, librispeech_path, processor, split='train', max_samples=None):
        self.processor = processor
        self.data = []
        
        # LibriSpeech structure: LibriSpeech/split/speaker_id/chapter_id/*.flac
        split_path = Path(librispeech_path) / split
        
        print(f"🔍 Loading {split} data from {split_path}...")
        
        # Find all transcript files
        for trans_file in split_path.rglob("*.trans.txt"):
            speaker_id = trans_file.parent.parent.name
            chapter_id = trans_file.parent.name
            
            # Read transcripts
            with open(trans_file, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split(' ', 1)
                    if len(parts) == 2:
                        file_id, transcript = parts
                        audio_path = trans_file.parent / f"{file_id}.flac"
                        
                        if audio_path.exists():
                            self.data.append({
                                'audio_path': str(audio_path),
                                'transcript': transcript
                            })
                            
                            # Limit number of samples
                            if max_samples and len(self.data) >= max_samples:
                                print(f"✅ Loaded {len(self.data)} samples for {split} (limited)")
                                return
        
        print(f"✅ Loaded {len(self.data)} samples for {split}")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Load and preprocess audio
        audio, _ = librosa.load(item['audio_path'], sr=16000)
        
        # Normalize audio
        if np.max(np.abs(audio)) > 0:
            audio = audio / (np.max(np.abs(audio)) + 1e-8)
        
        # Limit audio length to 30 seconds (480000 samples at 16kHz)
        if len(audio) > 480000:
            audio = audio[:480000]
        
        # Process audio
        inputs = self.processor(audio, sampling_rate=16000, return_tensors="pt")
        input_features = inputs.input_features.squeeze(0)
        
        # Process transcription (labels)
        labels = self.processor.tokenizer(
            item['transcript'], 
            return_tensors="pt"
        ).input_ids.squeeze(0)
        
        return {
            "input_features": input_features,
            "labels": labels
        }

def collate_fn(batch):
    """Custom collate function to handle variable length sequences"""
    input_features = torch.stack([item["input_features"] for item in batch])
    
    # Pad labels to same length
    max_label_len = max([len(item["labels"]) for item in batch])
    labels = []
    for item in batch:
        label = item["labels"]
        padding = torch.full((max_label_len - len(label),), -100)  # -100 is ignore index
        labels.append(torch.cat([label, padding]))
    labels = torch.stack(labels)
    
    return {
        "input_features": input_features,
        "labels": labels
    }

def freeze_encoder_and_decoder(model):
    """Freeze all layers except the last decoder layer"""
    # Freeze encoder completely
    for param in model.model.encoder.parameters():
        param.requires_grad = False
    
    # Freeze all decoder layers except the last one
    for i, layer in enumerate(model.model.decoder.layers):
        if i < len(model.model.decoder.layers) - 1:
            for param in layer.parameters():
                param.requires_grad = False
    
    # Keep the last decoder layer trainable
    for param in model.model.decoder.layers[-1].parameters():
        param.requires_grad = True
    
    # Keep projection head trainable
    for param in model.proj_out.parameters():
        param.requires_grad = True
    
    print("✅ Frozen all layers except last decoder layer and projection head")
    
    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"📊 Trainable parameters: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")

def train_model(model, processor, train_loader, val_loader, num_epochs=3, learning_rate=5e-5, save_dir="./finetuned_whisper"):
    """Fine-tune the model"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # Freeze layers
    freeze_encoder_and_decoder(model)
    
    # Optimizer - only for trainable parameters
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate)
    
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        
        for batch_idx, batch in enumerate(train_bar):
            input_features = batch["input_features"].to(device)
            labels = batch["labels"].to(device)
            
            # Forward pass
            outputs = model(input_features=input_features, labels=labels)
            loss = outputs.loss
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            train_bar.set_postfix({"loss": f"{loss.item():.4f}"})
            
            # Clear cache periodically
            if batch_idx % 50 == 0:
                torch.cuda.empty_cache()
        
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0
        val_bar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]")
        
        with torch.no_grad():
            for batch in val_bar:
                input_features = batch["input_features"].to(device)
                labels = batch["labels"].to(device)
                
                outputs = model(input_features=input_features, labels=labels)
                loss = outputs.loss
                
                val_loss += loss.item()
                val_bar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"\n📊 Epoch {epoch+1} Summary:")
        print(f"   Train Loss: {avg_train_loss:.4f}")
        print(f"   Val Loss: {avg_val_loss:.4f}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            os.makedirs(save_dir, exist_ok=True)
            model.save_pretrained(save_dir)
            processor.save_pretrained(save_dir)
            print(f"✅ Saved best model to {save_dir} (val_loss: {avg_val_loss:.4f})")
        
        # Clear cache after epoch
        torch.cuda.empty_cache()
    
    return model

# Main execution
if __name__ == "__main__":
    # Configuration
    LIBRISPEECH_PATH = "data/LibriSpeech"  # Your LibriSpeech folder path
    MAX_TRAIN_SAMPLES = 30  # Only use 30 samples for training
    MAX_VAL_SAMPLES = 10    # Only use 10 samples for validation
    BATCH_SIZE = 4  # Smaller batch for quick training
    NUM_EPOCHS = 5  # More epochs since we have less data
    LEARNING_RATE = 5e-5
    SAVE_DIR = "./finetuned_whisper"
    
    # Detect available splits in your LibriSpeech folder
    librispeech_root = Path(LIBRISPEECH_PATH)
    available_splits = [d.name for d in librispeech_root.iterdir() if d.is_dir()]
    
    print(f"📂 Found LibriSpeech splits: {available_splits}")
    
    # Choose splits for training and validation
    # Common LibriSpeech splits: train-clean-100, dev-clean, test-clean
    TRAIN_SPLIT = "train-clean-100" if "train-clean-100" in available_splits else available_splits[0]
    VAL_SPLIT = "dev-clean" if "dev-clean" in available_splits else available_splits[-1]
    
    print(f"📚 Using '{TRAIN_SPLIT}' for training")
    print(f"📚 Using '{VAL_SPLIT}' for validation")
    
    # Load model and processor
    print("\n🔄 Loading Whisper model...")
    processor = WhisperProcessor.from_pretrained("openai/whisper-small.en")
    model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small.en")
    print("✅ Model loaded!")
    
    # Create datasets
    print("\n📊 Creating datasets...")
    train_dataset = LibriSpeechDataset(LIBRISPEECH_PATH, processor, split=TRAIN_SPLIT, max_samples=MAX_TRAIN_SAMPLES)
    val_dataset = LibriSpeechDataset(LIBRISPEECH_PATH, processor, split=VAL_SPLIT, max_samples=MAX_VAL_SAMPLES)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=True
    )
    
    print(f"\n📦 Training batches: {len(train_loader)}")
    print(f"📦 Validation batches: {len(val_loader)}")
    
    # Train
    print("\n🚀 Starting fine-tuning...")
    print(f"⚙️  Batch size: {BATCH_SIZE}")
    print(f"⚙️  Epochs: {NUM_EPOCHS}")
    print(f"⚙️  Learning rate: {LEARNING_RATE}")
    print(f"⚙️  Save directory: {SAVE_DIR}")
    
    finetuned_model = train_model(
        model, 
        processor, 
        train_loader, 
        val_loader,
        num_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        save_dir=SAVE_DIR
    )
    
    print("\n" + "="*50)
    print("✅ Fine-tuning complete!")
    print(f"📁 Model saved to {SAVE_DIR}")
    print(f"🎯 You can now use this model in your Flask app!")
    print("="*50)