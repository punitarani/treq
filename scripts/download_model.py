#!/usr/bin/env python3
"""Download sentence transformer model for local storage.

Downloads the all-MiniLM-L6-v2 model from HuggingFace Hub
and saves it locally to avoid network requests during runtime.
"""

from pathlib import Path
from transformers import AutoTokenizer, AutoModel

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent
MODELS_DIR = PROJECT_DIR / "treq" / "models"
LOCAL_MODEL_DIR = MODELS_DIR / "all-MiniLM-L6-v2"


def download_model():
    """Download and save the sentence transformer model locally."""
    print("🔄 Downloading sentence transformer model...")
    print(f"📁 Model will be saved to: {LOCAL_MODEL_DIR}")

    LOCAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    try:
        print("📥 Downloading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        tokenizer.save_pretrained(LOCAL_MODEL_DIR)

        print("📥 Downloading model...")
        model = AutoModel.from_pretrained(MODEL_NAME)
        model.save_pretrained(LOCAL_MODEL_DIR)

        print("✅ Model downloaded successfully!")
        print(f"📊 Model files saved to: {LOCAL_MODEL_DIR}")

        files = list(LOCAL_MODEL_DIR.iterdir())
        print(f"📄 Downloaded {len(files)} files:")
        for file in sorted(files):
            size_mb = file.stat().st_size / (1024 * 1024)
            print(f"   • {file.name} ({size_mb:.1f} MB)")

    except Exception as e:
        print(f"❌ Error downloading model: {e}")
        return False

    return True


def verify_model():
    """Verify that the downloaded model can be loaded correctly."""
    print("\n🔍 Verifying downloaded model...")

    try:
        tokenizer = AutoTokenizer.from_pretrained(str(LOCAL_MODEL_DIR))
        print("✅ Tokenizer loads correctly")

        model = AutoModel.from_pretrained(str(LOCAL_MODEL_DIR))
        print("✅ Model loads correctly")

        test_text = "This is a test sentence."
        tokens = tokenizer(test_text, return_tensors="pt")
        print("✅ Tokenization works correctly")

        import torch

        with torch.no_grad():
            outputs = model(**tokens)
        print("✅ Model inference works correctly")
        print(f"🎯 Output shape: {outputs.last_hidden_state.shape}")

        return True

    except Exception as e:
        print(f"❌ Error verifying model: {e}")
        return False


def main():
    """Main function to download and verify the model."""
    print("🤖 TReQ Model Downloader")
    print("=" * 50)

    if LOCAL_MODEL_DIR.exists() and any(LOCAL_MODEL_DIR.iterdir()):
        print(f"📁 Model directory already exists: {LOCAL_MODEL_DIR}")
        print("🔄 Re-downloading to ensure latest version...")

        import shutil

        shutil.rmtree(LOCAL_MODEL_DIR)

    success = download_model()
    if not success:
        print("❌ Model download failed")
        return 1

    success = verify_model()
    if not success:
        print("❌ Model verification failed")
        return 1

    print("\n🎉 Model download and verification completed successfully!")
    print("💡 You can now run TReQ without network requests to HuggingFace Hub")

    return 0


if __name__ == "__main__":
    exit(main())
