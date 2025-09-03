#!/bin/bash
set -e

echo "🔧 Installing Xcode command line tools..."
xcode-select --install || true

echo "🍺 Installing Homebrew (if not already)..."
if ! command -v brew &> /dev/null; then
  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
  echo 'eval "$(/opt/homebrew/bin/brew shellenv)"' >> ~/.zprofile
  eval "$(/opt/homebrew/bin/brew shellenv)"
fi

echo "📦 Installing system dependencies..."
brew install poppler tesseract || true

echo "🐍 Setting up Python virtual environment..."
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel setuptools

echo "📚 Installing Python requirements..."
pip install -r requirements.txt

echo "✅ Checking PyTorch + MPS..."
python - <<'PY'
import torch
print("PyTorch:", torch.__version__)
print("MPS available:", torch.backends.mps.is_available())
PY

echo "🎉 Setup complete!"
