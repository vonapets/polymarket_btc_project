# Installation Guide for BTC Data Collection

## Quick Install (Minimal Dependencies)

If you only want to run the BTC data collection script, install these minimal dependencies:

```bash
pip3 install pandas numpy requests
```

## Full Project Install

For all project features, install all dependencies:

```bash
pip3 install -r requirements.txt
```

## Verify Installation

After installing, verify that the required packages are available:

```bash
python3 -c "import pandas, numpy, requests; print('✓ All dependencies installed successfully')"
```

## Python Version

This project requires Python 3.8 or higher. Check your version:

```bash
python3 --version
```

## Virtual Environment (Recommended)

It's recommended to use a virtual environment to avoid conflicts with system packages:

```bash
# Create virtual environment
python3 -m venv venv

# Activate (macOS/Linux)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Troubleshooting

### Issue: `pip3: command not found`

**Solution**: Install pip3
```bash
# macOS (using Homebrew)
brew install python3

# Ubuntu/Debian
sudo apt-get install python3-pip

# Windows
# Download from https://www.python.org/downloads/
```

### Issue: `Permission denied` when installing packages

**Solution**: Use `--user` flag
```bash
pip3 install --user pandas numpy requests
```

Or use a virtual environment (recommended).

### Issue: `ModuleNotFoundError` after installation

**Solution**: Ensure you're using the same Python that pip installed to
```bash
# Check which python3 is being used
which python3

# Check where packages are installed
pip3 show pandas
```

## Next Steps

After installation, run the BTC data collection:

```bash
./collect_btc_complete.sh
```

Or directly:

```bash
python3 src/data_collection/binance_btc_complete.py
```
