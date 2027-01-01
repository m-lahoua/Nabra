# fihrIA 1.7B microphone test

Use Python 3.11 on an NVIDIA GPU machine with about 8 GB free VRAM.
Run these commands inside the extracted folder.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python app.py

On Windows PowerShell use .\.venv\Scripts\Activate.ps1 instead of source.
If your driver needs a particular CUDA version, install matching PyTorch first
using https://pytorch.org/get-started/locally/ inside the environment.
Check with python -c "import torch; print(torch.cuda.is_available())".
The first run downloads about 3.82 GB of weights plus tokenizer files.

Open http://127.0.0.1:7860 in Chrome or Edge, click Start microphone and allow access.
Use Stop and transcribe after your last word. The app keeps audio in memory
and sends it to the local Python server. Starting again clears the prior text.
Copy the final transcript before starting another take.

The browser captures 16 kHz mono audio. A rolling 10-second draft is requested
every 1.8 seconds when the previous preview has finished. The final pass
decodes the whole take, splitting at low energy after 18–25 seconds when
more than 26 seconds remain. Continuous speech can still split mid-word.
Take a short pause between sentences. Use a quiet room and avoid mic clipping.
The near-silence filter is not a speech detector. Background sounds can yield
spurious text. Five minutes per recording. GPU speed determines actual latency.

Model and generation settings follow https://huggingface.co/fihriaLab/fihrIA-ASR-1.7B
with automatic language recognition, greedy decoding and tokenizer EOS.
BF16 is used where supported, otherwise FP16.

## Optional DODa check

Accept access at https://huggingface.co/datasets/atlasia/DODa-audio-dataset
and stop app.py to free the GPU. In the same virtual environment run

    python -m pip install datasets==3.6.0 jiwer==4.0.0
    hf auth login
    python evaluate.py --count 50

This compares the first 50 training rows against darija_Arab_new, skipping
empty references. Lower error rates are better. Case, punctuation, repeated
spaces, tatweel and common Arabic vocalization marks are normalized.
Spelling and script differences still count. DODa has only a train split.
This is a diagnostic sample, not a held-out benchmark or fine-tuning step.
