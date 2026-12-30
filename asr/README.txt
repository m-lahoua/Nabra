DARIJA SPEECH RECOGNITION | Windows 10/11, NVIDIA, Python 3.11 x64
Use Command Prompt (cmd.exe). No Colab, notebooks or separate CUDA toolkit required.

1. Install Python 3.11.9 x64 from python.org with the Windows launcher and a current NVIDIA driver. Plug in the laptop. Allow around 20 GB free for installation, data caches and exports.
2. Extract the ZIP. Open the folder containing setup.cmd, click Explorer's address bar, type cmd and press Enter. Run these commands separately.
   nvidia-smi
   py -3.11 --version
   setup.cmd
   .venv\Scripts\activate.bat
Setup downloads several GB. Check for the GPU name and Setup successful. In a new terminal only repeat the activation command. If CUDA fails, update the NVIDIA driver, reboot and rerun setup.cmd.

3A. Already trained? Download whisper-small-darija.zip from Drive and extract it. Locate the folder with model.safetensors and config.json. The complete processor files must be there too. Run with your actual path.
   python app.py --model "C:\Models\whisper-small-darija"
Skip training. A notebook alone contains no weights.

3B. Interrupted Colab LoRA run? Copy your own Darija-LoRA-v1 folder from Drive beside train.py. Check that Darija-LoRA-v1\checkpoints\checkpoint-100\READY exists (number varies). Include all checkpoints, especially the best, plus split.json. Keep the original backup. Only use trusted checkpoints from the same LoRA notebook. Local batch size differs, so resumed training may differ slightly. No marked checkpoint means a fresh run. Never mix different training runs.

3C. Training or resuming. Accept https://huggingface.co/datasets/atlasia/DODa-audio-dataset and create a read token with gated dataset access at https://huggingface.co/settings/tokens . Paste when prompted (hidden). Optionally run hf auth login once to store credentials on your personal PC.
   python train.py --check
   python train.py
The check downloads and scans data, runs a backward pass and evaluates four clips. It does not update weights. Training runs up to three epochs. Keep the laptop awake. Every 100 optimizer updates a checkpoint is saved. Run python train.py again after interruption. Wait for Verified ZIP before moving the model. If export was interrupted, move any partial model folder and exported.txt out of the run folder before resuming.
   python evaluate.py
Optional test set comparison requires the same dataset access. See scores.json for WER and CER. Lower is better.

4. Run after training
   python app.py
Allow browser microphone access. Speak, pause briefly, stop and copy the transcript. Ctrl+C stops the server. The link uses localhost only. If it fails to open, copy the URL printed in the terminal. Live text is provisional, with a delay. Restart recording if updates pause after five minutes. If audio is quiet, reduce SILENCE in app.py.
   python app.py --file "C:\Audio\test.wav"
For files up to 30 seconds. Add --model with your custom path if needed.

5. Backup. Copy the entire Darija-LoRA-v1 directory and scripts to a second drive. The ZIP contains only the merged inference folder. Keep checkpoints to resume, adapter for LoRA and scores for evaluation. Do not share tokens, local caches or gated data. If VRAM runs out, close games and other GPU apps and avoid running training and the microphone together.
