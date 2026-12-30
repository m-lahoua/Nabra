import os
import re
import argparse
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import torch
import numpy as np
import librosa
import gradio as gr

from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    ROOT
    / "Darija-LoRA-v1"
    / "whisper-small-darija"
)

SAMPLE_RATE = 16000

# Microphone settings
SILENCE_THRESHOLD = 0.005
SILENCE_DURATION = 0.85
MAX_BUFFER_SECONDS = 15
MIN_AUDIO_SECONDS = 0.4
STREAM_INTERVAL = 1.5

# Generation settings
NUM_BEAMS = 3
REPETITION_PENALTY = 1.1
NO_REPEAT_NGRAM = 3
MAX_NEW_TOKENS = 224


# ============================================================
# 2. COMMAND LINE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Moroccan Darija Speech Recognition"
)

parser.add_argument(
    "--model",
    type=Path,
    default=MODEL_PATH
)

parser.add_argument(
    "--file",
    type=Path,
    default=None
)

args = parser.parse_args()

MODEL_PATH = args.model


# ============================================================
# 3. GPU DETECTION
# ============================================================

device = "cuda" if torch.cuda.is_available() else "cpu"

dtype = (
    torch.float16
    if device == "cuda"
    else torch.float32
)

print("=" * 60)
print("MOROCCAN DARIJA SPEECH RECOGNITION")
print("=" * 60)

if device == "cuda":

    print("GPU:", torch.cuda.get_device_name(0))

    vram = (
        torch.cuda.get_device_properties(0).total_memory
        / 1024**3
    )

    print(f"VRAM: {vram:.2f} GB")
    print("Precision: FP16")

else:

    print("GPU unavailable. Using CPU.")
    print("Precision: FP32")


# ============================================================
# 4. LOAD YOUR TRAINED MODEL
# ============================================================

if not MODEL_PATH.is_dir():

    raise FileNotFoundError(
        f"\nModel folder not found:\n{MODEL_PATH}"
    )

print("\nLoading trained model...")
print("Model path:", MODEL_PATH)

processor = WhisperProcessor.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
)

model = WhisperForConditionalGeneration.from_pretrained(
    str(MODEL_PATH),
    torch_dtype=dtype,
    local_files_only=True
)

model = model.to(device)

model.eval()

model.config.use_cache = True

model.generation_config.language = "arabic"
model.generation_config.task = "transcribe"
model.generation_config.forced_decoder_ids = None

print("Model loaded successfully!")
print("=" * 60)


# ============================================================
# 5. REMOVE EXCESSIVE REPETITIONS
# ============================================================

def remove_repetitions(text):

    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return ""

    words = text.split()

    result = []

    for word in words:

        # Reduce three or more consecutive identical words
        # while preserving normal double repetitions.

        if (
            len(result) >= 2
            and result[-1] == word
            and result[-2] == word
        ):
            continue

        result.append(word)

    return " ".join(result)


# ============================================================
# 6. AUDIO PREPROCESSING
# ============================================================

def prepare_audio(audio):

    if audio is None:
        return np.empty(0, dtype=np.float32)

    sr, waveform = audio

    waveform = np.asarray(waveform)

    if waveform.size == 0:
        return np.empty(0, dtype=np.float32)

    # Convert integer audio to float32.

    if np.issubdtype(waveform.dtype, np.integer):

        info = np.iinfo(waveform.dtype)

        if info.min == 0:

            midpoint = (info.max + 1) / 2

            waveform = (
                waveform.astype(np.float32) - midpoint
            ) / midpoint

        else:

            scale = float(info.max) + 1

            waveform = (
                waveform.astype(np.float32) / scale
            )

    else:

        waveform = waveform.astype(np.float32)

    # Convert stereo to mono.

    if waveform.ndim == 2:

        waveform = waveform.mean(axis=1)

    # Remove invalid values.

    waveform = np.nan_to_num(
        waveform,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    # Resample to 16 kHz.

    if sr != SAMPLE_RATE:

        waveform = librosa.resample(
            waveform,
            orig_sr=sr,
            target_sr=SAMPLE_RATE
        )

    waveform = np.clip(waveform, -1.0, 1.0)

    return waveform.astype(np.float32)


# ============================================================
# 7. IMPROVED WHISPER INFERENCE
# ============================================================

@torch.inference_mode()
def decode_phrase(samples, beams=NUM_BEAMS):

    if samples is None or len(samples) == 0:
        return ""

    duration = len(samples) / SAMPLE_RATE

    if duration < 0.15:
        return ""

    # Detect nearly silent audio.

    rms = np.sqrt(np.mean(samples ** 2))

    if rms < 0.0005:
        return ""

    # Extract Whisper audio features.

    batch = processor.feature_extractor(
        samples,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        return_attention_mask=True
    )

    input_features = batch.input_features.to(
        device=device,
        dtype=dtype
    )

    attention_mask = batch.attention_mask.to(device)

    # Restrict excessively long predictions on short audio.

    token_limit = min(
        MAX_NEW_TOKENS,
        max(24, int(duration * 12) + 12)
    )

    generation_settings = {

        "input_features": input_features,

        "attention_mask": attention_mask,

        "language": "arabic",

        "task": "transcribe",

        "num_beams": int(beams),

        "do_sample": False,

        "repetition_penalty": REPETITION_PENALTY,

        "no_repeat_ngram_size": NO_REPEAT_NGRAM,

        "max_new_tokens": token_limit,

        "use_cache": True,

        "return_timestamps": False,

    }

    if int(beams) > 1:

        generation_settings["early_stopping"] = True

    predicted_ids = model.generate(
        **generation_settings
    )

    transcription = processor.batch_decode(
        predicted_ids,
        skip_special_tokens=True
    )[0]

    transcription = remove_repetitions(
        transcription
    )

    return transcription.strip()


# ============================================================
# 8. STREAMING STATE
# ============================================================

def fresh_state():

    return {

        "audio": np.empty(
            0,
            dtype=np.float32
        ),

        "completed": [],

        "partial": "",

        "silence": 0,

        "speech_samples": 0,

        "preroll": np.empty(
            0,
            dtype=np.float32
        ),

    }


def display_text(state):

    pieces = state["completed"].copy()

    if state["partial"]:

        pieces.append(state["partial"])

    return " ".join(pieces).strip()


def finish_phrase(state, beams):

    if state["speech_samples"] >= int(
        SAMPLE_RATE * 0.15
    ):

        text = decode_phrase(
            state["audio"],
            beams
        )

        if text:

            state["completed"].append(text)

    state["audio"] = np.empty(
        0,
        dtype=np.float32
    )

    state["partial"] = ""

    state["silence"] = 0

    state["speech_samples"] = 0


# ============================================================
# 9. REAL-TIME MICROPHONE TRANSCRIPTION
# ============================================================

def live_transcribe(state, audio, beams, threshold):

    if state is None:

        state = fresh_state()

    if audio is None:

        return state, display_text(state)

    waveform = prepare_audio(audio)

    if waveform.size == 0:

        return state, display_text(state)

    threshold = float(threshold)

    frame_size = int(0.05 * SAMPLE_RATE)

    silence_limit = int(
        SILENCE_DURATION * SAMPLE_RATE
    )

    max_samples = int(
        MAX_BUFFER_SECONDS * SAMPLE_RATE
    )

    preroll_limit = int(
        0.25 * SAMPLE_RATE
    )

    changed = False

    # Process the incoming audio in 50 ms frames.

    for start in range(
        0,
        len(waveform),
        frame_size
    ):

        frame = waveform[
            start:start + frame_size
        ]

        if frame.size == 0:
            continue

        rms = np.sqrt(
            np.mean(frame ** 2)
        )

        is_speech = rms >= threshold

        # Retain a short amount of previous audio
        # to avoid cutting the beginning of words.

        if not is_speech and state["audio"].size == 0:

            state["preroll"] = np.concatenate(
                [state["preroll"], frame]
            )[-preroll_limit:]

            continue

        if is_speech:

            if (
                state["audio"].size == 0
                and state["preroll"].size > 0
            ):

                state["audio"] = state["preroll"]

                state["preroll"] = np.empty(
                    0,
                    dtype=np.float32
                )

            state["silence"] = 0

            state["speech_samples"] += len(frame)

        else:

            state["silence"] += len(frame)

        state["audio"] = np.concatenate(
            [state["audio"], frame]
        )

        changed = True

        # Finalize a phrase after a pause.

        if (
            state["silence"] >= silence_limit
            or len(state["audio"]) >= max_samples
        ):

            finish_phrase(state, beams)

            changed = False

    # Update the temporary transcription.

    if (
        changed
        and state["speech_samples"]
        >= MIN_AUDIO_SECONDS * SAMPLE_RATE
    ):

        state["partial"] = decode_phrase(
            state["audio"],
            beams
        )

    return state, display_text(state)


# ============================================================
# 10. STOP RECORDING
# ============================================================

def stop_recording(state, beams):

    if state is None:

        state = fresh_state()

    if state["audio"].size > 0:

        finish_phrase(state, beams)

    return state, display_text(state)


# ============================================================
# 11. RESET TRANSCRIPTION
# ============================================================

def clear_transcription():

    return fresh_state(), ""


# ============================================================
# 12. AUDIO FILE TRANSCRIPTION
# ============================================================

def transcribe_file(audio, beams):

    if audio is None:

        return "Please upload an audio file."

    waveform = prepare_audio(audio)

    if waveform.size == 0:

        return "Empty audio file."

    # Separate long recordings into 25-second chunks.

    chunk_size = 25 * SAMPLE_RATE

    results = []

    for start in range(
        0,
        len(waveform),
        chunk_size
    ):

        chunk = waveform[
            start:start + chunk_size
        ]

        text = decode_phrase(
            chunk,
            beams
        )

        if text:

            results.append(text)

    return " ".join(results).strip()


# ============================================================
# 13. COMMAND LINE FILE TESTING
# ============================================================

if args.file is not None:

    if not args.file.exists():

        raise FileNotFoundError(
            f"Audio file not found: {args.file}"
        )

    audio, sr = librosa.load(
        str(args.file),
        sr=SAMPLE_RATE,
        mono=True
    )

    result = transcribe_file(
        (sr, audio),
        NUM_BEAMS
    )

    print("\nTranscription:")
    print(result)

    raise SystemExit(0)


# ============================================================
# 14. GRADIO APPLICATION
# ============================================================

with gr.Blocks(
    title="Darija Speech Recognition",
    theme=gr.themes.Soft()
) as demo:

    gr.Markdown(
        """
        # 🇲🇦 Moroccan Darija Speech Recognition
        ### تحويل الكلام بالدارجة المغربية إلى نص

        Fine-tuned Whisper Small with LoRA
        """
    )

    gpu_name = (
        torch.cuda.get_device_name(0)
        if device == "cuda"
        else "CPU"
    )

    gr.Markdown(
        f"**Device:** {gpu_name}"
    )

    session = gr.State(None)

    with gr.Tab("🎤 Live Transcription"):

        gr.Markdown(
            """
            Start recording and speak naturally.

            Pause briefly between sentences.
            The transcription updates automatically.
            """
        )

        microphone = gr.Audio(
            sources=["microphone"],
            streaming=True,
            type="numpy",
            label="Microphone"
        )

        transcript = gr.Textbox(
            label="النص بالدارجة المغربية",
            lines=8,
            rtl=True,
            interactive=False,
            show_copy_button=True
        )

        with gr.Row():

            clear_button = gr.Button(
                "🗑️ Clear transcription"
            )

        with gr.Accordion(
            "⚙️ Recognition settings",
            open=False
        ):

            live_beams = gr.Slider(
                minimum=1,
                maximum=5,
                value=3,
                step=1,
                label="Beam search",
                info="1 = faster, 3 = balanced, 5 = wider search"
            )

            silence_slider = gr.Slider(
                minimum=0.001,
                maximum=0.030,
                value=SILENCE_THRESHOLD,
                step=0.001,
                label="Silence threshold",
                info="Lower for quiet voices, higher for noisy rooms"
            )

        event_settings = {

            "outputs": [
                session,
                transcript
            ],

            "concurrency_id": "speech",

            "concurrency_limit": 1

        }

        microphone.start_recording(
            fn=clear_transcription,
            **event_settings
        )

        microphone.stream(
            fn=live_transcribe,
            inputs=[
                session,
                microphone,
                live_beams,
                silence_slider
            ],
            stream_every=STREAM_INTERVAL,
            time_limit=300,
            **event_settings
        )

        microphone.stop_recording(
            fn=stop_recording,
            inputs=[
                session,
                live_beams
            ],
            **event_settings
        )

        clear_button.click(
            fn=clear_transcription,
            **event_settings
        )

    with gr.Tab("📁 Audio File"):

        gr.Markdown(
            """
            Upload an audio recording to test your model
            independently of microphone streaming.
            """
        )

        file_input = gr.Audio(
            sources=["upload"],
            type="numpy",
            label="Upload audio"
        )

        file_beams = gr.Slider(
            minimum=1,
            maximum=5,
            value=5,
            step=1,
            label="Beam search"
        )

        transcribe_button = gr.Button(
            "Transcribe audio",
            variant="primary"
        )

        file_output = gr.Textbox(
            label="نتيجة التحويل",
            lines=8,
            rtl=True,
            interactive=False,
            show_copy_button=True
        )

        transcribe_button.click(
            fn=transcribe_file,
            inputs=[
                file_input,
                file_beams
            ],
            outputs=file_output,
            concurrency_id="speech",
            concurrency_limit=1
        )

    gr.Markdown(
        """
        ---
        Moroccan Darija ASR • Whisper Small • LoRA
        """
    )


# ============================================================
# 15. LAUNCH APPLICATION
# ============================================================

if __name__ == "__main__":

    print("\nStarting application...")
    print("Open the local URL displayed below.")
    print("Press CTRL+C to stop.\n")

    demo.queue().launch(
        share=False,
        server_name="127.0.0.1",
        inbrowser=True
    )