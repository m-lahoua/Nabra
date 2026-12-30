# Nabra ASR report

## Contribution

I built Nabra’s automatic speech recognition (ASR) component to transcribe Moroccan Darija into Arabic script. The Gradio app accepts microphone input and audio files. Fine-tuning improved recognition, but errors still change the meaning of some phrases, which can affect sentiment analysis.

## Model and data

I adapted Whisper Small on an RTX 4050 with 6 GB of memory. Low-rank adaptation (LoRA) let me train 0.49% of the model’s parameters while keeping the audio encoder frozen. I merged the adapters into the exported model so contributors can run it without retraining.

After filtering 22 clips from [DODa](https://huggingface.co/datasets/atlasia/DODa-audio-dataset), I used 11,449 recordings for training, 627 for validation and 645 for testing. I kept matching normalized transcripts in the same split. Speaker overlap remains possible.

## Test results

Both models used greedy decoding on the same 645 recordings. Lower error rates indicate closer agreement with the reference transcripts.

| Metric | Original Whisper Small | Nabra V1 | Relative reduction |
| --- | ---: | ---: | ---: |
| Word error rate | 121.45% | 83.99% | 30.84% |
| Character error rate | 66.16% | 37.86% | 42.78% |

V1 made fewer word errors on 289 clips, the same number on 269 and more on 87. Extra words can push word error rates above 100%. In one clip, the model replaced the price in **طلع عليا بثلاثين درهم** with repeated syllables. Other errors involved spacing, such as **اهياش** instead of **اهيا اش**.

## Implications for DarijaBERT

The microphone interface revises partial text as speech arrives. The integration should send each finalized, nonempty phrase to DarijaBERT once. The recorded test scores do not measure live transcription quality or sentiment accuracy.

The next test should compare DarijaBERT predictions on human transcripts and ASR output for the same recordings. Review cases where the sentiment changes, especially when the model drops a negation or repeats words.
