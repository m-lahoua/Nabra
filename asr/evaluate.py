from pathlib import Path
import json, torch, os, sys
os.environ["GRADIO_ANALYTICS_ENABLED"]="False"
from transformers import WhisperProcessor, WhisperForConditionalGeneration
ROOT = Path(__file__).resolve().parent / "Darija-LoRA-v1"
RUN = ROOT / "checkpoints"
OUT = ROOT / "whisper-small-darija"
import re, random, torch, jiwer, numpy as np
from importlib.metadata import version
from getpass import getpass
from huggingface_hub import get_token
from datasets import Audio, load_dataset
from transformers import (WhisperProcessor, WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments, Seq2SeqTrainer, EarlyStoppingCallback, set_seed)
print("jiwer", version("jiwer"))
assert torch.cuda.is_available(), "CUDA unavailable. Check the NVIDIA driver and PyTorch installation."
print(torch.cuda.get_device_name())
SEED = 42
set_seed(SEED)
TEXT = "darija_Arab_new"
BASE = "openai/whisper-small"
data = load_dataset("atlasia/DODa-audio-dataset", split="train", revision="588aec51a3f007fa23082766ce801c483b5cc0bb",
                    token=get_token() or getpass("Hugging Face read token (hidden): "))
data = data.select_columns(["audio", TEXT]).cast_column("audio", Audio(sampling_rate=16000))
processor = WhisperProcessor.from_pretrained(BASE, language="arabic", task="transcribe")
tok = processor.tokenizer
LIMIT = 448
def clean(s):
    return " ".join(re.sub(r"[^\w\s]", " ", s or "").split())

def valid(a, text):
    if not clean(text):
        return False
    x = a["array"]
    return (0 < len(x) <= 480000 and np.isfinite(x).all() and
            len(tok(text.strip()).input_ids) <= LIMIT)

usable = data.filter(valid, input_columns=["audio", TEXT], desc="Checking clips")
print("Excluded", len(data)-len(usable))
keys = [clean(t) for t in usable[TEXT]]
groups = sorted(set(keys))
random.Random(SEED).shuffle(groups)
n = max(1, round(len(groups)*0.05))
test_keys, val_keys = set(groups[:n]), set(groups[n:2*n])
idx = {"train": [], "val": [], "test": []}
for i, k in enumerate(keys):
    idx["test" if k in test_keys else "val" if k in val_keys else "train"].append(i)
ds = {name: usable.select(indices) for name, indices in idx.items()}
print({k: len(v) for k,v in ds.items()})
split_file = ROOT / "split.json"
indices = {k:[int(i) for i in v] for k,v in idx.items()}
if split_file.exists():
    assert json.loads(split_file.read_text()) == indices, "Split changed. Use a fresh ROOT."
else:
    split_file.write_text(json.dumps(indices))
from tqdm.auto import tqdm
@torch.inference_mode()
def score(path, name):
    p = WhisperProcessor.from_pretrained(path, language="arabic", task="transcribe")
    m = WhisperForConditionalGeneration.from_pretrained(path, torch_dtype=torch.float16).cuda().eval()
    refs, hyps = [], []
    for i in tqdm(range(0,len(ds["test"]),1)):
        batch = ds["test"][i:i+1]
        x = p.feature_extractor([a["array"].astype("float32") for a in batch["audio"]],
            sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        ids = m.generate(input_features=x.input_features.cuda().half(),
            attention_mask=x.attention_mask.cuda(), language="arabic", task="transcribe",
            num_beams=1, max_length=448)
        refs.extend(map(clean,batch[TEXT]))
        hyps.extend(map(clean,p.batch_decode(ids,skip_special_tokens=True)))
    (ROOT/f"{name}-predictions.json").write_text(json.dumps(list(zip(refs,hyps)),ensure_ascii=False),encoding="utf-8")
    return {"WER":100*jiwer.wer(refs,hyps),"CER":100*jiwer.cer(refs,hyps)}

results = {}
for name,path in [("trained",OUT),("original",BASE)]:
    results[name] = score(path,name)
    print(name,results[name])
    (ROOT/"scores.json").write_text(json.dumps(results,indent=2))