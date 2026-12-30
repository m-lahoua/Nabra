from pathlib import Path
import json, torch, os, sys
os.environ["GRADIO_ANALYTICS_ENABLED"]="False"
from transformers import WhisperProcessor, WhisperForConditionalGeneration
ROOT = Path(__file__).resolve().parent / "Darija-LoRA-v1"
RUN = ROOT / "checkpoints"
OUT = ROOT / "whisper-small-darija"
RUN.mkdir(parents=True,exist_ok=True)
if OUT.exists() and "--check" not in sys.argv:
    sys.exit("Model folder already exists. Run python app.py or move your existing export to a backup before training.")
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
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import TrainerCallback
def backbone():
    m = WhisperForConditionalGeneration.from_pretrained(BASE)
    m.generation_config.language = "arabic"
    m.generation_config.task = "transcribe"
    m.generation_config.forced_decoder_ids = None
    return m

model = get_peft_model(backbone(), LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
    target_modules=r".*decoder[.]layers[.].*[.](q_proj|v_proj)"))
model.print_trainable_parameters()
assert all("decoder" in n for n,p in model.named_parameters() if p.requires_grad)
def collate(rows):
    features = processor.feature_extractor(
        [r["audio"]["array"].astype("float32") for r in rows],
        sampling_rate=16000, return_tensors="pt").input_features
    batch = tok([r[TEXT].strip() for r in rows], padding=True, return_tensors="pt")
    labels = batch.input_ids.masked_fill(batch.attention_mask == 0, -100)
    assert (labels[:, 0] == model.config.decoder_start_token_id).all()
    return {"input_features": features, "labels": labels[:, 1:].contiguous()}

def metrics(pred):
    def decode(ids):
        ids = np.where(ids == -100, tok.pad_token_id, ids)
        return [clean(s) for s in tok.batch_decode(ids, skip_special_tokens=True)]
    refs, hyps = decode(pred.label_ids), decode(pred.predictions)
    return {"wer": 100 * jiwer.wer(refs, hyps), "cer": 100 * jiwer.cer(refs, hyps)}

print({k: v.shape for k,v in collate([ds["train"][0]]).items()})
class MarkSaved(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        folder = RUN / f"checkpoint-{state.global_step}"
        needed = ["adapter_model.safetensors", "adapter_config.json", "trainer_state.json",
                  "optimizer.pt", "scheduler.pt", "rng_state.pth"]
        if not all((folder / f).is_file() and (folder / f).stat().st_size for f in needed):
            raise IOError("Incomplete checkpoint. Check disk space.")
        (folder / "READY").write_text("ok")
        print("Saved", folder)

args = Seq2SeqTrainingArguments(
    output_dir=str(RUN), seed=SEED, num_train_epochs=3,
    per_device_train_batch_size=1, gradient_accumulation_steps=16,
    per_device_eval_batch_size=1, fp16=True, learning_rate=1e-4,
    warmup_ratio=0.05, logging_steps=25, save_strategy="steps",
    save_steps=100, save_total_limit=3, eval_strategy="steps", eval_steps=100,
    load_best_model_at_end=True, metric_for_best_model="wer", greater_is_better=False,
    predict_with_generate=True, generation_max_length=448, generation_num_beams=1,
    remove_unused_columns=False, label_names=["labels"], report_to="none",
    dataloader_num_workers=0)
# Use a fixed validation sample to reduce repeated decoding time.
val = ds["val"].shuffle(seed=SEED).select(range(min(128,len(ds["val"]))))
trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=ds["train"],
    eval_dataset=val, processing_class=processor, data_collator=collate,
    compute_metrics=metrics, callbacks=[MarkSaved(), EarlyStoppingCallback(early_stopping_patience=4)])
trainer.model_accepts_loss_kwargs = False
if "--check" in sys.argv:
    model.train()
    with torch.autocast("cuda", dtype=torch.float16):
        loss = model(**{k:v.cuda() for k,v in collate([ds["train"][0]]).items()}).loss
    loss.backward()
    assert torch.isfinite(loss) and any(p.grad is not None for p in model.parameters())
    print("Backward pass OK", loss.item())
    model.zero_grad(set_to_none=True)
    print(trainer.evaluate(val.select(range(4))))
    sys.exit(0)
import shutil, zipfile
ready = [p.parent for p in RUN.glob("checkpoint-*/READY") if p.read_text()=="ok"]
last = max(ready, key=lambda p:int(p.name.split("-")[-1]), default=None)
if (ROOT/"exported.txt").exists():
    print("Already exported. Continue to python evaluate.py.")
else:
    print("Starting from", last or BASE)
    if last:
        state_file = last/"trainer_state.json"
        state = json.loads(state_file.read_text())
        best = state.get("best_model_checkpoint")
        if best and not Path(best).exists():
            local = RUN / Path(best).name
            if not local.exists():
                raise RuntimeError(f"Copy your best checkpoint too: {local.name}")
            state["best_model_checkpoint"] = str(local)
            tmp = state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(state))
            tmp.replace(state_file)
    trainer.train(resume_from_checkpoint=str(last) if last else None)
    trainer.save_state()
    (ROOT/"training.json").write_text(args.to_json_string())
    adapter = ROOT/"adapter"
    model.save_pretrained(adapter)
    processor.save_pretrained(adapter)
    # Merge on CPU without changing the trainer or its resumable checkpoints.
    merged = PeftModel.from_pretrained(backbone(), str(adapter)).merge_and_unload()
    merged.save_pretrained(OUT, safe_serialization=True)
    processor.save_pretrained(OUT)
    del merged
    (ROOT/"exported.txt").write_text(str(trainer.state.best_model_checkpoint))
print("Model files", [p.name for p in OUT.iterdir()])
archive = shutil.make_archive(str(ROOT/"whisper-small-darija"), "zip", str(ROOT), OUT.name)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None and OUT.name+"/model.safetensors" in z.namelist()
print("Verified ZIP", archive)