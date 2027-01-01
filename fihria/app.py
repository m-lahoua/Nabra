"""Local fihrIA microphone demo. Run python app.py."""
import re
from threading import Lock

import gradio as gr
import numpy as np
import uvicorn
from fastapi import FastAPI, Request, HTTPException
from starlette.concurrency import run_in_threadpool

MODEL = "fihriaLab/fihrIA-ASR-1.7B"
SR = 16000
PROMPT = ("<|im_start|>system\n<|im_end|>\n"
          "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
          "<|im_start|>assistant\n")


def clean(raw):
    return re.sub(r"^language\s+(?:Darija|[A-Za-z]+)\s*(?:<asr_text>)?\s*",
                  "", raw.strip()).strip()


class Recognizer:
    def __init__(self):
        import torch
        import qwen_asr  # registers Qwen3-ASR with Transformers
        from transformers import AutoModel, AutoProcessor
        if not torch.cuda.is_available():
            raise RuntimeError("Install CUDA-enabled PyTorch on an NVIDIA GPU machine.")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.processor = AutoProcessor.from_pretrained(MODEL)
        self.model = AutoModel.from_pretrained(MODEL, dtype=dtype, device_map="cuda:0").eval()
        self.lock = Lock()

    def __call__(self, wav):
        import torch
        with self.lock, torch.inference_mode():
            p = self.processor
            inputs = p(text=PROMPT, audio=wav, sampling_rate=SR, return_tensors="pt")
            inputs = inputs.to(self.model.device).to(self.model.dtype)
            result = self.model.generate(**inputs, do_sample=False, max_new_tokens=512,
                                         eos_token_id=p.tokenizer.eos_token_id)
            tokens = result.sequences[:, inputs["input_ids"].shape[1]:]
            return clean(p.batch_decode(tokens, skip_special_tokens=True)[0])


def transcribe(wav, recognize):
    # Keep short utterances intact. Prefer the quietest 100 ms near each long cut.
    parts = []
    while len(wav):
        end = len(wav)
        if end > 26 * SR:
            region = wav[18*SR:25*SR].reshape(-1, SR//10)
            end = 18*SR + int(np.argmin(np.mean(region**2, axis=1))) * 1600 + 800
        clip, wav = wav[:end], wav[end:]
        frames = np.pad(clip, (0, (-len(clip)) % 320)).reshape(-1, 320)
        if np.max(np.mean(frames**2, axis=1)) < 1e-6:
            continue  # near-silence
        if len(clip) < SR//2:
            clip = np.pad(clip, (0, SR//2 - len(clip)))
        text = recognize(clip)
        if text:
            parts.append(text)
    return "\n".join(parts)


def build(recognize):
    api = FastAPI()

    @api.post("/asr")
    async def asr(request: Request):
        if request.headers.get("content-type") != "application/octet-stream":
            raise HTTPException(415)
        data = await request.body()
        if not data or len(data) % 4 or len(data) > 4 * SR * 301:
            raise HTTPException(400, "Expected up to five minutes of mono float32 PCM.")
        wav = np.frombuffer(data, dtype="<f4").copy()
        if not np.isfinite(wav).all():
            raise HTTPException(400, "Invalid samples")
        return {"text": await run_in_threadpool(transcribe, wav, recognize)}

    script = r"""() => {
  const put = (id, text) => document.getElementById(id).textContent = text;
  const status = text => put("mic-status", text);
  const rate = 16000;
  let session;
  async function decode(samples) {
    const r = await fetch("/asr", {method:"POST",
      headers:{"Content-Type":"application/octet-stream"}, body:samples});
    if (!r.ok) throw Error("Transcription failed (" + r.status + "). Check the Python terminal.");
    return (await r.json()).text;
  }
  function release(s) {
    clearInterval(s.timer);
    s.stream?.getTracks().forEach(t => t.stop());
    s.node?.disconnect();
    if (s.ctx && s.ctx.state !== "closed") s.ctx.close();
  }
  async function preview(s) {
    if (s.busy || s.phase !== "live" || !s.n) return;
    s.busy = true;
    try {
      const text = await decode(s.buffer.slice(Math.max(0,s.n-rate*10),s.n));
      if (s.phase === "live") put("draft",text);
    } catch(e) {
      if (s.phase === "live") status(e.message);
    } finally { s.busy = false; }
  }
  async function stop() {
    const s = session;
    if (s?.phase !== "live") return;
    s.phase = "final";
    status("Transcribing the full recording…");
    release(s);
    try {
      const text = s.n ? await decode(s.buffer.slice(0,s.n)) : "";
      put("final-text",text);
      status(text ? "Done" : "No speech detected. Check microphone level.");
    } catch(e) { status(e.message); }
    finally { session = null; }
  }
  async function start() {
    if (session) return;
    const s = session = {phase:"starting",n:0,buffer:new Float32Array(300*rate)};
    status("Requesting microphone access…");
    try {
      s.ctx = new AudioContext({sampleRate:rate});
      await s.ctx.resume();
      s.stream = await navigator.mediaDevices.getUserMedia({audio:{
        channelCount:1,echoCancellation:true,noiseSuppression:true}});
      const code = `class Capture extends AudioWorkletProcessor {
        process(inputs) {
          if(inputs[0]?.[0]) this.port.postMessage(inputs[0][0]);
          return true;
        }
      } registerProcessor("capture",Capture);`;
      const url = URL.createObjectURL(new Blob([code],{type:"text/javascript"}));
      try { await s.ctx.audioWorklet.addModule(url); }
      finally { URL.revokeObjectURL(url); }
      s.node = new AudioWorkletNode(s.ctx,"capture",{channelCount:1,channelCountMode:"explicit"});
      s.node.port.onmessage = ({data}) => {
        if(s.phase !== "live") return;
        const a = data.subarray(0,s.buffer.length-s.n);
        s.buffer.set(a,s.n);
        s.n += a.length;
        if(s.n === s.buffer.length) stop();
      };
      s.ctx.createMediaStreamSource(s.stream).connect(s.node).connect(s.ctx.destination);
      s.phase = "live";
      put("draft",""); put("final-text","");
      status("Listening…");
      s.timer = setInterval(()=>preview(s),1800);
    } catch(e) { release(s); session = null; status(e.message); }
  }
  window.fihria = {start,stop};
}
"""
    with gr.Blocks(title="fihrIA • Darija", js=script) as demo:
        gr.Markdown("# fihrIA · الدارجة المغربية\nSpeak naturally. The live preview shows the latest 10 seconds. Stop to transcribe the full recording (up to 5 minutes).")
        with gr.Row():
            start = gr.Button("Start microphone", variant="primary")
            stop = gr.Button("Stop and transcribe")
        gr.HTML('<p id="mic-status" role="status">Ready</p>'
                '<h3>Live preview</h3><p id="draft" dir="auto"></p>'
                '<h3>Full transcript</h3><div id="final-text" dir="auto" '
                'style="white-space:pre-wrap;font-size:1.3rem;line-height:1.9"></div>')
        start.click(None, js="() => window.fihria.start()")
        stop.click(None, js="() => window.fihria.stop()")
    return gr.mount_gradio_app(api, demo, path="/")


if __name__ == "__main__":
    print("Loading fihrIA…")
    server = build(Recognizer())
    print("Open http://127.0.0.1:7860")
    uvicorn.run(server, host="127.0.0.1", port=7860)
