"use strict";

// ── MiniCPM push-to-talk (experimental) ──
//
// Records the microphone while the user holds the push-to-talk keys, turns
// the clip into 16 kHz mono PCM16 WAV (what whisper.cpp expects), and sends
// it to the sidecar's POST /api/transcribe. Loaded as both a CommonJS module
// (tests cover the pure WAV helpers) and a UMD-style `<script>` (chat
// renderer) via `globalThis.ClawdMinicpmPtt`.

(function initMinicpmPtt(root) {
  const TARGET_SAMPLE_RATE = 16000;
  // Clips shorter than this are almost always an accidental key tap.
  const MIN_CLIP_MS = 300;

  function isPttCombo(e) {
    return !!(e && e.code === "Space" && e.shiftKey && (e.ctrlKey || e.metaKey));
  }

  // Average all channels into one Float32Array.
  function downmixToMono(channels) {
    if (!channels || channels.length === 0) return new Float32Array(0);
    if (channels.length === 1) return Float32Array.from(channels[0]);
    const len = channels[0].length;
    const out = new Float32Array(len);
    for (const ch of channels) {
      for (let i = 0; i < len; i++) out[i] += ch[i];
    }
    for (let i = 0; i < len; i++) out[i] /= channels.length;
    return out;
  }

  // Encode mono float samples in [-1, 1] as a 16-bit PCM WAV.
  function encodeWav(samples, sampleRate) {
    const dataBytes = samples.length * 2;
    const buf = new ArrayBuffer(44 + dataBytes);
    const v = new DataView(buf);
    const ascii = (off, s) => { for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i)); };
    ascii(0, "RIFF");
    v.setUint32(4, 36 + dataBytes, true);
    ascii(8, "WAVE");
    ascii(12, "fmt ");
    v.setUint32(16, 16, true);          // fmt chunk size
    v.setUint16(20, 1, true);           // PCM
    v.setUint16(22, 1, true);           // mono
    v.setUint32(24, sampleRate, true);
    v.setUint32(28, sampleRate * 2, true); // byte rate
    v.setUint16(32, 2, true);           // block align
    v.setUint16(34, 16, true);          // bits per sample
    ascii(36, "data");
    v.setUint32(40, dataBytes, true);
    for (let i = 0; i < samples.length; i++) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return buf;
  }

  // Decode a MediaRecorder blob and resample it to 16 kHz mono with an
  // OfflineAudioContext (browser only).
  async function blobToWav16k(blob) {
    const raw = await blob.arrayBuffer();
    const ctx = new AudioContext();
    let decoded;
    try {
      decoded = await ctx.decodeAudioData(raw);
    } finally {
      ctx.close().catch(() => {});
    }
    const frames = Math.max(1, Math.ceil(decoded.duration * TARGET_SAMPLE_RATE));
    const offline = new OfflineAudioContext(1, frames, TARGET_SAMPLE_RATE);
    const src = offline.createBufferSource();
    const channels = [];
    for (let c = 0; c < decoded.numberOfChannels; c++) channels.push(decoded.getChannelData(c));
    const mono = offline.createBuffer(1, decoded.length, decoded.sampleRate);
    mono.copyToChannel(downmixToMono(channels), 0);
    src.buffer = mono;
    src.connect(offline.destination);
    src.start();
    const rendered = await offline.startRendering();
    return { wav: encodeWav(rendered.getChannelData(0), TARGET_SAMPLE_RATE), durationMs: decoded.duration * 1000 };
  }

  // One recording session: start() opens the mic, stop() resolves the WAV.
  function createRecorder() {
    let stream = null;
    let recorder = null;
    let chunks = [];
    let startedAt = 0;
    let closed = false;

    async function start() {
      const s = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
      });
      // stop()/cancel() may land while the permission prompt is still open.
      if (closed) {
        s.getTracks().forEach((tr) => tr.stop());
        return;
      }
      stream = s;
      chunks = [];
      recorder = new MediaRecorder(stream);
      recorder.addEventListener("dataavailable", (e) => { if (e.data && e.data.size) chunks.push(e.data); });
      recorder.start();
      startedAt = Date.now();
    }

    function release() {
      closed = true;
      if (stream) stream.getTracks().forEach((tr) => tr.stop());
      stream = null;
      recorder = null;
    }

    async function stop() {
      if (!recorder) {
        release();
        return null;
      }
      const rec = recorder;
      const done = new Promise((resolve) => rec.addEventListener("stop", resolve, { once: true }));
      rec.stop();
      await done;
      const heldMs = Date.now() - startedAt;
      const type = rec.mimeType || "audio/webm";
      release();
      if (heldMs < MIN_CLIP_MS || chunks.length === 0) return null;
      return blobToWav16k(new Blob(chunks, { type }));
    }

    return { start, stop, cancel: release };
  }

  async function transcribe(baseUrl, wav, fetchImpl) {
    const f = fetchImpl || fetch;
    const status = await f(baseUrl + "/api/stt/status").then((r) => r.json());
    if (status.status !== "ready") {
      const prep = await f(baseUrl + "/api/stt/prepare", { method: "POST" });
      const body = await prep.json();
      if (!prep.ok) throw new Error(body.error || "speech-to-text unavailable");
    }
    const r = await f(baseUrl + "/api/transcribe", {
      method: "POST",
      headers: { "Content-Type": "audio/wav" },
      body: wav,
    });
    const body = await r.json();
    if (!r.ok) throw new Error(body.error || ("transcribe failed: " + r.status));
    return String(body.text || "").trim();
  }

  const api = {
    TARGET_SAMPLE_RATE,
    MIN_CLIP_MS,
    isPttCombo,
    downmixToMono,
    encodeWav,
    blobToWav16k,
    createRecorder,
    transcribe,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  if (root) root.ClawdMinicpmPtt = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
