"use strict";

const { describe, it } = require("node:test");
const assert = require("node:assert");

const { createRecorder, downmixToMono, encodeWav, isPttCombo, transcribe } = require("../src/minicpm-ptt");

describe("isPttCombo", () => {
  it("matches Ctrl+Shift+Space and Cmd+Shift+Space", () => {
    assert.strictEqual(isPttCombo({ code: "Space", shiftKey: true, ctrlKey: true }), true);
    assert.strictEqual(isPttCombo({ code: "Space", shiftKey: true, metaKey: true }), true);
  });

  it("ignores plain or partial combos", () => {
    assert.strictEqual(isPttCombo({ code: "Space" }), false);
    assert.strictEqual(isPttCombo({ code: "Space", shiftKey: true }), false);
    assert.strictEqual(isPttCombo({ code: "KeyM", shiftKey: true, ctrlKey: true }), false);
    assert.strictEqual(isPttCombo(null), false);
  });
});

describe("downmixToMono", () => {
  it("averages channels", () => {
    const out = downmixToMono([Float32Array.of(1, 0.5), Float32Array.of(0, -0.5)]);
    assert.deepStrictEqual(Array.from(out), [0.5, 0]);
  });

  it("copies a single channel and handles empty input", () => {
    const ch = Float32Array.of(0.25);
    const out = downmixToMono([ch]);
    assert.notStrictEqual(out, ch);
    assert.deepStrictEqual(Array.from(out), [0.25]);
    assert.strictEqual(downmixToMono([]).length, 0);
  });
});

describe("encodeWav", () => {
  it("writes a 16 kHz mono PCM16 header whisper.cpp accepts", () => {
    const buf = encodeWav(Float32Array.of(0, 1, -1, 2), 16000);
    const v = new DataView(buf);
    const ascii = (off) => String.fromCharCode(...new Uint8Array(buf, off, 4));
    assert.strictEqual(buf.byteLength, 44 + 8);
    assert.strictEqual(ascii(0), "RIFF");
    assert.strictEqual(v.getUint32(4, true), 36 + 8);
    assert.strictEqual(ascii(8), "WAVE");
    assert.strictEqual(v.getUint16(20, true), 1);
    assert.strictEqual(v.getUint16(22, true), 1);
    assert.strictEqual(v.getUint32(24, true), 16000);
    assert.strictEqual(v.getUint16(34, true), 16);
    assert.strictEqual(ascii(36), "data");
    assert.strictEqual(v.getUint32(40, true), 8);
  });

  it("clamps samples to the int16 range", () => {
    const v = new DataView(encodeWav(Float32Array.of(0, 1, -1, 2), 16000));
    assert.deepStrictEqual([0, 1, 2, 3].map((i) => v.getInt16(44 + i * 2, true)), [0, 32767, -32768, 32767]);
  });
});

describe("transcribe", () => {
  function fakeFetch(routes, calls) {
    return async (url, opts) => {
      const path = url.replace("http://x", "");
      calls.push([opts && opts.method || "GET", path]);
      const [status, body] = routes[path];
      return { ok: status < 400, status, json: async () => body };
    };
  }

  it("prepares the speech engine on first use, then posts the WAV", async () => {
    const calls = [];
    const f = fakeFetch({
      "/api/stt/status": [200, { status: "idle" }],
      "/api/stt/prepare": [200, { status: "ready" }],
      "/api/transcribe": [200, { text: "  hello pet " }],
    }, calls);
    const text = await transcribe("http://x", new ArrayBuffer(44), f);
    assert.strictEqual(text, "hello pet");
    assert.deepStrictEqual(calls, [
      ["GET", "/api/stt/status"],
      ["POST", "/api/stt/prepare"],
      ["POST", "/api/transcribe"],
    ]);
  });

  it("surfaces the gateway error when speech-to-text is unavailable", async () => {
    const f = fakeFetch({
      "/api/stt/status": [200, { status: "error" }],
      "/api/stt/prepare": [503, { status: "error", error: "whisper-server not found" }],
    }, []);
    await assert.rejects(transcribe("http://x", new ArrayBuffer(44), f), /whisper-server not found/);
  });
});

describe("createRecorder", () => {
  it("releases the mic when stopped before the permission prompt resolves", async () => {
    let stopped = 0;
    let grant;
    const realNavigator = Object.getOwnPropertyDescriptor(globalThis, "navigator");
    Object.defineProperty(globalThis, "navigator", {
      configurable: true,
      value: {
        mediaDevices: {
          getUserMedia: () => new Promise((resolve) => { grant = resolve; }),
        },
      },
    });
    try {
      const rec = createRecorder();
      const starting = rec.start();
      assert.strictEqual(await rec.stop(), null);
      grant({ getTracks: () => [{ stop: () => { stopped += 1; } }] });
      await starting;
      assert.strictEqual(stopped, 1);
    } finally {
      if (realNavigator) Object.defineProperty(globalThis, "navigator", realNavigator);
      else delete globalThis.navigator;
    }
  });
});
