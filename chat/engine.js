/*
 * Arrax 5.1 in the browser.
 *
 * A tiny inference engine for the character transformer in
 * experiments/001-arrax-5-1/model.py, written in plain JavaScript so the demo
 * on the page runs the real weights with no server.
 *
 * Weights: results/arrax-5.1.bin, float16, concatenated in the order listed in
 * results/arrax-5.1.json. They are loaded once, widened to float32, and sliced
 * into named tensors.
 *
 * The forward pass mirrors model.py line for line: token + position embedding,
 * then per block layernorm -> attention -> residual -> layernorm -> MLP ->
 * residual, then a final layernorm and a tied output projection. Keys and
 * values are cached per position so each new character costs one token of work
 * instead of a full re-read of the context.
 */
(function () {
  "use strict";

  function halfToFloat(h) {
    const s = (h & 0x8000) >> 15;
    const e = (h & 0x7c00) >> 10;
    const f = h & 0x03ff;
    if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    if (e === 0x1f) return f ? NaN : (s ? -1 : 1) * Infinity;
    return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
  }

  async function load(base) {
    const meta = await (await fetch(base + "arrax-chat.json")).json();
    const buf = await (await fetch(base + "arrax-chat.bin")).arrayBuffer();
    const u16 = new Uint16Array(buf);
    const f32 = new Float32Array(u16.length);
    for (let i = 0; i < u16.length; i++) f32[i] = halfToFloat(u16[i]);

    const T = {};
    let off = 0;
    for (const t of meta.tensors) {
      const n = t.shape.reduce((a, b) => a * b, 1);
      T[t.name] = { d: f32.subarray(off, off + n), shape: t.shape };
      off += n;
    }
    const itos = meta.itos;
    const stoi = {};
    for (const k in itos) stoi[itos[k]] = +k;
    return { meta, T, itos, stoi };
  }

  // out = W @ x  with W stored row-major as (outDim, inDim)
  function matvec(W, x, out, bias) {
    const o = W.shape[0], i = W.shape[1], w = W.d;
    for (let r = 0; r < o; r++) {
      let s = bias ? bias.d[r] : 0;
      const base = r * i;
      for (let c = 0; c < i; c++) s += w[base + c] * x[c];
      out[r] = s;
    }
    return out;
  }

  function layernorm(x, g, b, out, eps) {
    const n = x.length;
    let mu = 0;
    for (let i = 0; i < n; i++) mu += x[i];
    mu /= n;
    let v = 0;
    for (let i = 0; i < n; i++) { const d = x[i] - mu; v += d * d; }
    v /= n;
    const inv = 1 / Math.sqrt(v + (eps || 1e-5));
    for (let i = 0; i < n; i++) out[i] = (x[i] - mu) * inv * g.d[i] + b.d[i];
    return out;
  }

  function gelu(x, out) {
    for (let i = 0; i < x.length; i++) {
      const v = x[i];
      out[i] = 0.5 * v * (1 + Math.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
    }
    return out;
  }

  function softmaxInPlace(a, n, temp) {
    let m = -Infinity;
    for (let i = 0; i < n; i++) if (a[i] > m) m = a[i];
    let s = 0;
    for (let i = 0; i < n; i++) { a[i] = Math.exp((a[i] - m) / temp); s += a[i]; }
    for (let i = 0; i < n; i++) a[i] /= s;
    return a;
  }

  function makeState(model) {
    const d = model.meta.d_model, L = model.meta.n_layer, bs = model.meta.block_size;
    const s = {
      x: new Float32Array(d), h: new Float32Array(d), q: new Float32Array(d),
      k: new Float32Array(d), v: new Float32Array(d), att: new Float32Array(d),
      y: new Float32Array(d), a: new Float32Array(4 * d), g: new Float32Array(4 * d),
      m: new Float32Array(d), logits: new Float32Array(model.meta.vocab_size),
      scores: new Float32Array(bs), keys: [], vals: [], pos: 0,
    };
    for (let l = 0; l < L; l++) {
      s.keys.push(new Float32Array(bs * d));
      s.vals.push(new Float32Array(bs * d));
    }
    return s;
  }

  // one token in, one distribution over the vocabulary out
  function step(model, state, tokenId) {
    const { meta, T } = model;
    const d = meta.d_model, H = meta.n_head, dh = meta.d_head, L = meta.n_layer;
    const pos = state.pos, x = state.x, h = state.h;

    const te = T["tok_emb.weight"], pe = T["pos_emb.weight"];
    for (let i = 0; i < d; i++) x[i] = te.d[tokenId * d + i] + pe.d[pos * d + i];

    for (let l = 0; l < L; l++) {
      const p = "blocks." + l + ".";
      // attention half
      layernorm(x, T[p + "ln1.weight"], T[p + "ln1.bias"], h);
      matvec(T[p + "attn.wq.weight"], h, state.q);
      matvec(T[p + "attn.wk.weight"], h, state.k);
      matvec(T[p + "attn.wv.weight"], h, state.v);
      state.keys[l].set(state.k, pos * d);
      state.vals[l].set(state.v, pos * d);

      const scale = 1 / Math.sqrt(dh);
      for (let hd = 0; hd < H; hd++) {
        const off = hd * dh;
        let m = -Infinity;
        for (let t = 0; t <= pos; t++) {
          let s = 0;
          const kb = t * d + off;
          for (let i = 0; i < dh; i++) s += state.q[off + i] * state.keys[l][kb + i];
          s *= scale;
          state.scores[t] = s;
          if (s > m) m = s;
        }
        let sum = 0;
        for (let t = 0; t <= pos; t++) {
          const e = Math.exp(state.scores[t] - m);
          state.scores[t] = e;
          sum += e;
        }
        for (let i = 0; i < dh; i++) state.att[off + i] = 0;
        for (let t = 0; t <= pos; t++) {
          const w = state.scores[t] / sum, vb = t * d + off;
          for (let i = 0; i < dh; i++) state.att[off + i] += w * state.vals[l][vb + i];
        }
      }
      matvec(T[p + "attn.wo.weight"], state.att, state.y);
      for (let i = 0; i < d; i++) x[i] += state.y[i];

      // mlp half
      layernorm(x, T[p + "ln2.weight"], T[p + "ln2.bias"], h);
      matvec(T[p + "mlp.fc.weight"], h, state.a, T[p + "mlp.fc.bias"]);
      gelu(state.a, state.g);
      matvec(T[p + "mlp.proj.weight"], state.g, state.m, T[p + "mlp.proj.bias"]);
      for (let i = 0; i < d; i++) x[i] += state.m[i];
    }

    layernorm(x, T["ln_f.weight"], T["ln_f.bias"], h);
    // tied head: the token embedding matrix is the output projection
    const V = meta.vocab_size;
    for (let t = 0; t < V; t++) {
      let s = 0;
      const b = t * d;
      for (let i = 0; i < d; i++) s += te.d[b + i] * h[i];
      state.logits[t] = s;
    }
    state.pos = pos + 1;
    return state.logits;
  }

  function reset(state) {
    state.pos = 0;
    for (let l = 0; l < state.keys.length; l++) {
      state.keys[l].fill(0);
      state.vals[l].fill(0);
    }
  }

  // Generate text. onToken is called with each new character so the page can
  // paint as it goes instead of freezing for a second.
  async function generate(model, prompt, nTokens, temperature, onToken, shouldStop) {
    const state = makeState(model);
    reset(state);
    let text = "";
    const ids = [];
    for (const ch of prompt) {
      const id = model.stoi[ch];
      if (id === undefined) continue;
      if (ids.length >= model.meta.block_size - nTokens % 1) break; // never overrun the context
      ids.push(id);
      text += ch;
    }
    if (ids.length === 0) { ids.push(model.stoi["\n"]); text = "\n"; }

    // feed the prompt through the model, keeping only the final distribution
    let logits = null;
    for (const id of ids) logits = step(model, state, id);

    for (let i = 0; i < nTokens; i++) {
      if (shouldStop && shouldStop()) break;
      const temp = Math.max(temperature, 0.01);
      const p = Float32Array.from(logits);
      softmaxInPlace(p, p.length, temp);
      let r = Math.random(), pick = p.length - 1;
      for (let t = 0; t < p.length; t++) { r -= p[t]; if (r <= 0) { pick = t; break; } }
      text += model.itos[pick];
      if (onToken) onToken(text);
      await new Promise((res) => setTimeout(res, 0)); // let the page paint
      logits = step(model, state, pick);
    }
    return text;
  }

  // exposed for the page and for the check against the Python model
  window.Arrax = { load, generate, makeState, reset, step };
  window.__arraxLogits = function (model, prompt) {
    const state = makeState(model);
    reset(state);
    let logits = null;
    for (const ch of prompt) {
      const id = model.stoi[ch];
      if (id === undefined) continue;
      logits = step(model, state, id);
    }
    return Array.from(logits.slice(0, 10));
  };
})();
