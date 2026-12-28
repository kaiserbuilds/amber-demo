/* Amber browser engine: runs Kaiser's 5.3M-param model fully in the browser. */
(function (global) {
"use strict";

// ---- byte-level maps (GPT-2 style) ----
function bytesToUnicode() {
  var bs = [], cs = [], n = 0, b;
  for (b = 33; b < 127; b++) { bs.push(b); cs.push(b); }
  for (b = 161; b < 173; b++) { bs.push(b); cs.push(b); }
  for (b = 174; b < 256; b++) { bs.push(b); cs.push(b); }
  for (b = 0; b < 256; b++) {
    if (bs.indexOf(b) === -1) { bs.push(b); cs.push(256 + n); n++; }
  }
  var out = {};
  for (var i = 0; i < 256; i++) out[bs[i]] = String.fromCharCode(cs[i]);
  return out;
}
var B2U = bytesToUnicode();
var U2B = {}; Object.keys(B2U).forEach(function (k) { U2B[B2U[k]] = Number(k); });

// ---- tokenizer ----
function Tokenizer(json) {
  this.vocab = json.model.vocab;           // token string -> id
  this.idTok = [];                          // id -> token string
  for (var t in this.vocab) this.idTok[this.vocab[t]] = t;
  this.ranks = {};                          // "a b" -> rank
  var merges = json.model.merges, i;
  for (i = 0; i < merges.length; i++) this.ranks[merges[i][0] + " " + merges[i][1]] = i;
  this.specials = {};
  (json.added_tokens || []).forEach(function (a) { this.specials[a.content] = a.id; }, this);
  this.preRe = /(?:'s|'t|'re|'ve|'m|'ll|'d)|(?: ?\p{L}+)|(?: ?\p{N}+)|(?: ?[^\s\p{L}\p{N}]+)|(?:\s+(?!\S))|(?:\s+)/gu;
}
Tokenizer.prototype.encode = function (text) {
  var ids = [], m, re = this.preRe, vocab = this.vocab;
  // pull out special tokens first
  var parts = [], s = text, found = true;
  while (found) {
    found = false;
    var best = null;
    for (var sp in this.specials) {
      var idx = s.indexOf(sp);
      if (idx >= 0 && (best === null || idx < best.idx)) best = { idx: idx, sp: sp };
    }
    if (best) {
      if (best.idx > 0) parts.push({ t: s.slice(0, best.idx) });
      parts.push({ t: best.sp, special: true });
      s = s.slice(best.idx + best.sp.length);
      found = true;
    }
  }
  if (s.length) parts.push({ t: s });
  re.lastIndex = 0;
  for (var pi = 0; pi < parts.length; pi++) {
    var part = parts[pi];
    if (part.special) { ids.push(this.specials[part.t]); continue; }
    var chunks = part.t.match(re) || [];
    for (var ci = 0; ci < chunks.length; ci++) {
      var word = this.byteEncode(chunks[ci]);
      // BPE merges
      var toks = word.split("");
      while (toks.length > 1) {
        var bestRank = -1, bestPair = -1;
        for (var j = 0; j < toks.length - 1; j++) {
          var r = this.ranks[toks[j] + " " + toks[j + 1]];
          if (r !== undefined && (bestRank === -1 || r < bestRank)) { bestRank = r; bestPair = j; }
        }
        if (bestPair < 0) break;
        var merged = toks[bestPair] + toks[bestPair + 1];
        toks.splice(bestPair, 2, merged);
      }
      for (j = 0; j < toks.length; j++) {
        var id = vocab[toks[j]];
        if (id === undefined) {
          // fall back to single chars
          var chars = toks[j].split("");
          for (var k = 0; k < chars.length; k++) {
            var cid = vocab[chars[k]];
            if (cid !== undefined) ids.push(cid);
          }
        } else ids.push(id);
      }
    }
  }
  return ids;
};
Tokenizer.prototype.byteEncode = function (s) {
  var bytes = new TextEncoder().encode(s), out = "";
  for (var i = 0; i < bytes.length; i++) out += B2U[bytes[i]];
  return out;
};
Tokenizer.prototype.decode = function (ids) {
  var s = "";
  for (var i = 0; i < ids.length; i++) {
    var t = this.idTok[ids[i]];
    if (t === undefined) continue;
    if (this.specials[t] !== undefined) continue;
    s += t;
  }
  var bytes = new Uint8Array(s.length), n = 0;
  for (i = 0; i < s.length; i++) {
    var b = U2B[s[i]];
    if (b !== undefined) bytes[n++] = b;
  }
  return new TextDecoder("utf-8").decode(bytes.subarray(0, n));
};

// ---- model ----
function AmberEngine(cfg, weights, index) {
  this.cfg = cfg; this.w = weights; this.index = index;
  this.d = cfg.d; this.layers = cfg.layers; this.heads = cfg.heads;
  this.hd = cfg.d / cfg.heads; this.ctx = cfg.ctx; this.vocab = cfg.vocab;
  this.scale = 1 / Math.sqrt(this.hd);
  this.kv = []; for (var l = 0; l < this.layers; l++) this.kv.push({ k: new Float32Array(cfg.ctx * cfg.d), v: new Float32Array(cfg.ctx * cfg.d) });
  this.n = 0; // cache length
}
AmberEngine.prototype.t = function (name) { return this.w[this.index[name].off / 4]; };
AmberEngine.prototype.reset = function () { this.n = 0; };

// x: Float32Array(d) single token at position p -> logits Float32Array(vocab)
AmberEngine.prototype.step = function (xIn, pos) {
  var d = this.d, hd = this.hd, heads = this.heads, vocab = this.vocab, L = this.layers;
  var w = this.w;
  function vec(name, off) { return w.subarray(off / 4, off / 4 + name.len); }
  function get(name) { var e = index[name]; return w.subarray(e.off / 4, e.off / 4 + e.len); }
  var index = this.index;
  // token + pos embedding
  var x = new Float32Array(d);
  var tokE = get("tok.weight"), posE = get("pos.weight");
  for (var i = 0; i < d; i++) x[i] = tokE[xIn * d + i] + posE[pos * d + i];
  var scores = new Float32Array(this.ctx), q = new Float32Array(d), k = new Float32Array(d), v = new Float32Array(d), att = new Float32Array(d), tmp = new Float32Array(4 * d), hbuf = new Float32Array(hd);
  for (var l = 0; l < L; l++) {
    var p = "blocks." + l + ".";
    // ln1
    var x1 = layernorm(x, get(p + "ln1.weight"), get(p + "ln1.bias"), d);
    // qkv
    var W = get(p + "attn.in_proj_weight"), b = get(p + "attn.in_proj_bias");
    matvecT(tmp, x1, W, b, 3 * d, d); // tmp = x1 @ W^T + b, row-major W: (3d, d)
    for (i = 0; i < d; i++) { q[i] = tmp[i]; k[i] = tmp[d + i]; v[i] = tmp[2 * d + i]; }
    // store k,v in cache at pos
    var kv = this.kv[l];
    for (i = 0; i < d; i++) { kv.k[pos * d + i] = k[i]; kv.v[pos * d + i] = v[i]; }
    // attention per head
    for (var h = 0; h < heads; h++) {
      var hoff = h * hd, maxs = -Infinity;
      for (var t = 0; t <= pos; t++) {
        var s = 0;
        for (i = 0; i < hd; i++) s += q[hoff + i] * this.scale * kv.k[t * d + hoff + i];
        scores[t] = s; if (s > maxs) maxs = s;
      }
      var sum = 0;
      for (t = 0; t <= pos; t++) { scores[t] = Math.exp(scores[t] - maxs); sum += scores[t]; }
      for (i = 0; i < hd; i++) hbuf[i] = 0;
      for (t = 0; t <= pos; t++) {
        var a = scores[t] / sum;
        for (i = 0; i < hd; i++) hbuf[i] += a * kv.v[t * d + hoff + i];
      }
      for (i = 0; i < hd; i++) att[hoff + i] = hbuf[i];
    }
    // out_proj + residual
    var Wo = get(p + "attn.out_proj.weight"), bo = get(p + "attn.out_proj.bias");
    var ao = new Float32Array(d);
    matvecT(ao, att, Wo, bo, d, d);
    for (i = 0; i < d; i++) x[i] += ao[i];
    // mlp
    var x2 = layernorm(x, get(p + "ln2.weight"), get(p + "ln2.bias"), d);
    var W1 = get(p + "mlp.0.weight"), b1 = get(p + "mlp.0.bias"), W2 = get(p + "mlp.2.weight"), b2 = get(p + "mlp.2.bias");
    var hid = new Float32Array(4 * d);
    matvecT(hid, x2, W1, b1, 4 * d, d);
    for (i = 0; i < 4 * d; i++) hid[i] = gelu(hid[i]);
    var o2 = new Float32Array(d);
    matvecT(o2, hid, W2, b2, d, 4 * d);
    for (i = 0; i < d; i++) x[i] += o2[i];
  }
  var xf = layernorm(x, get("ln.weight"), get("ln.bias"), d);
  var logits = new Float32Array(vocab);
  matvecT(logits, xf, get("head.weight"), get("head.bias"), vocab, d);
  this.n = pos + 1;
  return logits;
};

function layernorm(x, g, b, d) {
  var out = new Float32Array(d), mean = 0, i;
  for (i = 0; i < d; i++) mean += x[i];
  mean /= d;
  var varr = 0;
  for (i = 0; i < d; i++) { var dv = x[i] - mean; varr += dv * dv; }
  varr /= d;
  var inv = 1 / Math.sqrt(varr + 1e-5);
  for (i = 0; i < d; i++) out[i] = (x[i] - mean) * inv * g[i] + b[i];
  return out;
}
function matvecT(out, x, W, b, rows, cols) {
  // out[r] = b[r] + sum_c x[c] * W[r*cols + c]  (W row-major (rows, cols))
  for (var r = 0; r < rows; r++) {
    var s = b ? b[r] : 0, off = r * cols;
    for (var c = 0; c < cols; c++) s += x[c] * W[off + c];
    out[r] = s;
  }
}
function gelu(x) {
  // exact PyTorch GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
  return 0.5 * x * (1 + erf(x / Math.SQRT2));
}
function erf(x) {
  // Abramowitz & Stegun 7.1.26, max error 1.5e-7
  var sign = x < 0 ? -1 : 1; x = Math.abs(x);
  var a1 = 0.254829592, a2 = -0.284496736, a3 = 1.421413741, a4 = -1.453152027, a5 = 1.061405429, p = 0.3275911;
  var t = 1 / (1 + p * x);
  var y = 1 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * Math.exp(-x * x);
  return sign * y;
}
AmberEngine.prototype.generate = function (tok, promptIds, maxNew, temp, onToken, stopTexts) {
  // returns full reply text; streams via onToken(piece)
  var ids = promptIds.slice(), gen = [];
  var logits = null;
  for (var i = 0; i < ids.length; i++) logits = this.step(ids[i], i);
  var started = Date.now();
  for (var g = 0; g < maxNew; g++) {
    var probs = softmax(logits, temp);
    var next = sample(probs);
    ids.push(next); gen.push(next);
    var text = tok.decode(gen);
    var cut = -1;
    for (var s = 0; s < stopTexts.length; s++) { var p = text.indexOf(stopTexts[s]); if (p > 0 && (cut < 0 || p < cut)) cut = p; }
    if (cut >= 0) { text = text.slice(0, cut); break; }
    if (onToken) onToken(text);
    if (ids.length >= this.ctx) break;
    logits = this.step(next, ids.length - 1);
  }
  return tok.decode(gen);
};
function softmax(logits, temp) {
  var out = new Float32Array(logits.length), maxs = -Infinity, i;
  for (i = 0; i < logits.length; i++) { var v = logits[i] / temp; if (v > maxs) maxs = v; }
  var sum = 0;
  for (i = 0; i < logits.length; i++) { out[i] = Math.exp(logits[i] / temp - maxs); sum += out[i]; }
  for (i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}
function sample(probs) {
  var r = Math.random(), acc = 0;
  for (var i = 0; i < probs.length; i++) { acc += probs[i]; if (r <= acc) return i; }
  return probs.length - 1;
}

// ---- loader ----
AmberEngine.load = async function (baseUrl) {
  var cfgRes = await fetch(baseUrl + "amber.weights.index.json");
  var meta = await cfgRes.json();
  var tokRes = await fetch(baseUrl + "amber.tokenizer.json");
  var tokJson = await tokRes.json();
  var buf = await fetch(baseUrl + "amber.weights.bin").then(function (r) { return r.arrayBuffer(); });
  var floats = new Float32Array(buf);
  return { engine: new AmberEngine(meta.cfg, floats, meta.order), tok: new Tokenizer(tokJson), meta: meta };
};

var API = { AmberEngine: AmberEngine, Tokenizer: Tokenizer };
if (typeof module !== "undefined" && module.exports) module.exports = API;
else global.AmberLib = API;
})(typeof window !== "undefined" ? window : globalThis);
