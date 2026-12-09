"""The one decoding code path of the final system: CTC logits (T, V) + domain -> text. Used by infer.py (audio),
decode_npz.py (dumped logits) and the tuning harness, so all give identical transcripts for identical logits.

    dec = Decoder(system_dir)                   # decoder_config.json, vocab.json, LM npz files from system_dir
    text = dec(logits, domain="general")        # or domain="religious" (from the Bible-reader router)

decoder_config.json (v2; a v1 config with only "decoder" alpha/beta still works, as one shared domain):
    lm_file / lm_sha256            general LM (char n-gram)
    bible_lm_file / bible_lm_sha256  optional Bible-only LM, used when a domain's bible_mix > 0
    decoder: beam, token_min_logp, max_cands, beam_prune_logp, runaway_max_repeat, blank_penalty (shared)
    domains: {general: {...}, religious: {...}} each with alpha, beta, beta_tone, bible_mix, word_mark_bonus
    limits: {bible_mix_max: 0.3}   a config above the cap is refused (Siddhant 2026-11-30: Bible-LM mix capped mild)

Pre-search logit handling (unchanged from the shipped decoder): float16 rounding, log-softmax, [NUM] mass folded
into blank, optional blank penalty. Post-search: runaway guard (collapse_loops).

Integrity counters (self.stats, read by integrity.py): clips per domain, clips/frames where [NUM] is the frame argmax
(folds), guard firings (clips whose text the runaway guard shortened), empty outputs, word-bonus words in outputs.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ctc_decoder import ComboLM, CTCDecoder, greedy_decode, load_labels, log_softmax  # noqa: E402
from fusion import CharLMT, WordBonusLM, base_form, is_marked  # noqa: E402
from kn_lm import NgramLM  # noqa: E402
from runaway_guard import collapse_loops  # noqa: E402

CACHE_MAX = 200_000
DOMAINS = ("general", "religious")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def domain_settings(cfg: dict) -> dict:
    """Resolved per-domain settings (v1 configs: both domains share decoder alpha/beta)."""
    d = cfg.get("decoder", {})
    out = {}
    for dom in DOMAINS:
        s = dict(cfg.get("domains", {}).get(dom, {}))
        s.setdefault("alpha", d.get("alpha"))
        s.setdefault("beta", d.get("beta"))
        s.setdefault("beta_tone", s["beta"])
        s.setdefault("bible_mix", 0.0)
        s.setdefault("word_mark_bonus", {})
        out[dom] = s
    return out


class Decoder:
    def __init__(self, system_dir: str = HERE, greedy: bool = False, config: str | None = None,
                 overrides: dict | None = None, check_sha: bool = True):
        cfg_path = config or os.path.join(system_dir, "decoder_config.json")
        with open(cfg_path, encoding="utf-8") as f:
            self.cfg = json.load(f)
        if overrides:                                   # harness only: {"domains": {...}} replaces per-domain values
            for dom, s in overrides.get("domains", {}).items():
                self.cfg.setdefault("domains", {}).setdefault(dom, {}).update(s)
        self.labels, self.blank = load_labels(os.path.join(system_dir, "vocab.json"))
        self.num_ids = [i for i, t in enumerate(self.labels) if t == "[NUM]"]
        d = self.cfg.get("decoder", {})
        self.max_repeat = int(d.get("runaway_max_repeat", 0))
        self.blank_penalty = float(d.get("blank_penalty", 0.0))
        self.greedy = greedy
        self.settings = domain_settings(self.cfg)
        cap = float(self.cfg.get("limits", {}).get("bible_mix_max", 0.3))
        for dom, s in self.settings.items():
            if not 0.0 <= float(s["bible_mix"]) <= cap:
                raise ValueError(f"{dom}: bible_mix {s['bible_mix']} outside [0, {cap}]")
        self.loaded = {"config_path": os.path.abspath(cfg_path), "settings": self.settings,
                       "num_ids": self.num_ids, "max_repeat": self.max_repeat, "blank_penalty": self.blank_penalty,
                       "frontend": self.cfg.get("frontend", {"pad_s": 0.0}),
                       "lm": {}}
        self.decs = {}
        self.stats = Counter()
        if greedy:
            return
        lms = {}
        for key in ("lm", "bible_lm"):
            fn = self.cfg.get(f"{key}_file")
            if not fn:
                continue
            p = os.path.join(system_dir, fn)
            got = sha256(p) if check_sha else None
            want = self.cfg.get(f"{key}_sha256")
            if check_sha and want and got != want:
                raise ValueError(f"{fn}: sha256 {got} != config {want}")
            lms[key] = NgramLM.load(p)
            self.loaded["lm"][key] = {"file": fn, "sha256": got}
        if self.cfg.get("lm_unit", "char") != "char":
            raise ValueError("decoder v2 supports char LMs only")
        for dom, s in self.settings.items():
            a, b, bt, mix = float(s["alpha"]), float(s["beta"]), float(s["beta_tone"]), float(s["bible_mix"])
            if b == 0 and bt != 0:
                raise ValueError("beta_tone needs beta != 0 (tone marks count beta_tone / beta units)")
            tu = bt / b if b else 1.0
            gen = CharLMT(lms["lm"], tone_unit=tu)
            if mix > 0:
                if "bible_lm" not in lms:
                    raise ValueError(f"{dom}: bible_mix > 0 needs bible_lm_file")
                adapter = ComboLM([gen, CharLMT(lms["bible_lm"], tone_unit=tu)], [1.0 - mix, mix], unit_of=0)
            else:
                adapter = gen
            if s["word_mark_bonus"]:
                adapter = WordBonusLM(adapter, s["word_mark_bonus"], alpha=a)
            self.decs[dom] = CTCDecoder(self.labels, self.blank, lm=adapter, alpha=a, beta=b, beam=d["beam"],
                                        token_min_logp=d["token_min_logp"], beam_prune_logp=d["beam_prune_logp"],
                                        max_cands=d["max_cands"])
            # read back what the decoder object actually holds (integrity: "settings actually loaded")
            self.loaded["settings"][dom] = dict(s, _decoder_alpha=self.decs[dom].alpha, _decoder_beta=self.decs[dom].beta,
                                                _tone_unit=tu, _beam=self.decs[dom].beam)

    def prep(self, logits) -> np.ndarray:
        x = np.asarray(logits).astype(np.float16).astype(np.float32)
        logp = log_softmax(x)
        if self.num_ids:
            am = logp.argmax(-1)
            nf = int(np.isin(am, self.num_ids).sum())
            if nf:
                self.stats["num_fold_clips"] += 1
                self.stats["num_fold_frames"] += nf
            logp[:, self.blank] = np.logaddexp.reduce(logp[:, [self.blank] + self.num_ids], axis=1)
            logp[:, self.num_ids] = -1e30
        if self.blank_penalty:
            logp[:, self.blank] -= self.blank_penalty
        return logp

    def __call__(self, logits, domain: str = "general") -> str:
        if domain not in DOMAINS:
            raise ValueError(f"unknown domain {domain}")
        self.stats[f"clips_{domain}"] += 1
        logp = self.prep(logits)
        if self.greedy:
            raw = greedy_decode(logp, self.labels, self.blank)
        else:
            dec = self.decs[domain]
            raw = dec.decode(logp)
            dec.lm.reset_cache(CACHE_MAX)
        text = collapse_loops(raw, self.max_repeat)
        if text != raw:
            self.stats["guard_firings"] += 1
        if not text:
            self.stats["empty_outputs"] += 1
        bon = self.settings[domain]["word_mark_bonus"]
        if bon:
            keys = {base_form(w) for w in bon}
            for w in text.split():
                bw = base_form(w)
                if bw in keys:
                    self.stats[f"word_{bw}_{domain}"] += 1
                    self.stats[f"word_{bw}_{domain}_marked"] += int(is_marked(w))
        return text
