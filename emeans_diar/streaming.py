"""
Real-time (streaming) speaker diarization pipeline for the live meeting demo.

Audio comes in as 16 kHz samples (any chunking). Three causal stages run incrementally:
  LiveNemotron  - official Nemotron-3-Diarization streaming API (speaker cache + FIFO), one chunk at a time
  LiveResNet    - WeSpeaker ResNet34 features on short blocks (cumulative-mean normalisation, 0.16 s look-ahead),
                  causal pooled embeddings e0 (window ends at the frame) and centred ones e9 (available 9 frames = 0.72 s later)
  LiveDiarizer  - slot-conditioned official-e-means diarizer re-run on a bounded window every Nemotron chunk,
                  provisional labels + bounded retroactive revision, permanent speaker ids (overlap matching + centroid bank)
Nothing is written to disk. All state lives in a LiveSession object.
"""
import time
import numpy as np
import torch
import torch.nn.functional as F
import librosa
from collections import defaultdict
from scipy.optimize import linear_sum_assignment

STEP = 0.08          # one frame = 80 ms
HOP = 160            # 10 ms mel hop


class LiveNemotron:
    """Feeds the official streaming API. push() returns a list of (n_frames x 8) probability arrays (80 ms frames)."""

    def __init__(self, model, processor, device, mode="low_latency"):
        self.m, self.p, self.dev = model, processor, device
        self.p.set_streaming_mode(mode)
        self.chunk_len, self.right = self.p._streaming_chunk_sizes
        self.reset()

    def reset(self):
        self.buf = np.zeros(0, np.float32); self.off = 0       # absolute sample index of buf[0]
        self.cursor = 0; self.first = True; self.cache = None; self.frames_out = 0

    @property
    def latency_s(self):                                          # input-buffer latency of the mode
        return (self.chunk_len + self.right) * STEP

    def _features(self, seg, first, last):
        """what Nemotron3DiarizationProcessor.__call__ does in streaming mode (re-implemented: the vendored processor file is
        written for another transformers version): centred windows only for the first chunk, trailing frames that reach past a
        non-final chunk are dropped, and the look-ahead frame count switches the model into streaming mode."""
        fe = self.p.feature_extractor
        inp = fe([seg], sampling_rate=16000, center=first, is_last_audio_chunk=last, return_tensors="pt")
        n = int(inp["attention_mask"].sum(-1).max())
        feats, mask = inp["input_features"][:, :n], inp["attention_mask"][:, :n]
        if not last and n != self.p.num_mel_frames_per_audio_chunk:
            raise ValueError(f"chunk has {n} mel frames, expected {self.p.num_mel_frames_per_audio_chunk}")
        kw = {"input_features": feats.to(self.dev), "attention_mask": mask.to(self.dev)}
        if not last: kw["num_lookahead_frames"] = self.right
        return kw

    def _run(self, seg, first, last):
        kw = self._features(seg, first, last)
        with torch.inference_mode():
            out = self.m(**kw, speaker_cache=self.cache, output_hidden_states=False)
        self.cache = out.speaker_cache
        p10 = out.logits[0].sigmoid().float().cpu().numpy()
        n = p10.shape[0] // 8
        return p10[: n * 8].reshape(n, 8, 8).mean(1)

    def push(self, x):
        self.buf = np.concatenate([self.buf, x]); res = []
        while True:
            start = 0 if self.first else self.p.audio_chunk_start(self.cursor)
            need = self.p.num_samples_first_audio_chunk if self.first else self.p.num_samples_per_audio_chunk
            if self.off + len(self.buf) < start + need: break
            seg = self.buf[start - self.off: start - self.off + need]
            res.append(self._run(seg, self.first, False)); self.frames_out += res[-1].shape[0]
            self.cursor += self.p.num_mel_frames_per_step; self.first = False
            keep = self.p.audio_chunk_start(self.cursor) - self.off
            if keep > 0: self.buf = self.buf[keep:]; self.off += keep
        return res

    def flush(self):
        if self.first and len(self.buf) < 1600: return []
        start = 0 if self.first else self.p.audio_chunk_start(self.cursor)
        seg = self.buf[max(0, start - self.off):]
        if len(seg) < 800: return []
        try:
            r = self._run(seg, self.first, True)
        except Exception:
            return []
        self.frames_out += r.shape[0]; return [r]


class LiveResNet:
    """Causal ResNet embeddings. push() returns (new e0 rows, new e9 rows) as numpy arrays; the e9 of frame f appears once
    frame f+9 exists (0.72 s later). Output frame i is aligned with Nemotron frame i."""

    BLOCK, LEFT, RIGHT, CMN_MIN, WIN, LOOK = 32, 160, 16, 20, 19, 9

    def __init__(self, engine):
        self.e = engine; self.dev = engine.device; self.reset()

    def reset(self):
        self.wav = np.zeros(0, np.float32); self.wav_off = 0; self.n_mel = 0; self.csum = np.zeros(80, np.float64)
        self.mel_norm = np.zeros((self.LEFT, 80), np.float32); self.mn_off = 0     # zero history before the stream (as in the offline code); mn_off = padded index of mel_norm[0]
        self.n_blocks = 0; self.frames = []                          # GPU vectors (2560,) per 80 ms frame (last ones only)
        self.f_total = 0; self.first_frame = None; self.n_e0 = 0; self.n_e9 = 0

    def _mel_new(self):
        total = self.wav_off + len(self.wav)
        have = 0 if total < 512 else (total - 512) // HOP + 1     # librosa frames need the full n_fft=512 samples (window 400 centred inside)
        if have <= self.n_mel: return
        a, b = self.n_mel, have
        s0 = a * HOP - 1 if a > 0 else 0
        seg = self.wav[s0 - self.wav_off: (b - 1) * HOP + 512 - self.wav_off]
        pre = (seg[1:] - 0.97 * seg[:-1]) if a > 0 else np.append(seg[0], seg[1:] - 0.97 * seg[:-1])
        stft = librosa.stft(pre * 32768.0, n_fft=512, hop_length=HOP, win_length=400, window="hann", center=False)
        mel = np.log(np.maximum(self.e.mel_basis_80 @ (np.abs(stft) ** 2), 1e-10)).T.astype(np.float32)
        cs = self.csum + np.cumsum(mel.astype(np.float64), axis=0)
        n = np.maximum(np.arange(a + 1, b + 1), self.CMN_MIN)[:, None]
        self.csum = cs[-1]; self.mel_norm = np.concatenate([self.mel_norm, (mel - cs / n).astype(np.float32)]); self.n_mel = b
        keep = self.n_mel * HOP - 1 - self.wav_off
        if keep > 0: self.wav = self.wav[keep:]; self.wav_off += keep

    def _blocks(self, flush):
        out = []
        while True:
            j = self.n_blocks; end = j * self.BLOCK + self.BLOCK + self.RIGHT       # mel frames needed (in unpadded index)
            if self.n_mel < end and not flush: break
            if flush and j * self.BLOCK >= self.n_mel: break
            i0 = j * self.BLOCK - self.mn_off; win = self.mel_norm[i0: i0 + self.LEFT + self.BLOCK + self.RIGHT]
            if len(win) < self.LEFT + self.BLOCK + self.RIGHT:
                win = np.concatenate([win, np.zeros((self.LEFT + self.BLOCK + self.RIGHT - len(win), 80), np.float32)])
            out.append(win); self.n_blocks += 1
        if not out: return None
        drop = self.n_blocks * self.BLOCK - self.mn_off
        if drop > 0: self.mel_norm = self.mel_norm[drop:]; self.mn_off += drop
        x = torch.from_numpy(np.stack(out)).to(self.dev).permute(0, 2, 1).unsqueeze(1)
        with torch.inference_mode():
            r = self.e.resnet; o = F.relu(r.bn1(r.conv1(x))); o = r.layer4(r.layer3(r.layer2(r.layer1(o))))
            o = o.reshape(o.shape[0], 2560, -1)[:, :, self.LEFT // 8: self.LEFT // 8 + self.BLOCK // 8]
            return o.permute(0, 2, 1).reshape(-1, 2560)               # (frames, 2560)

    def _pool(self, rows_f, look):
        """stats pooling for absolute frame indices rows_f over [f-(WIN-1-look), f+look], replicate padding at the edges"""
        base = self.f_total - len(self.frames)                         # absolute index of self.frames[0]
        last = self.f_total - 1; idx = []
        for f in rows_f:
            w = np.clip(np.arange(f - (self.WIN - 1 - look), f + look + 1), 0, last)
            idx.append(w)
        idx = np.array(idx)
        pool = torch.stack([self.first_frame] + self.frames)           # index 0 -> absolute frame 0 only if base == 0; handled below
        pos = np.clip(np.where(idx == 0, 0, idx - base + 1), 0, len(pool) - 1)   # frame 0 stored separately (replicate padding); clip = never index out of range
        W = pool[torch.from_numpy(pos).to(self.dev)]                   # (n, WIN, 2560)
        stats = torch.cat([W.mean(1), torch.sqrt(torch.var(W, dim=1) + 1e-7)], dim=-1)
        with torch.inference_mode():
            return F.normalize(self.e.resnet.seg_1(stats), p=2, dim=-1).cpu().numpy()

    def push(self, x, flush=False):
        self.wav = np.concatenate([self.wav, x]); self._mel_new()
        fm = self._blocks(flush)
        if fm is None: return np.zeros((0, 256), np.float32), np.zeros((0, 256), np.float32)
        for v in fm:
            if self.first_frame is None: self.first_frame = v
            self.frames.append(v); self.f_total += 1
        new0 = list(range(self.n_e0, self.f_total)); e0 = self._pool(new0, 0); self.n_e0 = self.f_total
        top = self.f_total - 1 if flush else self.f_total - 1 - self.LOOK        # e9[f] needs frame f+9 (or the stream end)
        new9 = list(range(self.n_e9, top + 1)); e9 = self._pool(new9, self.LOOK) if new9 else np.zeros((0, 256), np.float32)
        self.n_e9 = max(self.n_e9, top + 1)
        if len(self.frames) > 80: self.frames = self.frames[-80:]       # trim only AFTER pooling: a coalesced backlog adds many frames at once
        return e0, e9

    def flush(self):
        return self.push(np.zeros(0, np.float32), flush=True)


class Projector:
    """Stable 2-D view of the embeddings: PCA on recent active frames, re-fitted every few seconds, rotation-aligned to the previous basis."""

    def __init__(self): self.mean = None; self.comp = None; self.mu = None; self.sd = None

    def fit(self, X):
        if len(X) < 12: return False
        m = X.mean(0); U, S, Vt = np.linalg.svd(X - m, full_matrices=False); comp = Vt[:2]
        if self.comp is not None:                                      # keep orientation: rotate the new axes onto the old ones (Procrustes)
            u, _, vt = np.linalg.svd(self.comp @ comp.T); comp = (u @ vt) @ comp
        Z = (X - m) @ comp.T; mu = Z.mean(0); sd = max(float(Z.std(0).max()) * 3.2, 1e-6)
        self.mean, self.comp, self.mu, self.sd = m, comp, mu, sd; return True

    def __call__(self, X):
        if self.comp is None: return np.zeros((len(X), 2), np.float32)
        return np.round(((X - self.mean) @ self.comp.T - self.mu) / self.sd, 3)


class LiveDiarizer:
    def __init__(self, diarizer_cls, window_s=90.0, horizon_s=10.0, refit_every=1,
                 slot_cos=0.45, global_cos=0.52, unsplit_cos=0.25, cos_merge_cross=0.62, use_centred=True):
        self.cls, self.W, self.H = diarizer_cls, int(window_s / STEP), int(horizon_s / STEP)
        self.use_centred = use_centred
        self.refit_every, self.slot_cos = refit_every, slot_cos
        self.global_cos, self.unsplit_cos, self.cos_merge_cross = global_cos, unsplit_cos, cos_merge_cross
        self.reset()

    def reset(self):
        self.probs, self.e0, self.e9 = [], [], []
        self.cur, self.sent = [], 0
        self.next_gid = 0; self.bank = {}; self.slot_ids = {}
        self.bank_sum = {}; self.bank_cnt = {}; self.bank_frozen_ptr = 0
        self.ever_used_slots = set()
        self.n_refit = 0; self.proj = Projector(); self.last_proj_fit = -10 ** 9; self.gtime = {}
        self.dia = self.cls(stride_ms=80, cos_merge_cross=2.0); self.dia.force_saturated = False
        self.refit_ms = 0.0; self.skipped = 0; self.events = []

    def tau(self): return min(len(self.probs), len(self.e0))

    def embedding(self, lo, hi):
        """X[f] = centred embedding if it exists (the retroactive correction), else the causal one"""
        n9 = len(self.e9) if self.use_centred else 0
        return np.stack([self.e9[f] if f < n9 else self.e0[f] for f in range(lo, hi)]) if hi > lo else np.zeros((0, 256), np.float32)

    def _update_frozen_bank(self, frozen_hi):
        if frozen_hi <= self.bank_frozen_ptr:
            return
        lo = self.bank_frozen_ptr
        X_fr = self.embedding(lo, frozen_hi)
        for idx, f in enumerate(range(lo, frozen_hi)):
            labs = self.cur[f]
            if len(labs) == 1:
                g = labs[0]
                emb = X_fr[idx].astype(np.float64)
                if g in self.bank and float(emb @ self.bank[g]) >= 0.35:
                    self.bank_sum[g] = self.bank_sum.get(g, self.bank[g].astype(np.float64) * 5.0) + emb
                    self.bank_cnt[g] = self.bank_cnt.get(g, 5.0) + 1.0
                    vec = self.bank_sum[g]
                    self.bank[g] = (vec / (np.linalg.norm(vec) + 1e-9)).astype(np.float32)
        self.bank_frozen_ptr = frozen_hi

    def refit(self):
        """re-cluster the bounded window with Slot-Anchored Persistent Speaker Memory; returns (changed: {f: labels}, tau)"""
        tau = self.tau()
        if tau < 20: return {}, tau
        lo = max(0, tau - self.W); t0 = time.perf_counter()
        X = self.embedding(lo, tau); P = np.asarray(self.probs[lo:tau], np.float32)

        fps = 1.0 / STEP
        min_slot_f = max(int(self.dia.min_slot_sec * fps), max(2, int(round(self.dia.hysteresis_sec * fps))) + 2)
        used_now = np.where((P > self.dia.act_thr).sum(axis=0) >= min_slot_f)[0]
        self.ever_used_slots.update(used_now.tolist())
        win_sat = len(used_now) >= self.dia.sat_slots
        sess_sat = len(self.ever_used_slots) >= self.dia.sat_slots
        if win_sat:
            self.dia.force_saturated = True
        self.dia.cos_merge_cross = self.cos_merge_cross if self.dia.force_saturated else 2.0

        lab, _, _, _ = self.dia.fit_predict(X, P)
        cents, tags = self.dia.last_cents, self.dia.last_tags
        locs = sorted({l for ls in lab for l in ls})
        sat_now = self.dia.force_saturated or self.dia.last_saturated

        loc_frames = defaultdict(list)
        cooc_loc = defaultdict(set)
        loc_cnt = defaultdict(int)
        for idx_f, ls in enumerate(lab):
            for l in ls:
                loc_cnt[l] += 1
            if len(ls) == 1:
                loc_frames[ls[0]].append(idx_f)
            elif len(ls) > 1:
                for a in ls:
                    for b in ls:
                        if a != b:
                            cooc_loc[a].add(b)

        loc_cent = {}
        for l in locs:
            if loc_frames[l]:
                vec = X[loc_frames[l]].mean(axis=0).astype(np.float64)
            else:
                vec = cents[l].astype(np.float64)
            loc_cent[l] = (vec / (np.linalg.norm(vec) + 1e-9)).astype(np.float32)

        mapping = {}
        for s_ in sorted({int(tags[l]) for l in locs}):
            ls_ = [l for l in locs if int(tags[l]) == s_]
            reg = self.slot_ids.setdefault(s_, [])
            C = np.stack([loc_cent[l] for l in ls_])
            if reg:
                Mx = C @ np.stack([self.bank[g] for g in reg]).T; used_loc = set()
                for r, c in zip(*linear_sum_assignment(-Mx)):
                    if Mx[r, c] >= self.slot_cos:
                        mapping[ls_[r]] = reg[c]; used_loc.add(r)
                if len(ls_) == 1 and not used_loc:
                    best_c = int(np.argmax(Mx[0]))
                    if (not sess_sat) or (Mx[0, best_c] >= self.unsplit_cos) or (len(loc_frames[ls_[0]]) < min_slot_f):
                        mapping[ls_[0]] = reg[best_c]

        if (sat_now or sess_sat) and self.bank:
            unmatched = sorted([l for l in locs if l not in mapping], key=lambda l: -loc_cnt[l])
            for l in unmatched:
                c_vec = loc_cent[l]
                forbidden = {mapping[b] for b in cooc_loc[l] if b in mapping}
                best_g, best_sim = None, -1.0
                for g, bg in self.bank.items():
                    if g in forbidden:
                        continue
                    sim = float(c_vec @ bg)
                    if sim > best_sim:
                        best_sim, best_g = sim, g
                if best_g is not None and best_sim >= self.global_cos:
                    mapping[l] = best_g
                    s_ = int(tags[l])
                    if best_g not in self.slot_ids.setdefault(s_, []):
                        self.slot_ids[s_].append(best_g)

        for l in locs:
            if l not in mapping:
                s_ = int(tags[l])
                c_vec = loc_cent[l]
                reg = self.slot_ids.setdefault(s_, [])
                if reg and len(loc_frames[l]) < min_slot_f:
                    mapping[l] = max(reg, key=lambda g: float(c_vec @ self.bank[g]))
                    continue
                g = self.next_gid; self.next_gid += 1
                reg.append(g)
                mapping[l] = g
                self.bank[g] = c_vec
                self.bank_sum[g] = c_vec.astype(np.float64) * 5.0
                self.bank_cnt[g] = 5.0
                self.events.append((tau, 'new', s_))

        self.dia.force_saturated = sat_now
        frozen = max(lo, tau - self.H); changed = {}
        while len(self.cur) < tau: self.cur.append([])
        for f in range(frozen, tau):
            new = sorted({mapping[l] for l in lab[f - lo]})
            if f >= self.sent or new != self.cur[f]: changed[f] = new
            self.cur[f] = new
        self._update_frozen_bank(frozen)
        self.refit_ms = 1000 * (time.perf_counter() - t0); self.n_refit += 1
        return changed, tau


class LiveSession:
    """audio in -> JSON-able update messages out. Single-threaded; call feed() from one worker thread."""

    def __init__(self, nem, res, diarizer_cls, mode="low_latency", **ld_kw):
        self.nem, self.res = nem, res
        self.nem.reset(); self.res.reset(); self.nem.p.set_streaming_mode(mode); self.nem.chunk_len, self.nem.right = self.nem.p._streaming_chunk_sizes
        self.ld = LiveDiarizer(diarizer_cls, **ld_kw); self.samples = 0; self.t0 = time.perf_counter(); self.last_reproj = -1e9
        self.pend_probs = []; self.msgs_sent = 0

    def feed(self, pcm_i16: bytes | None, flush=False):
        t_in = time.perf_counter()
        if pcm_i16:
            x = np.frombuffer(pcm_i16, dtype="<i2").astype(np.float32) / 32768.0; self.samples += len(x)
            for p in self.nem.push(x): self.ld.probs.extend(p)
            e0, e9 = self.res.push(x)
        else:
            for p in self.nem.flush(): self.ld.probs.extend(p)
            e0, e9 = self.res.flush()
        self.ld.e0.extend(e0); self.ld.e9.extend(e9)
        tau = self.ld.tau()
        if tau - self.ld.sent < 1 and not flush: return []
        if self.ld.n_refit and (tau - self.ld.sent) < self.nem.chunk_len and not flush: return []      # refit once per Nemotron chunk
        changed, tau = self.ld.refit()
        if tau < 20 or len(self.ld.cur) < tau: return []
        ld = self.ld; new_frames = list(range(ld.sent, tau))
        # projection (refit every ~3 s of stream, aligned to the previous basis)
        reproj = None
        act = [f for f in range(max(0, tau - 800), tau) if ld.cur[f]]
        if tau - ld.last_proj_fit >= 38 and len(act) >= 12:
            if ld.proj.fit(ld.embedding(act[0], tau)[[f - act[0] for f in act]]):
                ld.last_proj_fit = tau; lo = max(0, tau - 1500); reproj = [[f, *map(float, xy)] for f, xy in zip(range(lo, tau), ld.proj(ld.embedding(lo, tau)))]
        xy_new = ld.proj(ld.embedding(ld.sent, tau)) if new_frames else []
        new = [[f, float(xy_new[i][0]), float(xy_new[i][1]), ld.cur[f], round(float(ld.probs[f].max()), 2)] for i, f in enumerate(new_frames)]
        rev = [[f, l] for f, l in changed.items() if f < ld.sent]
        cent = {int(g): [float(v) for v in ld.proj(c[None])[0]] for g, c in ld.bank.items()} if ld.proj.comp is not None else {}
        ld.sent = tau
        audio_end = self.samples / 16000.0
        msg = {"type": "update", "tau": tau, "frame_end_t": round(tau * STEP, 3), "audio_t": round(audio_end, 3), "new": new, "rev": rev, "cent": cent,
               "nspk": len(ld.bank), "refit_ms": round(ld.refit_ms, 1), "proc_ms": round(1000 * (time.perf_counter() - t_in), 1)}
        if reproj is not None: msg["reproj"] = reproj
        self.msgs_sent += 1
        return [msg]
