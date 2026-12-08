"""Foundation-model registry and the generic per-nucleotide embedding adapter.

Every model is wrapped as an `Embedder`:
    emb = get_model("rnafm", device="cuda")
    tensors = emb.embed(["ACGUN..."], n_last=3)   # list of (len(seq), 3*D) float32 CPU tensors

The adapter:
  * upper-cases input and converts it to the model's alphabet (U or T);
  * tokenises one token per nucleotide and removes special tokens by id, not by position;
  * HARD-FAILS if the number of kept tokens != sequence length. This guards against the silent
    misalignment bug found earlier for RNA-FM (see RNA_CHANGES.md section 2);
  * returns the concatenation of the last `n_last` hidden states (hidden_states[0] = embeddings).
"""
import os

import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "..", "..", "configs", "models.yaml")
_ADAPTERS = {}  # key -> custom Embedder subclass (none needed so far)


def load_specs(path=CONFIG):
    with open(path) as fh:
        return yaml.safe_load(fh)


def register(key):
    def deco(cls):
        _ADAPTERS[key] = cls
        return cls
    return deco


class _ignore_optional_imports:
    """transformers refuses to load remote code that imports a missing package anywhere in the file,
    even inside a branch that is never taken (AIDO's flash-attention path). Drop those names from the
    import check while loading; the eager attention path used here never imports them."""

    def __init__(self, names):
        self.names = set(names)

    def __enter__(self):
        import transformers.dynamic_module_utils as dmu
        self.dmu, self.orig = dmu, dmu.get_imports
        dmu.get_imports = lambda f: [i for i in self.orig(f) if i.split(".")[0] not in self.names]

    def __exit__(self, *exc):
        self.dmu.get_imports = self.orig


def _add_compat_shims(model):
    """Remote code written for transformers 4.x on transformers 5.x: `get_head_mask` was removed.
    With head_mask=None the 4.x method returned [None] * num_layers; reproduce exactly that."""
    for m in model.modules():
        if not hasattr(m, "get_head_mask") and hasattr(m, "config"):
            def get_head_mask(head_mask, num_layers, *a, **k):
                if head_mask is not None:
                    raise NotImplementedError("head_mask not supported by shim")
                return [None] * num_layers
            m.get_head_mask = get_head_mask


def _repair_buffers(model):
    """transformers 5 builds models on the meta device; non-persistent buffers created in __init__
    are NOT restored from the checkpoint and stay as uninitialised memory unless the model code
    re-creates them (MultiMolecule's RotaryEmbedding does; the remote ports do not).
    Found 2026-11-11: structRFM position_ids and AIDO RoPE inv_freq were garbage after loading.
    Re-create them exactly as the model code's __init__ does:
      position_ids -> torch.arange(n).expand(1, -1)
      inv_freq     -> 1 / base ** (arange(0, dim, 2) / dim), base 10000 (RotaryEmbedding default)"""
    for name, mod in model.named_modules():
        for bname, buf in list(mod.named_buffers(recurse=False)):
            if bname == "position_ids":
                n = buf.shape[-1]
                mod.register_buffer(bname, torch.arange(n, device=buf.device).expand((1, -1)), persistent=False)
            elif bname == "inv_freq":
                rot_percent = getattr(model.config, "rotary_percent", 1.0)
                if rot_percent != 1.0 or getattr(model.config, "rotary_base", 10000) != 10000:
                    raise NotImplementedError(f"inv_freq repair not verified for {name}")
                dim = 2 * buf.shape[0]
                inv = 1.0 / (10000 ** (torch.arange(0, dim, 2, dtype=torch.float32, device=buf.device) / dim))
                mod.register_buffer(bname, inv, persistent=False)
            else:
                raise NotImplementedError(f"unknown non-persistent buffer {name}.{bname}; check before use")


class Embedder:
    def __init__(self, key, spec, device="cuda", dtype=torch.float32):
        from transformers import AutoModel, AutoTokenizer
        self.key, self.spec, self.device = key, spec, device
        repo = spec["hf"]
        if spec["loader"] == "multimolecule":
            import multimolecule  # noqa: F401  (registers model classes with transformers)
            self.tokenizer = AutoTokenizer.from_pretrained(repo)
            self.model = AutoModel.from_pretrained(repo)
        elif spec["loader"] == "remote":
            # trust_remote_code runs Python from the Hub repo; pinned to the reviewed commit
            rev = spec["revision"]
            self.tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=True, revision=rev)
            with _ignore_optional_imports({"flash_attn"}):
                self.model = AutoModel.from_pretrained(repo, trust_remote_code=True, revision=rev,
                                                       attn_implementation="eager")
            _add_compat_shims(self.model)
            _repair_buffers(self.model)
        else:
            raise ValueError(spec["loader"])
        self.model.to(device=device, dtype=dtype).eval()
        for p_ in self.model.parameters():
            p_.requires_grad_(False)
        self.revision = getattr(self.model.config, "_commit_hash", None)
        unk = self.tokenizer.unk_token_id
        self.special_ids = torch.tensor(sorted(i for i in self.tokenizer.all_special_ids if i != unk))
        with torch.no_grad():
            hs = self._forward(["ACGU"])
        self.n_states = len(hs)
        self.hidden = hs[-1].shape[-1]

    def to_alphabet(self, s):
        s = s.upper()
        if self.spec.get("iupac_to_n"):
            s = "".join(c if c in "ACGTUN" else "N" for c in s)
        return s.replace("U", "T") if self.spec["alphabet"] == "T" else s.replace("T", "U")

    def _tokenize(self, seqs):
        enc = self.tokenizer([self.to_alphabet(s) for s in seqs], add_special_tokens=True,
                             padding="longest", return_tensors="pt")
        ids, att = enc["input_ids"], enc["attention_mask"]
        keep = att.bool() & ~torch.isin(ids, self.special_ids)
        got = keep.sum(1).tolist()
        exp = [len(s) for s in seqs]
        if got != exp:
            bad = next(i for i, (g, e) in enumerate(zip(got, exp)) if g != e)
            raise ValueError(f"[{self.key}] tokenizer kept {got[bad]} tokens for a {exp[bad]}-nt sequence "
                             f"({seqs[bad][:40]}...). Not one token per nucleotide.")
        return ids, att, keep

    def _forward(self, seqs):
        ids, att, _ = self._tokenize(seqs)
        out = self.model(input_ids=ids.to(self.device), attention_mask=att.to(self.device),
                         output_hidden_states=True, return_dict=True)
        return out.hidden_states

    @torch.no_grad()
    def embed(self, seqs, n_last, batch=None):
        """Per-nucleotide embeddings. Inputs longer than the model's limit (spec `max_nt`) are tiled
        exactly like stock ARIES PLMWrapper.forward: tiles of max_nt starting every `step` positions
        (step = max_nt * 750 / 1022, i.e. stock's 750 for 1022), embeddings averaged where tiles overlap."""
        batch = batch or int(self.spec.get("embed_batch", 64))  # big models: smaller batches (GPU memory)
        max_nt = int(self.spec.get("max_nt", 1022))
        if all(len(s) < max_nt for s in seqs):
            return self._embed(seqs, n_last, batch)
        step = max_nt * 750 // 1022
        tiles, owner = [], []
        for i, s in enumerate(seqs):
            if len(s) < max_nt:
                tiles.append(s); owner.append((i, 0))
            else:
                start = 0
                while start < len(s):
                    tiles.append(s[start:start + max_nt]); owner.append((i, start))
                    start += step
        embs = self._embed(tiles, n_last, batch)
        acc = [None] * len(seqs)
        cnt = [None] * len(seqs)
        for (i, start), e in zip(owner, embs):
            if acc[i] is None:
                acc[i] = torch.zeros(len(seqs[i]), e.shape[1])
                cnt[i] = torch.zeros(len(seqs[i]), 1)
            acc[i][start:start + e.shape[0]] += e
            cnt[i][start:start + e.shape[0]] += 1
        return [a / c for a, c in zip(acc, cnt)]

    def _embed(self, seqs, n_last, batch=64):
        if n_last > self.n_states:
            raise ValueError(f"[{self.key}] n_last={n_last} > {self.n_states} hidden states")
        if any(len(s) > int(self.spec.get("max_nt", 1022)) for s in seqs):
            raise ValueError(f"[{self.key}] input longer than max_nt reached the model (tiling bug)")
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        out = [None] * len(seqs)
        for b in range(0, len(order), batch):
            idx = order[b:b + batch]
            sub = [seqs[i] for i in idx]
            ids, att, keep = self._tokenize(sub)
            o = self.model(input_ids=ids.to(self.device), attention_mask=att.to(self.device),
                           output_hidden_states=True, return_dict=True)
            h = torch.cat(o.hidden_states[-n_last:], dim=-1).float()
            keep = keep.to(h.device)
            for j, i in enumerate(idx):
                out[i] = h[j][keep[j]].cpu()
            del o, h
        return out


def get_model(key, device="cuda", specs=None):
    specs = specs or load_specs()
    if key not in specs:
        raise KeyError(f"unknown model {key}; known: {sorted(specs)}")
    cls = _ADAPTERS.get(key, Embedder)
    return cls(key, specs[key], device=device)
