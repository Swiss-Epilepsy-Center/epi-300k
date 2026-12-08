"""Model adapters for the public benchmark: every model reads the same standardized cache
(X (N,C,T) at sf, coords, ch_names) and does its own input transform.

Unchanged from the evaluation code behind the paper, with three changes: weights are downloaded from the Hugging Face Hub at the
exact revisions used (identical sha256 to the files we ran); EPI models load through epi_eeg
(embeddings verified equal to the original model class to <1e-6); fine-tuning hooks and experimental
readouts not used in the paper are removed.
"""
import os, sys, re, copy, types as _types
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HUB = {   # repo, revision (commit) and file of every comparator checkpoint
    "reve":           ("brain-bzh/reve-base", "33841986f6cc1438d9dcdbca5a2137d60f6007d9"),
    "reve_positions": ("brain-bzh/reve-positions", "befa5b57a455b77cf302daf610c2e9ed8140bace"),
    "biot":           ("braindecode/biot-pretrained-six-datasets-18chs", "ea9660f7ff925c551c56142a0f469ed75eef861d", "pytorch_model.bin"),
    "labram":         ("braindecode/labram-pretrained", "c644177b77f70f46705897482d5e47f91bdcdc3a", "pytorch_model.bin"),
    "eegpt":          ("braindecode/eegpt-pretrained", "219dd7b2d1e294007ea88b0a4dfec73b90bd2b6e", "pytorch_model.bin"),
    "cbramod":        ("weighting666/CBraMod", "500543c7e30bda1b22bfd51a49301b238dee21fd", "pretrained_weights.pth"),
}


def _hub_file(kind):
    from huggingface_hub import hf_hub_download
    repo, rev, fn = HUB[kind]
    return hf_hub_download(repo, fn, revision=rev)


# ---------------- REVE (loaded through its own Hugging Face code) ----------------
_PB = None
def _pos_bank():
    """REVE position bank with UPPERCASE electrode names, as in the paper's evaluation (525 names).
    The Hub bank stores some names in mixed case (e.g. 'FCz'); names are looked up uppercased."""
    global _PB
    if _PB is None:
        from transformers import AutoModel
        pb = AutoModel.from_pretrained(HUB["reve_positions"][0], revision=HUB["reve_positions"][1], trust_remote_code=True).eval()
        pb.upper = {}
        for k, i in pb.mapping.items(): pb.upper.setdefault(k.upper(), i)
        _PB = pb
    return _PB


def reve_positions(names):
    """(1, C, 3) REVE positions for electrode names (uppercased; all must be in the bank)."""
    pb = _pos_bank()
    return pb.embedding[[pb.upper[str(c).upper()] for c in names]].unsqueeze(0).detach().float().cuda()


def load_reve():
    from transformers import AutoModel
    m = AutoModel.from_pretrained(HUB["reve"][0], revision=HUB["reve"][1], trust_remote_code=True)
    return m.cuda().eval(), _pos_bank()


def reve_embed(model, pos19, X, idx=None, sf_in=120, bs=16):   # (N,C,T@sf_in) -> (N,512)
    pos = pos19 if idx is None else pos19[:, idx]
    if abs(float(sf_in) - 200.0) > 1e-6:                        # REVE pretrained @200Hz. PROPER anti-aliased polyphase
        from scipy.signal import resample_poly                  # resample (not linear interp -> no aliasing on downsample).
        X = resample_poly(np.asarray(X, dtype=np.float32), 200, int(round(sf_in)), axis=-1).astype(np.float32)
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).float().cuda()
        if idx is not None: xb = xb[:, idx]
        if xb.shape[2] < 200:                                  # patch_size floor (short length-sweep crops)
            xb = F.pad(xb, (0, 200 - xb.shape[2]))
        with torch.no_grad():
            o = model(xb, pos.expand(xb.shape[0], -1, -1)); out.append(model.attention_pooling(o).cpu().numpy())
    return np.concatenate(out)


# ---------------- channel sets ----------------
def usable_indices(kind, coords, ch_names):
    """Channels a model KIND can place, WITHOUT loading weights.
    ci: any electrode with a valid 3D coord (geometric PE -> any position, incl
    novel/iEEG). reve: electrode NAME must be in the 525-name pos_bank vocab."""
    if kind == "ci":
        return [i for i in range(len(ch_names)) if np.linalg.norm(coords[i]) > 0.5]
    if kind == "reve":
        mp = _pos_bank().upper
        return [i for i in range(len(ch_names)) if str(ch_names[i]).upper() in mp]
    raise ValueError(f"unknown adapter kind {kind}")


def shared_channels(coords, ch_names, kinds=("ci", "reve")):
    """Intersection of usable channels across model kinds -> apples-to-apples set."""
    sets = [set(usable_indices(k, coords, ch_names)) for k in kinds]
    return sorted(set.intersection(*sets)) if sets else []


class Adapter:
    """A model wrapper. prepare() is called once per (dataset, crop) and may cache;
    embed(idx) returns (N,D) for the full montage (idx=None) or a channel subset
    (indices into the prepared X)."""
    name = "base"; kind = "base"; needs_reembed = True; min_seconds = 0.0
    def usable(self, coords, ch_names): return usable_indices(self.kind, coords, ch_names)
    def prepare(self, X, coords, ch_names, sf): raise NotImplementedError
    def embed(self, idx=None): raise NotImplementedError


class CIAdapter(Adapter):
    """EPI-250K / EPI-300K: each electrode encoded at its own coordinate, then channel mean."""
    kind = "ci"; needs_reembed = False
    def __init__(self, model="epi-300k", name="ci"):
        from epi_eeg import load_model
        self.m = load_model(model); self.name = name; self.dim = self.m.final_dim
    def prepare(self, X, coords, ch_names, sf):
        if abs(float(sf) - 250.0) > 1e-6:                    # pretrained @250Hz and the model crops/pads in
            from scipy.signal import resample_poly           # SAMPLES, so an off-rate cache warps frequency
            X = resample_poly(np.asarray(X, dtype=np.float32), 250, int(round(sf)),
                              axis=-1).astype(np.float32)    # (tusl is cached @256 -> 2.4% warp without this)
            print(f"[ci] resampled {sf} -> 250 Hz, T={X.shape[-1]}", flush=True)
        self._E = self.m.embed_electrodes(np.asarray(X, dtype=np.float32), coords, batch_size=24, pool=False)  # (N,C,D)
    def embed(self, idx=None):
        E = self._E if idx is None else self._E[:, idx]      # (N,C,D)
        return E.mean(1)                                     # channel mean-pool


class ReveAdapter(Adapter):
    kind = "reve"; needs_reembed = True; dim = 512
    def __init__(self, name="reve"):
        self.model, self.pb = load_reve(); self.name = name
    def prepare(self, X, coords, ch_names, sf):
        self._X, self._sf = X, sf
        self._pos = reve_positions(ch_names)
    def embed(self, idx=None):
        return reve_embed(self.model, self._pos, self._X, idx=idx, sf_in=self._sf)


# ── External competitor adapters (BIOT / LaBraM / CBraMod / EEGPT) ──────────────
# Model code vendored under evaluation/vendor/<kind>/. Each resamples the cache to the
# model's native rate, maps electrode NAMES to the model's vocab (labram/eegpt) or feeds
# channels in order (biot/cbramod), forwards, pools.
_LABRAM_IDX = {"FP1":0,"FP2":2,"F3":17,"F4":21,"C3":39,"C4":43,"P3":61,"P4":65,
               "O1":80,"O2":82,"F7":15,"F8":23,"T3":37,"T4":45,"T5":59,"T6":67,
               "FZ":19,"CZ":41,"PZ":63}
_ALIAS = {"T3":"T7","T4":"T8","T5":"P7","T6":"P8"}   # old->new 10-20 names

def _cnorm(c):
    return str(c).upper().replace("EEG","").replace("-REF","").replace("-LE","").replace(".","").replace(" ","").strip()

def _resample_np(X, sf_in, sf_out):
    if abs(float(sf_in)-float(sf_out)) < 1e-6: return np.ascontiguousarray(X)
    t = torch.from_numpy(np.ascontiguousarray(X)).float()
    T2 = max(8, int(round(X.shape[-1]*sf_out/sf_in)))
    return F.interpolate(t, size=T2, mode="linear", align_corners=False).numpy()

def _to_patches(X, ps=200):                                   # (N,C,T)->(N,C,P,ps)
    P = X.shape[-1]//ps
    return np.ascontiguousarray(X[..., :P*ps]).reshape(X.shape[0], X.shape[1], P, ps)

def _load_comp_ckpt(model, path, prefix=""):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd: sd = sd["state_dict"]
    if prefix: sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
    msd = model.state_dict()
    model.load_state_dict({k: v for k, v in sd.items() if k not in msd or msd[k].shape == v.shape}, strict=False)

class CompetitorAdapter(Adapter):
    needs_reembed = True
    def __init__(self, kind, name=None):
        self.kind = kind; self.name = name or kind; self.vocab = None
        if kind == "biot":
            from .vendor.biot.model import BIOTEncoder
            torch.manual_seed(0)   # checkpoint has 18 channel tokens, the model 19: channel_tokens stays at random init
            m = BIOTEncoder(emb_size=256, heads=8, depth=4, n_channels=19, n_fft=200, hop_length=100)
            _load_comp_ckpt(m, _hub_file("biot"), prefix="encoder.")
            self.sf, self.dim = 200, 256
        elif kind == "labram":
            from .vendor.labram.model import NeuralTransformer
            m = NeuralTransformer(EEG_size=2000, patch_size=200, embed_dim=200, depth=12, num_heads=10,
                                  mlp_ratio=4.0, num_classes=200, qkv_bias=False, init_values=0.1, use_mean_pooling=True)
            ck = torch.load(_hub_file("labram"), map_location="cpu", weights_only=False)
            rmp = {"position_embedding":"pos_embed","temporal_embedding":"time_embed","patch_embed.temporal_conv.":"patch_embed."}
            def _rk(k):
                for o, n in rmp.items(): k = k.replace(o, n)
                k = re.sub(r"(blocks\.\d+\.mlp)\.0\.", r"\1.fc1.", k); return re.sub(r"(blocks\.\d+\.mlp)\.2\.", r"\1.fc2.", k)
            ck = {_rk(k): v for k, v in ck.items()}; msd = m.state_dict()
            m.load_state_dict({k: v for k, v in ck.items() if k not in msd or msd[k].shape == v.shape}, strict=False)
            self.sf, self.dim, self.vocab = 200, 200, _LABRAM_IDX
        elif kind == "cbramod":
            from .vendor.cbramod.model import CBraMod
            m = CBraMod(in_dim=200, out_dim=200, d_model=200, dim_ffn=800, n_layer=12, n_head=8)
            _load_comp_ckpt(m, _hub_file("cbramod"))
            self.sf, self.dim = 200, 200
        elif kind == "eegpt":
            from .vendor.eegpt.model import EEGTransformer, CHANNEL_DICT
            m = EEGTransformer(img_size=(64,1000), patch_size=64, patch_stride=32, embed_dim=512, depth=8, num_heads=8, embed_num=4)
            _load_comp_ckpt(m, _hub_file("eegpt"), prefix="target_encoder.")
            self.sf, self.dim, self.vocab = 256, 512, CHANNEL_DICT
        else:
            raise ValueError(f"competitor kind {kind}")
        self.m = m.eval().cuda()
    def usable(self, coords, ch):
        if self.kind == "biot":                               # channel_tokens has only 19 slots -> cap at 19
            nm = [_cnorm(c) for c in ch]                       # prefer the standard 10-20 names (public_eval CH19)
            std = [i for i, n in enumerate(nm) if (_ALIAS.get(n, n) in _LABRAM_IDX or n in _LABRAM_IDX)]
            if len(std) >= 8: return std[:19]
            return [i for i in range(len(ch)) if np.linalg.norm(coords[i]) > 0.5][:19]
        if self.vocab is None:                                # order-based: any real-coord electrode
            return [i for i in range(len(ch)) if np.linalg.norm(coords[i]) > 0.5]
        nm = [_cnorm(c) for c in ch]
        return [i for i, n in enumerate(nm) if (_ALIAS.get(n, n) in self.vocab or n in self.vocab)]
    def prepare(self, X, coords, ch, sf):
        self._X = X; self._ch = list(ch); self._sf = float(sf)
    def _ids(self, ch):
        nm = [_cnorm(c) for c in ch]
        return [self.vocab[_ALIAS.get(n, n)] if _ALIAS.get(n, n) in self.vocab else self.vocab[n] for n in nm]
    def embed(self, idx=None):
        X = self._X if idx is None else self._X[:, idx]
        ch = self._ch if idx is None else [self._ch[i] for i in idx]
        Xr = _resample_np(X, self._sf, self.sf)
        cid = None
        if self.vocab is not None:
            ids = self._ids(ch)
            cid = (torch.tensor([0]+[i+1 for i in ids], dtype=torch.long, device="cuda") if self.kind == "labram"
                   else torch.tensor(ids, dtype=torch.long, device="cuda"))
        out = []
        with torch.no_grad():
            for i in range(0, len(Xr), 64):
                xb = torch.from_numpy(np.ascontiguousarray(Xr[i:i+64])).float().cuda()
                if self.kind == "biot":
                    z = self.m(xb)
                elif self.kind == "cbramod":
                    z = self.m(torch.from_numpy(_to_patches(Xr[i:i+64], 200)).float().cuda()).mean(dim=(1, 2))
                elif self.kind == "labram":
                    o = self.m.forward_features(torch.from_numpy(_to_patches(Xr[i:i+64], 200)).float().cuda(),
                                                input_chans=cid, return_patch_tokens=True)
                    z = o.mean(1) if o.dim() == 3 else o
                else:                                          # eegpt @256, trim to mult of 32
                    Tt = (xb.shape[2]//32)*32; z = self.m(xb[:, :, :Tt], chan_ids=cid).mean(dim=(1, 2))
                out.append(z.float().cpu().numpy())
        return np.concatenate(out, 0)


# ── BENDR / EEG-DINO / NeuroLM (fixed 19-channel montage; supplement only) ─────────
# Their code has no licence (BENDR, EEG-DINO) or ships with its own repository, so it is not
# vendored: set EPI_EXTRA_WEIGHTS to a directory laid out as
#   bendr/bendr_full.bin       BENDR weights (github.com/SPOClab-ca/BENDR releases)
#   bendr_code/                baseline/bendr of EEG-FM-Bench (github.com/xw1216/EEG-FM-Bench)
#   eeg-dino/                  huggingface.co/eegdino/EEG-DINO (models/ + pre-trained-models/model_EEG_DINO_S.pt)
#   neurolm/                   github.com/935963004/NeuroLM with checkpoints/VQ.pt
_W = Path(os.environ.get("EPI_EXTRA_WEIGHTS", "competitor_weights"))
CH19 = ['Fp1','Fp2','F3','F4','C3','C4','P3','P4','O1','O2','F7','F8','T3','T4','T5','T6','Fz','Cz','Pz']
_CH19U = [c.upper() for c in CH19]
def _ch19_order(ch):
    nm = {}
    for i,c in enumerate(ch):
        n=_cnorm(c); n=_ALIAS.get(n,n); nm.setdefault(n,i)
    idx=[]
    for c in _CH19U:
        cc=_ALIAS.get(c,c)
        if cc in nm: idx.append(nm[cc])
        elif c in nm: idx.append(nm[c])
        else: return None
    return idx
def load_bendr(dev):
    base=_W/'bendr_code'
    for _p in ['model','model.trainable','model.configuratron','model.data','model.metrics','model.transforms']:
        full=f'baseline.bendr.{_p}'
        if full not in sys.modules:
            mm=_types.ModuleType(full); mm.__path__=[str(base/_p.replace('.','/'))]; mm.__package__=full; sys.modules[full]=mm
    from baseline.bendr.model.trainable.layers import ConvEncoderBENDR, BENDRContextualizer
    enc=ConvEncoderBENDR(in_features=20, encoder_h=512); ctx=BENDRContextualizer(in_features=512, hidden_feedforward=3076, heads=8, layers=8)
    ck=torch.load(_W/'bendr/bendr_full.bin', map_location='cpu', weights_only=False)
    enc.load_state_dict(ck['encoder_state_dict'], strict=False)
    csd=ck['contextualizer_state_dict']; msd=ctx.state_dict(); fixed={}
    for k,v in csd.items():
        k2=k.replace('input_conditioning.3.','input_conditioning.4.')
        if k2 in msd and msd[k2].dim()==3 and v.dim()==2: v=v.unsqueeze(-1)
        fixed[k2]=v
    ctx.load_state_dict({k:v for k,v in fixed.items() if k not in msd or msd[k].shape==v.shape}, strict=False)
    enc.eval().to(dev); ctx.eval().to(dev)
    def embed(x):
        x=F.pad(x,(0,0,0,1)); h=ctx(enc(x))
        if isinstance(h,tuple): h=h[0]
        return h.mean(dim=-1)
    return embed
def load_dino(dev):
    dp=_W/'eeg-dino'; sys.path.insert(0,str(dp))
    for mn in ['monai','monai.networks','monai.networks.nets','monai.networks.nets.swin_unetr']:
        if mn not in sys.modules: sys.modules[mn]=_types.ModuleType(mn)
    from models.eeg_encoder import EEGEncoder
    from types import SimpleNamespace
    args=SimpleNamespace(feature_size=200,num_heads=8,dim_feedforward=512,num_layers=12,num_global_tokens=1,global_token_layer=1)
    m=EEGEncoder(args); ck=torch.load(dp/'pre-trained-models/model_EEG_DINO_S.pt',map_location='cpu',weights_only=False)
    sd=ck.get('state_dict',ck); sd={k.replace('module.student.',''):v for k,v in sd.items() if k.startswith('module.student.')}
    msd=m.state_dict(); m.load_state_dict({k:v for k,v in sd.items() if k not in msd or msd[k].shape==v.shape}, strict=False)
    m.eval().to(dev)
    def embed(x):
        xp=torch.from_numpy(_to_patches(x.cpu().numpy(),200)).float().to(dev); return m(xp)[:,0,:]
    return embed
def load_neurolm(dev):
    np_=_W/'neurolm'; sys.path.insert(0,str(np_))
    from model.model_neural_transformer import NeuralTransformer, NTConfig
    cfg=NTConfig(n_layer=12,n_head=12,n_embd=768,block_size=1024,bias=False,dropout=0.0,num_classes=0,in_chans=1,out_chans=16,use_mean_pooling=True)
    enc=NeuralTransformer(cfg); ck=torch.load(np_/'checkpoints/VQ.pt',map_location='cpu',weights_only=False)
    pre='_orig_mod.VQ.encoder.'; enc.load_state_dict({k[len(pre):]:v for k,v in ck['model'].items() if k.startswith(pre)}, strict=False)
    del ck; enc.eval().to(dev)
    cm={'FP1':0,'FP2':2,'F3':17,'F4':21,'C3':39,'C4':43,'P3':61,'P4':65,'O1':80,'O2':82,'F7':15,'F8':23,'T3':88,'T4':90,'T5':89,'T6':91,'FZ':19,'CZ':41,'PZ':63}
    cid=[cm[c] for c in _CH19U]
    def embed(x):
        B,C,T=x.shape; nch=T//200
        x=x[...,:nch*200].reshape(B,C,nch,200).permute(0,2,1,3).reshape(B,nch*C,200)
        ic=torch.tensor(cid*nch,dtype=torch.long,device=dev).unsqueeze(0).expand(B,-1)
        it=torch.arange(nch,device=dev).repeat_interleave(C).unsqueeze(0).expand(B,-1)
        return enc.forward_features(x,input_chans=ic,input_times=it,mask='unmask',return_all_tokens=False)
    return embed
_LOADERS={'bendr':(load_bendr,256,512),'eeg_dino':(load_dino,200,200),'neurolm':(load_neurolm,200,768)}
class ExtraAdapter(Adapter):
    needs_reembed=True
    def __init__(self,kind):
        self.kind=kind; ld,self.sf,self.dim=_LOADERS[kind]; self.embed_fn=ld('cuda')
    def usable(self,coords,ch):
        idx=_ch19_order(ch); return idx if idx is not None else []
    def prepare(self,X,coords,ch,sf): self._X=X; self._sf=float(sf)
    def embed(self,idx=None):
        X=self._X   # fixed 19ch; ignore dropout-subset idx (model needs full montage)
        Xr=_resample_np(X,self._sf,self.sf); out=[]
        with torch.no_grad():
            for i in range(0,len(Xr),64):
                xb=torch.from_numpy(np.ascontiguousarray(Xr[i:i+64])).float().cuda()
                out.append(self.embed_fn(xb).float().cpu().numpy())
        return np.concatenate(out,0)


def build_adapter(kind, model=None):
    """kind: ci | reve | biot | labram | cbramod | eegpt | bendr | eeg_dino | neurolm.
    For ci, model is "epi-250k", "epi-300k" or a local folder with model.safetensors + config.json."""
    if kind in ("bendr", "eeg_dino", "neurolm"): return ExtraAdapter(kind)
    if kind == "ci":   return CIAdapter(model or "epi-300k")
    if kind == "reve": return ReveAdapter()
    if kind in ("biot", "labram", "cbramod", "eegpt"): return CompetitorAdapter(kind)
    raise ValueError(f"unknown adapter kind {kind}")
