"""Counts which experts a mixture of experts picks, from its published weights, without a GPU.

    pip install numpy "tokenizers<1"
    python3 count_experts.py 20b     # gpt-oss 20B; also: 120b (gpt-oss 120B), qwen3 (Qwen3 30B-A3B)

It runs the model in numpy one layer at a time and reads each layer from Docker Hub as it gets
there, so a 120B model needs about 8 GB of memory and no disk. Expect 10 to 30 minutes on four cores.

What is counted: one token from each of N different answers, as if N people were served together,
400 times over. chats.json has 32 everyday questions answered by gpt-oss 20B. random_words.json has
16 answers by the same model to what `vllm bench serve --dataset-name random` sends, which is a run
of neighbouring vocabulary entries; the prompts were 1,024 tokens and the last 256 are kept here.
Qwen3 reads the same answers, which it did not write, and only the chats.

The loss printed first checks the arithmetic: it should be low on the chats. The first version of this script
left out the "sinks" of gpt-oss, had a loss of 6.8 instead of 0.5 there, and counted too few experts.
"""
import json, math, os, struct, subprocess, sys, time, concurrent.futures as cf, urllib.request
import numpy as np
from tokenizers import Tokenizer

WHICH = sys.argv[1]
ONLY = int(sys.argv[2]) if len(sys.argv) > 2 else None  # stop after this many layers, for a quick try
REPO, TAG = {"20b": ("ai/gpt-oss", "20b-safetensors"), "120b": ("ai/gpt-oss", "120b-safetensors"),
             "qwen3": ("ai/qwen3", "30b-a3b-instruct-2507-safetensors")}[WHICH]
HERE = os.path.dirname(os.path.abspath(__file__))


def token():
    return json.load(urllib.request.urlopen(f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{REPO}:pull"))["token"]


def manifest():
    accept = "application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json"
    return json.load(urllib.request.urlopen(urllib.request.Request(f"https://registry-1.docker.io/v2/{REPO}/manifests/{TAG}", headers={"Authorization": "Bearer " + token(), "Accept": accept})))


LAY = {l["annotations"]["org.cncf.model.filepath"]: l for l in manifest()["layers"]}


def rng(f, a, n):
    """n bytes of a file, from a on."""
    for _ in range(5):
        b = subprocess.run(["curl", "-sfL", "-r", f"{a}-{a + n - 1}", "-H", "Authorization: Bearer " + token(),
                            f"https://registry-1.docker.io/v2/{REPO}/blobs/{LAY[f]['digest']}"], capture_output=True).stdout
        if len(b) == n:
            return b
        time.sleep(3)
    raise IOError(f)


whole = lambda f: rng(f, 0, LAY[f]["size"])
C = json.loads(whole("config.json")); W = json.loads(whole("model.safetensors.index.json"))["weight_map"]
QWEN = C["model_type"] == "qwen3_moe"
HEAD = {}
# --- reading the weights
def head(f):
    if f not in HEAD:
        n=struct.unpack("<Q",rng(f,0,8))[0]; HEAD[f]=(n+8,json.loads(rng(f,8,n)))
    return HEAD[f]
def tensor(k,raw=None):
    f=W[k]; base,h=head(f); t=h[k]; a,b=t["data_offsets"]
    if raw is None: raw=rng(f,base+a,b-a)
    if t["dtype"]=="U8": return np.frombuffer(raw,np.uint8).reshape(t["shape"])
    if ".mlp.experts." in k and t["dtype"]=="BF16" and QWEN: return np.frombuffer(raw,np.uint16).reshape(t["shape"])
    if t["dtype"]=="BF16": return (np.frombuffer(raw,np.uint16).astype(np.uint32)<<16).view(np.float32).reshape(t["shape"])
    return np.frombuffer(raw,{"F32":np.float32,"F16":np.float16}[t["dtype"]]).astype(np.float32).reshape(t["shape"])
FP4=np.array([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6],np.float32)
PAIR=np.stack([FP4[np.arange(256)&15],FP4[np.arange(256)>>4]],-1)   # low half first
def mxfp4(blocks,scales): # [rows, blocks, 16], [rows, blocks]
    v=PAIR[blocks].reshape(*scales.shape,32)*np.exp2(scales.astype(np.float32)-127)[...,None]
    return v.reshape(scales.shape[0],-1)
H,KV,D=C["num_attention_heads"],C["num_key_value_heads"],C["head_dim"]; E,K=C.get("num_local_experts") or C["num_experts"],C["num_experts_per_tok"]
def inv_freq():
    if QWEN: return 1/C["rope_theta"]**(np.arange(0,D,2)/D),1.0
    r=C["rope_scaling"]; base=C["rope_theta"]; f=r["factor"]; L=r["original_max_position_embeddings"]
    fr=1/base**(np.arange(0,D,2)/D)
    dim=lambda rot: D*math.log(L/(rot*2*math.pi))/(2*math.log(base))
    lo,hi=max(dim(r["beta_fast"]),0),min(dim(r["beta_slow"]),D-1)
    ramp=np.clip((np.arange(D//2)-lo)/(hi-lo),0,1)
    return fr/f*ramp+fr*(1-ramp), 0.1*math.log(f)+1
FR,MS=inv_freq()
def rope(x): # [T,h,D]
    a=np.outer(np.arange(x.shape[0]),FR); c,s=(np.cos(a)*MS)[:,None].astype(np.float32),(np.sin(a)*MS)[:,None].astype(np.float32)
    p,q=x[...,:D//2],x[...,D//2:]; return np.concatenate([p*c-q*s,q*c+p*s],-1)
def norm(x,w): return x/np.sqrt((x*x).mean(-1,keepdims=True)+C["rms_norm_eps"])*w
def attend(x,t,window):
    T=x.shape[0]; p=lambda n,h:(x@t[n+".weight"].T+t.get(n+".bias",0)).reshape(T,h,D)
    q,k,v=p("q_proj",H),p("k_proj",KV),p("v_proj",KV)
    if QWEN: q,k=norm(q,t["q_norm.weight"]),norm(k,t["k_norm.weight"])
    q,k=rope(q),rope(k)
    rep=H//KV; a=np.einsum("qhrd,khd->hrqk",q.reshape(T,KV,rep,D),k,optimize=True)/math.sqrt(D)
    i=np.arange(T); m=(i[None]>i[:,None]) | ((i[:,None]-i[None]>=window) if window else False)
    a[...,m]=-np.inf
    # gpt-oss lets a head look at nothing: a learned score per head joins the softmax and carries no value.
    none=t["sinks"].reshape(KV,rep,1,1) if "sinks" in t else np.float32(-1e30)
    top=np.maximum(a.max(-1,keepdims=True),none); a-=top; np.exp(a,out=a); a/=a.sum(-1,keepdims=True)+np.exp(none-top)
    o=np.einsum("hrqk,khd->qhrd",a,v,optimize=True).reshape(T,H*D)
    return o@t["o_proj.weight"].T+t.get("o_proj.bias",0)
def wide(x): return (x.astype(np.uint32)<<16).view(np.float32) if x.dtype==np.uint16 else x
def moe(x,r):
    s=x@r["gate.weight"].T if QWEN else x@r["router.weight"].T+r["router.bias"]; top=np.argpartition(-s,K-1,-1)[:,:K]
    w=np.take_along_axis(s,top,-1); w=np.exp(w-w.max(-1,keepdims=True)); w/=w.sum(-1,keepdims=True)
    out=np.zeros_like(x); e="experts."
    for j in range(E):
        rows,c=np.nonzero(top==j)
        if not len(rows): continue
        if QWEN:
            m=lambda n:wide(r[f"{e}{j}.{n}_proj.weight"]); g=x[rows]@m("gate").T
            out[rows]+=((g/(1+np.exp(-g)))*(x[rows]@m("up").T)@m("down").T)*w[rows,c][:,None]; continue
        h=x[rows]@mxfp4(r[e+"gate_up_proj_blocks"][j],r[e+"gate_up_proj_scales"][j]).T+r[e+"gate_up_proj_bias"][j]
        g,u=h[:,::2],h[:,1::2]
        g=np.minimum(g,C["swiglu_limit"]); u=np.clip(u,-C["swiglu_limit"],C["swiglu_limit"])
        h=g/(1+np.exp(np.minimum(-1.702*g,80)))*(u+1)
        out[rows]+=(h@mxfp4(r[e+"down_proj_blocks"][j],r[e+"down_proj_scales"][j]).T+r[e+"down_proj_bias"][j])*w[rows,c][:,None]
    return out,top
def layer(i):
    p=f"model.layers.{i}."; ks=[k for k in W if k.startswith(p)]
    runs=[]   # neighbouring tensors in one request
    for f in {W[k] for k in ks}:
        base,h=head(f)
        for k in sorted((k for k in ks if W[k]==f),key=lambda k:h[k]["data_offsets"][0]):
            o,z=h[k]["data_offsets"]
            if runs and runs[-1][0]==f and runs[-1][2]==base+o and z-o+base+o-runs[-1][1]<500e6: runs[-1][2]=base+z; runs[-1][3].append(k)
            else: runs.append([f,base+o,base+z,[k]])
    def get(r):
        raw=memoryview(rng(r[0],r[1],r[2]-r[1])); base,h=head(r[0])
        return {k[len(p):]:tensor(k,raw[base+h[k]["data_offsets"][0]-r[1]:base+h[k]["data_offsets"][1]-r[1]]) for k in r[3]}
    with cf.ThreadPoolExecutor(4) as ex: return {k:v for d in ex.map(get,runs) for k,v in d.items()}


def conversations():
    T = Tokenizer.from_str(whole("tokenizer.json").decode()); enc = lambda s: T.encode(s, add_special_tokens=False).ids
    for c in json.load(open(f"{HERE}/chats.json")):
        if QWEN:
            if not c["answer"]: continue
            a = enc("<|im_start|>user\n" + c["ask"] + "<|im_end|>\n<|im_start|>assistant\n"); b = enc(c["answer"])
        else:
            a = enc("<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: 2027-01-01\n\nReasoning: low\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|><|start|>user<|message|>" + c["ask"] + "<|end|><|start|>assistant")
            b = enc("<|channel|>analysis<|message|>" + c["think"] + ("<|end|><|start|>assistant<|channel|>final<|message|>" + c["answer"] if c["answer"] else ""))
        yield "chat", a + b, len(a)
    if not QWEN:
        for c in json.load(open(f"{HERE}/random_words.json")):
            yield "random words", c["prompt"] + c["answer"], len(c["prompt"])


def tally(tops, kinds, starts, lengths):
    """tops: layers x tokens x picks. Prints the average number of different experts in a layer."""
    ends = np.cumsum(lengths); r = np.random.default_rng(0); L = len(tops)
    for kind in dict.fromkeys(kinds):
        who = [i for i, k in enumerate(kinds) if k == kind]
        for n in (1, 2, 4, 8, 16, 32):
            if n > len(who): break
            seen = []
            for _ in range(400):
                hit = np.zeros((L, E), bool)
                for u in r.choice(who, n, replace=False):
                    hit[np.arange(L)[:, None], tops[:, r.integers(ends[u] - lengths[u] + starts[u], ends[u])]] = True
                seen.append(hit.sum(1).mean())
            print(f"{kind}, {n} users: {np.mean(seen):.1f} of {E} experts; even picks would need {E * (1 - (1 - K / E) ** n):.1f}")


if __name__ == "__main__":
    kinds, ids, starts = zip(*conversations()); lengths = [len(i) for i in ids]; t0 = time.time()
    emb = tensor("model.embed_tokens.weight"); xs = [emb[list(i)].copy() for i in ids]; del emb
    n = ONLY or C["num_hidden_layers"]; tops = []; ahead = cf.ThreadPoolExecutor(1); nxt = ahead.submit(layer, 0)
    for i in range(n):
        t = nxt.result(); nxt = ahead.submit(layer, i + 1) if i + 1 < n else None
        part = lambda p: {k[len(p):]: v for k, v in t.items() if k.startswith(p)}
        window = 0 if QWEN or C["layer_types"][i] != "sliding_attention" else C["sliding_window"]
        xs = [x + attend(norm(x, t["input_layernorm.weight"]), part("self_attn."), window) for x in xs]
        x = np.concatenate(xs); o, top = moe(norm(x, t["post_attention_layernorm.weight"]), part("mlp."))
        xs = np.split(x + o, np.cumsum(lengths)[:-1]); tops.append(top)
        print(f"layer {i + 1} of {n}, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    del t
    if not ONLY:
        nw, out = tensor("model.norm.weight"), tensor("lm_head.weight"); loss = {}
        for kind, i, a, x in zip(kinds, ids, starts, xs):
            l = norm(x[a - 1:-1], nw) @ out.T; l -= l.max(-1, keepdims=True)
            loss.setdefault(kind, []).append(-(l[np.arange(len(l)), i[a:]] - np.log(np.exp(l).sum(-1))).mean())
        print("loss:", {k: round(float(np.mean(v)), 2) for k, v in loss.items()})
    tops = np.stack(tops)
    if os.environ.get("SAVE"): np.save(os.environ["SAVE"], tops)
    tally(tops, kinds, starts, lengths)
