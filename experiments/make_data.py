import glob, numpy as np, os
out = "/home/user/exp/data"
# 1) real text, byte-level (vocab 256): licenses + READMEs/CHANGELOGs
files = sorted(glob.glob("/usr/share/common-licenses/*")) + sorted(
    f for f in glob.glob("/opt/**/*.md", recursive=True) if os.path.getsize(f) > 5000)
buf = bytearray()
for f in files:
    try:
        with open(f, "rb") as fh: buf += fh.read() + b"\n\n"
    except Exception: pass
    if len(buf) > 6_000_000: break
arr = np.frombuffer(bytes(buf), dtype=np.uint8).astype(np.uint16)
n = int(len(arr) * 0.95)
arr[:n].tofile(f"{out}/text_train.bin"); arr[n:].tofile(f"{out}/text_val.bin")
print("text bytes", len(arr), "files", len(files))
# 2) topic-mixture synthetic: 16 topics, each its own 96-token subvocab (overlapping) and Markov table
rng = np.random.default_rng(0)
V, K, sub, br = 512, 16, 96, 4
vocab = [rng.choice(V, sub, replace=False) for _ in range(K)]
succ = [rng.integers(0, sub, size=(sub, br)) for _ in range(K)]
def stream(n, seed):
    r = np.random.default_rng(seed); out = np.empty(n, np.uint16); i = 0
    while i < n:
        k = r.integers(K); L = int(r.integers(64, 320)); s = r.integers(sub)
        for _ in range(L):
            if i >= n: break
            out[i] = vocab[k][s]; s = succ[k][s, r.integers(br)]; i += 1
    return out
stream(2_000_000, 1).tofile(f"{out}/topic_train.bin"); stream(200_000, 2).tofile(f"{out}/topic_val.bin")
print("topic done")
