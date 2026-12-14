"""Where does exact mode's step time go? MegaMoE call time at serving shapes:
  stock   : NH HBM rows only (dsv41-like call, no host tier)
  split0  : D host rows first + the same NH HBM rows, picks only to HBM rows (host tier present, no misses)
  split k : the same with k distinct host-row experts picked (one pick each)
Random FP4 weights; routing uniform over the HBM rows (distinct experts ~21 at T=4, ~83 at T=32 with NH=96).
Served shapes (design review 21, 0b): NDIST=15,60,100 (per T in TS: exactly that many distinct HBM experts per call),
SHARED=1 (the fused shared expert, as served), NSMS=144 (kNumSMs of served decode calls), LANE=4 (host-lane clusters)."""
import os, shutil, sys, torch
import torch.distributed as dist
from vllm.utils.deep_gemm import _import_deep_gemm
dg = _import_deep_gemm()
FORK = os.environ["FORK"]
root = "/tmp/drp-root"
shutil.rmtree(root, ignore_errors=True)
shutil.copytree(os.path.join(os.path.dirname(dg.__file__), "include"), os.path.join(root, "include"))
for rel in ("include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh", "include/deep_gemm/scheduler/mega_moe.cuh"):
    shutil.copyfile(os.path.join(FORK, rel), os.path.join(root, rel))
dg._C.init(root)
os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", "29534")
dist.init_process_group("nccl", rank=0, world_size=1)
group = dist.group.WORLD
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import DeepGemmSm100MegaMoEBackend
from vllm.models.deepseek_v4.nvidia.ops.prepare_megamoe import prepare_megamoe_inputs
H, I, K = 5120, 2304, 6
TMAX = int(os.environ.get("TMAX", "256"))   # tokens per call the symmetric buffers hold (prompt-chunk probes: 8192)
D, NH = int(os.environ.get("D", "64")), int(os.environ.get("NH", "96"))
E = D + NH
dev = "cuda"
g = torch.Generator(device=dev).manual_seed(0)
be = DeepGemmSm100MegaMoEBackend()
# SF6=1 (design review 23a v5): the split calls' scale banks are 6-bit coded (HBM rows and host rows; fork derpseek_sf6);
# "stock" stays the uncoded all-HBM call. SF6_SCALES=1 alone: uncoded rows on the same scale bytes (the A and B arms).
# SF6_PROF=1 (profile fork): the MMA warp's counters after every split timing, also for uncoded rows.
# SHARED_SF=1: the shared expert's token scales are prepared as in serving (shared_x_sf), in every arm; then SF6=1 also
# compares the coded split0 call with the stock call bit for bit before timing.
SF6 = os.environ.get("SF6", "0") == "1"
SF6_SCALES = os.environ.get("SF6_SCALES", "0") == "1"
SHARED_SF = os.environ.get("SHARED_SF", "0") == "1"
if SF6 or SF6_SCALES:
    import sf6_util
def make(n):
    w13 = torch.randint(-128, 128, (n, 2 * I, H // 2), dtype=torch.int8, device=dev, generator=g)
    s13 = torch.randint(118, 124, (n, 2 * I, H // 32), dtype=torch.int32, device=dev, generator=g).to(torch.uint8)
    w2 = torch.randint(-128, 128, (n, H, I // 2), dtype=torch.int8, device=dev, generator=g)
    s2 = torch.randint(118, 124, (n, H, I // 32), dtype=torch.int32, device=dev, generator=g).to(torch.uint8)
    if SF6 or SF6_SCALES:   # the checkpoint's range of scale bytes, in every arm of an A/B
        s13, s2 = sf6_util.scales(n, 2 * I, H // 32, g, dev), sf6_util.scales(n, H, I // 32, g, dev)
    out = be.transform_weights(w13_weight=w13, w13_weight_scale=s13, w2_weight=w2, w2_weight_scale=s2,
                               num_local_experts=n, hidden_size=H, intermediate_size=I)
    del w13, s13, w2, s2
    return [out[0][0], out[0][1], out[1][0], out[1][1]]

def make_shared():
    """The fused shared expert as vLLM builds it (transform_shared_expert_weights): FP8 e4m3 gate_up [2I, H] and down
    [H, I], one UE8M0 scale per 32 weights of a row packed four to an int32 (unit scales here), then DeepGEMM's
    transform_weights_for_mega_moe. Small values: random bytes would include e4m3's NaN codes."""
    gu = (torch.randn(2 * I, H, device=dev, generator=g) * 0.05).to(torch.float8_e4m3fn)
    dn = (torch.randn(H, I, device=dev, generator=g) * 0.05).to(torch.float8_e4m3fn)
    # MN-major scale views (stride(-2) == 1), as DeepGEMM's TMA layout wants them
    gs = torch.full((H // 128, 2 * I), 0x7F7F7F7F, dtype=torch.int32, device=dev).t()
    ds = torch.full((I // 128, H), 0x7F7F7F7F, dtype=torch.int32, device=dev).t()
    l1, l2 = dg.transform_weights_for_mega_moe((gu, gs), (dn, ds))
    return [l1[0], l1[1], l2[0], l2[1]]

hbm = make(NH)                     # the HBM rows (stock call uses exactly these)
hst = make(D)                      # host rows: transformed on the GPU, then moved to pinned memory
host = []
for t in hst:
    h = torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, pin_memory=True); h.copy_(t); host.append(h)
del hst; torch.cuda.empty_cache()
TS = {torch.int8: "|i1", torch.uint8: "|u1", torch.int32: "<i4", torch.float32: "<f4"}
class _Arr:
    def __init__(self, t, rows):
        self.__cuda_array_interface__ = {"shape": (rows,) + tuple(t.shape[1:]), "typestr": TS[t.dtype], "data": (t.data_ptr(), False),
                                         "strides": tuple(s * t.element_size() for s in t.stride()), "version": 3}
def span(t, rows):
    out = torch.as_tensor(_Arr(t, rows), device=dev)
    return out.view(t.dtype) if out.dtype != t.dtype else out
sp = [span(t, E) for t in hbm]
SHARED = os.environ.get("SHARED", "0") == "1"
NSMS = int(os.environ.get("NSMS", "0"))
shw = make_shared() if SHARED else None
symm_s = dg.get_symm_buffer_for_mega_moe(group, NH, TMAX, K, H, I, num_shared_experts=int(SHARED), mma_type="fp8xfp4")
symm_x = dg.get_symm_buffer_for_mega_moe(group, E, TMAX, K, H, I, num_shared_experts=int(SHARED), mma_type="fp8xfp4")
ctl_buf = torch.zeros(16 + E, dtype=torch.int32, device=dev)
ctl = ctl_buf[:E]
ctl[0] = 0x53505244; ctl[1] = D; ctl[10] = int(os.environ.get("LANE", "0"))
desc_tbl = torch.zeros(160 * 4 * 128, dtype=torch.uint8, device=dev)   # per-layer clone table (ctl words 14-15)
if SF6:   # code the split call's banks; "stock" keeps the uncoded HBM tensors
    c1, c2 = sf6_util.code(hbm[1]), sf6_util.code(hbm[3])                       # HBM rows (kept: the spans point into them)
    sp[1], sp[3] = sf6_util.span(c1, E, hbm[1]), sf6_util.span(c2, E, hbm[3])
    h1, h2 = sf6_util.code(host[1].to(dev)), sf6_util.code(host[3].to(dev))     # host rows
    host[1], host[3] = sf6_util.pinned(h1), sf6_util.pinned(h2)
    del h1, h2
    ctl[11] = sf6_util.ctl_word()
    desc_tbl = sf6_util.desc_table(host[1], host[3], c1, c2, hbm[1], hbm[3])
    print(sf6_util.describe(hbm[1], hbm[3]), flush=True)
elif SF6_SCALES and sf6_util.PROF:   # counters of an uncoded call (profile fork; other forks ignore the word)
    ctl[11] = sf6_util.ctl_word(coded=False)
    desc_tbl = sf6_util.stats_table(dev)
ctl.view(torch.int64)[7] = desc_tbl.data_ptr()
ctl.view(torch.int64)[1:5] = torch.tensor([h.data_ptr() for h in host], dtype=torch.int64, device=dev)
def call(x, ids, w, mode, T):
    symm = symm_s if mode == "stock" else symm_x
    if SHARED and SHARED_SF:   # as serving prepares the shared expert's token scales
        sbm = int(dg.get_block_m_for_mega_moe(1, NH if mode == "stock" else E, TMAX, T, K, "fp8xfp4"))
        prepare_megamoe_inputs(x, w, ids, symm.x[:T], symm.x_sf[:T], symm.topk_idx[:T], symm.topk_weights[:T],
                               shared_x_sf=symm.shared_l1_acts_sf, shared_block_m=sbm)
    else:
        prepare_megamoe_inputs(x, w, ids, symm.x[:T], symm.x_sf[:T], symm.topk_idx[:T], symm.topk_weights[:T])
    y = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
    kw = dict(shared_l1_weights=(shw[0], shw[1]), shared_l2_weights=(shw[2], shw[3])) if SHARED else {}
    prev = dg.get_num_sms()
    if NSMS:
        dg.set_num_sms(min(NSMS, prev))
    try:
        if mode == "stock":
            dg.fp8_fp4_mega_moe(y, (hbm[0], hbm[1]), (hbm[2], hbm[3]), symm, activation_clamp=10.0, fast_math=True, **kw)
        else:
            dg.fp8_fp4_mega_moe(y, (sp[0], sp[1]), (sp[2], sp[3]), symm, cumulative_local_expert_recv_stats=ctl,
                                activation_clamp=10.0, fast_math=True, **kw)
    finally:
        dg.set_num_sms(prev)
    return y
# COPY_MB > 0 (design review 22c, the one-pipe check): every timed loop runs beside a stream of COPY_MB host -> HBM
# copy-engine copies (the residency manager's promotions); each timing then also reports the copy rate inside the window
COPY_MB = int(os.environ.get("COPY_MB", "0"))
if COPY_MB:
    csrc = torch.empty(COPY_MB << 20, dtype=torch.uint8, pin_memory=True)
    cdst = torch.empty(COPY_MB << 20, dtype=torch.uint8, device=dev)
    cstream = torch.cuda.Stream()
COPY_RATE = []
# GRAPH=1: time CUDA-graph replays of 10 back-to-back calls (served decode steps replay one captured graph, so the eager
# loop's per-call host time is not part of a served call; design reviews 22b / 22d suspect it set the T = 4 floor)
GRAPH = os.environ.get("GRAPH", "0") == "1"
GRAPH_CALLS = 10
def _graphed(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): fn()                 # JIT and allocations before the capture
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(GRAPH_CALLS): fn()
    return gr
def timeit(fn, n=30):
    if GRAPH:
        gr = _graphed(fn)
        fn, n = gr.replay, max(1, n // GRAPH_CALLS)
    for _ in range(5): fn()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    cev = []
    if COPY_MB:   # queue copies that outlast the timed loop (at least 64 ms of copying)
        with torch.cuda.stream(cstream):
            for _ in range(max(8, (24 << 10) // COPY_MB)):
                cdst.copy_(csrc, non_blocking=True)
                e = torch.cuda.Event(enable_timing=True); e.record(cstream); cev.append(e)
    st.record()
    for _ in range(n): fn()
    en.record(); torch.cuda.synchronize()
    ms = st.elapsed_time(en)
    if COPY_MB:
        done = [st.elapsed_time(e) for e in cev]
        inside = sum(1 for d in done if 0.0 < d <= ms)
        COPY_RATE.append(inside * COPY_MB / 1024 / (ms / 1000))   # GB/s of copies that completed inside the window
        if max(done) <= ms:
            COPY_RATE[-1] = -COPY_RATE[-1]                        # negative: the copies ran out before the loop ended
    return ms / n * 1000 / (GRAPH_CALLS if GRAPH else 1)
NDIST = [int(v) for v in os.environ.get("NDIST", "").split(",") if v]
for i, T in enumerate(int(t) for t in os.environ.get("TS", "4,8,32").split(",")):
    x = torch.randn(T, H, dtype=torch.bfloat16, device=dev, generator=g)
    w = torch.softmax(torch.randn(T, K, device=dev, generator=g), -1).float()
    if NDIST:   # exactly NDIST[i] distinct HBM experts: picks walk a random pool, distinct within each row
        pool = torch.randperm(NH, device=dev, generator=g)[:NDIST[i]]
        base = pool[(torch.arange(T, device=dev)[:, None] * K + torch.arange(K, device=dev)[None, :]) % NDIST[i]]
    else:
        base = torch.stack([torch.randperm(NH, device=dev, generator=g)[:K] for _ in range(T)])   # HBM row indices 0..NH-1
    nd = len(set(base.flatten().tolist()))
    if SF6 and (SHARED_SF or not SHARED):   # the coded rows against the uncoded all-HBM call, bit for bit
        ya = call(x, base.long(), w, "stock", T); yb = call(x, (base + D).long(), w, "split", T); torch.cuda.synchronize()
        nz = float((ya.float() != 0).float().mean())
        print(f"T={T:3d} coded split0 against stock: bitwise {'EQUAL' if torch.equal(ya.view(torch.int16), yb.view(torch.int16)) else 'DIFFER'} "
              f"(nonzero {nz:.3f})", flush=True)
    t_stock = timeit(lambda: call(x, base.long(), w, "stock", T))
    line = f"T={T:3d} ({nd:3d} distinct HBM experts): stock {t_stock:7.1f} us"
    for k in [int(v) for v in os.environ.get("KS", "0,1,2,3,4,6").split(",")]:   # distinct host-row experts per call
        ids = (base + D).clone()
        for j in range(min(k, T)):
            ids[j, K - 1] = j                          # one pick of token j goes to host row j
        if k > T:
            continue
        line += f" | split{k} {timeit(lambda: call(x, ids.long(), w, 'split', T)):7.1f}"
        if COPY_MB:
            line += f" (copies {COPY_RATE[-1]:.0f} GB/s)"
        if (SF6 or SF6_SCALES) and sf6_util.PROF:
            sf6_util.report(f"T={T} split{k}")
    print(line, flush=True)
