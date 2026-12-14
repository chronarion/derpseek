#!/bin/bash
# Derpseek: serve DeepSeek-V4.1-Flash (the 1214 release; 1017 works too) on one DGX Station GB300 alone (no second GPU)
# as an OpenAI-compatible endpoint. vLLM 0.32 with the dsv41 engine's kernels and whole-step graphs; the experts that do
# not fit in HBM stay exact in pinned host memory and MegaMoE reads them over NVLink-C2C (profiles/*.env: ROWMAP,
# DERPSEEK_MODE=exact).
#   derpseek.sh up [PROFILE]    start the server (PROFILE = profiles/PROFILE.env, default: exact)
#   derpseek.sh down | status | logs
# CHECKPOINT=1214|1017|auto (default auto; dsv41's checkpoint.sh): which release MODEL holds; it sets the chat
# tokenizing, the sampling defaults and the profiles' per-release choices (rowmap, draft reshape).
# Needs: a dsv41 checkout (1.12 or later) with its runtime built (DSV41=path, ./build.sh run once there), the checkpoint
# at MODEL, Docker with the NVIDIA CDI device of the GB300, the vLLM 0.32 aarch64 image.
set -u
D=$(cd "$(dirname "$0")" && pwd)
DSV41=${DSV41:-$D/../../dsv41/engine}
RUNTIME=${RUNTIME:-$DSV41/runtime}
MODEL=${MODEL:-/models/DeepSeek-V4.1-Flash-1214}
STATE=${STATE:-$D/state}
IMG=${IMG:-vllm/vllm-openai:v0.32.0-aarch64}
gpu_uuid() { nvidia-smi --query-gpu=name,uuid --format=csv,noheader | awk -F', ' -v n="$1" 'index($1, n) { print $2; exit }'; }
GB=${GB:-$(gpu_uuid GB300)}
PORT=${PORT:-8112}
MAXLEN=${MAXLEN:-1048576}
NAME=${NAME:-derpseek}
log() { echo "[derpseek $(date +%T)] $*"; }

down() {
  docker stop -t 30 $NAME >/dev/null 2>&1
  if docker inspect $NAME >/dev/null 2>&1; then   # keep the stopped server's log (step and residency stats)
    mkdir -p $STATE/logs; docker logs $NAME > $STATE/logs/$NAME-$(date +%Y%m%d-%H%M%S).log 2>&1
  fi
  docker rm -f $NAME >/dev/null 2>&1
  log "down"
}

main() {
  [ -f "$D/rowmaps/$ROWMAP" ] || { log "no rowmap $D/rowmaps/$ROWMAP"; return 1; }
  mkdir -p $STATE/{vllm,flashinfer,build} $STATE/jit/{tilelang,triton,nv,dj}
  # DERPSEEK_DRAFT_SHAPE (on in exact since 1.10): Derpseek's copy of the fused Markov loop (overlay/w6mk: dsv41's W6 kernel + the draft
  # reshape), built once per source change; without it the loop is dsv41's own
  W6MK=""
  if [ -n "${DERPSEEK_DRAFT_SHAPE:-}" ]; then
  W6MK="-v $D/overlay/w6mk/w6_markov.py:/fastpath/w6_markov.py:ro -v $STATE/build/libw6mk.so:/fastpath/libw6mk.so:ro"
  if [ ! -f $STATE/build/libw6mk.so ] || [ $D/overlay/w6mk/w6mk.cu -nt $STATE/build/libw6mk.so ]; then
    docker run --rm --network none --user $(id -u):$(id -g) -v $D/overlay/w6mk:/src:ro -v $STATE/build:/out --entrypoint nvcc $IMG \
      -O3 -std=c++17 -gencode=arch=compute_103a,code=sm_103a -Xcompiler -fPIC -shared /src/w6mk.cu -o /out/libw6mk.so \
      >/dev/null 2>&1 || { log "building overlay/w6mk failed"; return 1; }
    log "built overlay/w6mk/libw6mk.so"
  fi
  fi
  # DERPSEEK_HEAD12=1: the lossless 12-bit verify head (overlay/head12, derpseek_engine/head12.py), built once per source change
  H12=""
  if [ "${DERPSEEK_HEAD12:-0}" = 1 ]; then
    H12="-v $STATE/build/libhead12.so:/opt/head12/libhead12.so:ro -e DERPSEEK_HEAD12_LIB=/opt/head12/libhead12.so"
    if [ ! -f $STATE/build/libhead12.so ] || [ $D/overlay/head12/head12.cu -nt $STATE/build/libhead12.so ]; then
      docker run --rm --network none --user $(id -u):$(id -g) -v $D/overlay/head12:/src:ro -v $STATE/build:/out --entrypoint nvcc $IMG \
        -O3 -std=c++17 -gencode=arch=compute_103a,code=sm_103a -Xcompiler -fPIC -shared /src/head12.cu -o /out/libhead12.so \
        >/dev/null 2>&1 || { log "building overlay/head12 failed"; return 1; }
      log "built overlay/head12/libhead12.so"
    fi
  fi
  # DERPSEEK_W3_SPLIT=1 (C1 push test): the W3 qkv stage as two launches (overlay/w3split), built once per source change
  W3S=""
  if [ "${DERPSEEK_W3_SPLIT:-0}" = 1 ]; then
    W3S="-v $D/overlay/w3split/integrate.py:/fastpath/w3preattn/integrate.py:ro -v $STATE/build/w3split/w3_ext.so:/fastpath/w3preattn/w3_ext.so:ro"
    if [ ! -f $STATE/build/w3split/w3_ext.so ] || [ -n "$(find $D/overlay/w3split/csrc $D/overlay/w3split/include -newer $STATE/build/w3split/w3_ext.so -type f)" ]; then
      rm -rf $STATE/build/w3split; mkdir -p $STATE/build/w3split/src
      cp -a $D/overlay/w3split/src $D/overlay/w3split/csrc $D/overlay/w3split/include $STATE/build/w3split/src/
      docker run --rm --network none --user $(id -u):$(id -g) -e HOME=/tmp -v $STATE/build/w3split/src:/w -w /w -e TORCH_CUDA_ARCH_LIST=10.3a \
        --entrypoint python3 $IMG -c "import sys; sys.path.insert(0,'/w/src'); from w3.fused import ext; print(ext().__file__)" >/dev/null 2>&1 \
        && cp $STATE/build/w3split/src/build/w3_ext/w3_ext.so $STATE/build/w3split/w3_ext.so || { log "building overlay/w3split failed"; return 1; }
      log "built overlay/w3split/w3_ext.so"
    fi
  fi
  log "starting on the GB300 alone: profile $PROFILE, rowmap $ROWMAP, 6-bit scale codes $([ "${DERPSEEK_SF6:-0}" = 1 ] && echo on || echo off), port $PORT, max model length $MAXLEN"
  docker run -d --name $NAME --restart no --device nvidia.com/gpu=$GB --ipc host --network host \
    --cap-add SYS_NICE --cap-add IPC_LOCK --ulimit memlock=-1 --ulimit stack=67108864 --ulimit core=0 --security-opt label=disable \
    -v $MODEL:/model:ro -v $STATE/vllm:/root/.cache/vllm -v $STATE/flashinfer:/root/.cache/flashinfer \
    -v $STATE/jit/tilelang:/root/.tilelang -v $STATE/jit/triton:/root/.triton -v $STATE/jit/nv:/root/.nv -v $STATE/jit/dj:/root/.dj \
    -v $DSV41:/engine:ro -v $D:/derpseek:ro -e PYTHONPATH=/engine:/derpseek \
    -v $DSV41/patches/vllm/gumbel.py:/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/sample/gumbel.py:ro \
    -v $DSV41/patches/vllm/rejection_sampler_utils.py:/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py:ro \
    -v $DSV41/patches/vllm/deepseek_v41_encoding.py:/usr/local/lib/python3.12/dist-packages/vllm/tokenizers/deepseek_v41_encoding.py:ro \
    -v $DSV41/patches/vllm/sampling_params.py:/usr/local/lib/python3.12/dist-packages/vllm/sampling_params.py:ro \
    -v $DSV41/patches/vllm/deepseek_v41.py:/usr/local/lib/python3.12/dist-packages/vllm/tokenizers/deepseek_v41.py:ro \
    -v $DSV41/patches/vllm/detokenizer.py:/usr/local/lib/python3.12/dist-packages/vllm/v1/engine/detokenizer.py:ro \
    -v $DSV41/patches/vllm/parser_deepseek_v41.py:/usr/local/lib/python3.12/dist-packages/vllm/parser/deepseek_v41.py:ro \
    ${VLLM_DSV41_STRUCTURAL_DSML:+-e VLLM_DSV41_STRUCTURAL_DSML=$VLLM_DSV41_STRUCTURAL_DSML} \
    $(env | grep -o "^DSV41_[A-Z0-9_]*" | sed "s/^/-e /" | tr "\n" " ") \
    $(env | grep -o "^DERPSEEK_[A-Z0-9_]*" | sed "s/^/-e /" | tr "\n" " ") \
    -v $RUNTIME/hook:/w:ro -v $D/hook/mega_peer_hook.py:/w/mega_peer_hook.py:ro \
    -v $RUNTIME/fastpath/sitecustomize.py:/usr/lib/python3.12/sitecustomize.py:ro \
    -v $RUNTIME/fastpath:/fastpath:ro -v $D/overlay/fastpath_boundary.py:/fastpath/fastpath_boundary.py:ro \
    -v $D/overlay/megamoe_fork:/fastpath/megamoe_fork:ro \
    $W6MK $W3S $H12 \
    -e HF_HUB_OFFLINE=1 -e VLLM_LOGGING_LEVEL=INFO -e CUDA_LOG_FILE=stderr -e PYTORCH_CUDA_ALLOC_CONF=pinned_max_round_threshold_mb:512 \
    -e MEGA_ROWMAP=/derpseek/rowmaps/$ROWMAP -e DS41_FASTPATH=$FASTPATH -e DS41_GPU_RESERVE_MIB=0 -e DERPSEEK_SOLO=1 \
    --entrypoint /usr/bin/numactl $IMG --membind=0 \
    vllm serve --model /model --served-model-name deepseek-v4.1-flash deepseek DeepSeek-V4.1-Flash derpseek deepseek-v4.1-flash-$CHECKPOINT --trust-remote-code \
    --tensor-parallel-size 1 --moe-backend deep_gemm_mega_moe --enable-expert-parallel \
    --worker-cls derpseek_engine.worker.DerpseekWorker \
    --engram-config '{"cpu_offload": true, "use_thp": true}' --max-model-len $MAXLEN --max-num-seqs ${MAX_NUM_SEQS:-32} \
    --max-num-batched-tokens ${MAX_BATCHED:-8192} --gpu-memory-utilization ${GPU_MEM_UTIL:-0.95} --kv-cache-dtype nvfp4_ds_mla --block-size 128 \
    --attention-config '{"indexer_kv_dtype": "mxfp4", "indexer_sparse_logits": true}' \
    --kernel-config '{"enable_flashinfer_autotune": false}' \
    --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 --enable-auto-tool-choice \
    --long-prefill-token-threshold ${LONG_PREFILL:-6144} --enable-prefix-caching \
    --speculative-config "$SPEC" \
    --cudagraph-capture-sizes ${CAPTURE_SIZES:-1 2 4 6 8 12 16 18 20 24 28 32 36 40 48 56 64 72 80 96 128 144 160 192 224 256} ${EXTRA_CAPTURE_SIZES:-} \
    ${KV_OFFLOAD_GB:+--kv-offloading-backend native --kv-offloading-size $KV_OFFLOAD_GB} \
    ${KV_CACHE_BYTES:+--kv-cache-memory-bytes $KV_CACHE_BYTES} \
    --override-generation-config "$(dsv41_generation_defaults $CHECKPOINT)" \
    --default-chat-template-kwargs '{"reasoning_effort":"high"}' \
    --host 0.0.0.0 --port $PORT >/dev/null || return 1
  for i in $(seq 1 240); do
    if [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health)" = 200 ]; then
      log "ready on :$PORT after $((i*15)) s"
      if [ "${DSV41_WARM:-1}" = 1 ]; then
        python3 -I "$DSV41/bench/warm.py" "http://127.0.0.1:$PORT" >/dev/null 2>&1 && log "warmed" || log "warm-up failed (serving anyway)"
      fi
      return 0
    fi
    [ "$(docker inspect -f '{{.State.Status}}' $NAME 2>/dev/null)" = running ] || { log "server died"; docker logs $NAME 2>&1 | tail -30; return 1; }
    sleep 15
  done
  log "not ready after 60 min"; return 1
}

PROFILE=${2:-exact}
case "$PROFILE" in   # renamed profiles: exact-fast -> lossy-fast in 1.4 (exact-fast-kv was an alias of it), skip-fast -> wavefront-fast in 1.6
  exact-fast|exact-fast-kv) echo "profile $PROFILE is called lossy-fast since 1.4"; PROFILE=lossy-fast ;;
  exact-fast-prefill) echo "profile $PROFILE is called lossy-fast-prefill since 1.4"; PROFILE=lossy-fast-prefill ;;
  skip-fast) echo "profile $PROFILE is replaced by wavefront-fast since 1.6"; PROFILE=wavefront-fast ;;
esac
case "${1:-}" in
  up|main)
    P=$D/profiles/$PROFILE.env
    [ -f "$P" ] || { echo "no profile $P"; exit 2; }
    [ -d "$RUNTIME/fastpath" ] || { echo "no dsv41 runtime at $RUNTIME: run build.sh in the dsv41 checkout first"; exit 2; }
    [ -f "$MODEL/model.safetensors.index.json" ] || { echo "no checkpoint at MODEL=$MODEL"; exit 2; }
    [ -f "$DSV41/checkpoint.sh" ] || { echo "the dsv41 checkout at DSV41=$DSV41 is older than 1.12: update it and run its build.sh"; exit 2; }
    . "$DSV41/checkpoint.sh"
    dsv41_checkpoint "$MODEL" || exit 2
    export DSV41_CHECKPOINT=$CHECKPOINT   # read by dsv41's chat tokenizer (patches/vllm/deepseek_v41.py)
    log "checkpoint: DeepSeek-V4.1-Flash-$CHECKPOINT ($CKPT_RULE)"
    set -a; . "$P"; set +a
    down; main ;;
  down) down ;;
  status) docker ps --filter name=$NAME --format '{{.Names}} {{.Status}}'; curl -s http://127.0.0.1:$PORT/v1/models | head -c 300; echo ;;
  logs) docker logs --tail 50 $NAME ;;
  *) echo "usage: $0 up [PROFILE] | down | status | logs"; exit 2 ;;
esac
