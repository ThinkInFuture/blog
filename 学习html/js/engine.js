/* ============================================================
 * engine.js — 解析式推理性能模型
 *   模型解析 → 算子 Roofline → 并行/通信 → 端到端 → PD/投机/卸载
 * ============================================================ */
(function (global) {
  "use strict";

  const GIB = 1024 * 1024 * 1024;

  /* 精度规格缓存：PRECISIONS 是静态表，但 precisionInfo 每次都会为未预计算
   * effBytes 的条目复制对象。帕累托扫描会调用上万次，这里按精度对象做
   * WeakMap 缓存，避免重复分配；表被替换时缓存自然失效。 */
  const PREC_CACHE = new WeakMap();

  /* Tokenizer（Fastokens 基线）：默认 120 MB/s 聚合吞吐（约 4 核 × 30 MB/s），
   * 按 4 字节/token 折算；每请求固定开销 20us（请求解析 + chat template）。 */
  const TOKENIZER_BYTES_PER_TOKEN = 4;
  const TOKENIZER_FIXED_US = 20;

  /* ---------------- 工具 ---------------- */
  function num(v, d) {
    const n = Number(v);
    return Number.isFinite(n) ? n : (d === undefined ? 0 : d);
  }
  function clamp(v, lo, hi) { return Math.min(hi, Math.max(lo, v)); }

  /* Prefix Cache 按 KV block 粒度命中：只有完整 block 能复用。
   * 请求命中率 hit × promptLen 的匹配长度向下取整到 blockSize 的整数倍，
   * 因此短 prompt / 大 block 时有效命中率会明显低于请求命中率。 */
  function effectivePrefixHit(hit, promptLen, blockSize) {
    const L = Math.max(1, num(promptLen, 1));
    const B = Math.max(1, Math.round(num(blockSize, 128)));
    const matched = Math.floor(L * clamp(num(hit, 0), 0, 1) / B) * B;
    return clamp(matched / L, 0, 1);
  }
  function fmt(v, digits) {
    if (!Number.isFinite(v)) return "—";
    if (Math.abs(v) >= 1e9) return (v / 1e9).toFixed(digits == null ? 2 : digits) + "B";
    if (Math.abs(v) >= 1e6) return (v / 1e6).toFixed(digits == null ? 2 : digits) + "M";
    if (Math.abs(v) >= 1e3) return (v / 1e3).toFixed(digits == null ? 2 : digits) + "K";
    return v.toFixed(digits == null ? 2 : digits);
  }

  /* ---------------- 模型解析 ---------------- */
  /* Engram 条件记忆：兼容两种 config 写法
   *   1) 预置/简化写法：engram: { params, layers, lookups, heads, dim, bytes, table_gb }
   *   2) 官方写法（HYV4 等）：engram_layer_ids / engram_vocab_size /
   *      engram_n_embed_per_ngram / engram_n_head_per_ngram / engram_max_ngram_size /
   *      engram_fp8_embedding / engram_layer_head_vocab_sizes
   * 表大小 = Σ 各层各 n-gram 各头的词表大小 × 嵌入维。 */
  function parseEngram(c) {
    const eng = (c.engram && typeof c.engram === "object") ? c.engram : null;
    if (eng) {
      return {
        params: num(eng.params, 0),
        layerList: Array.isArray(eng.layers) ? eng.layers.slice() : [],
        layers: Math.max(1, Array.isArray(eng.layers)
          ? eng.layers.length : Math.round(num(eng.layers, 2))),
        lookups: Math.max(1, Math.round(num(eng.lookups, 4))),
        heads: Math.max(1, Math.round(num(eng.heads, 8))),
        dim: Math.max(1, Math.round(num(eng.dim, 256))),
        bytes: num(eng.bytes, 2),
        tableGB: num(eng.table_gb, 0)
      };
    }
    const layerList = Array.isArray(c.engram_layer_ids) ? c.engram_layer_ids.slice() : null;
    const dim = Math.round(num(c.engram_n_embed_per_ngram || c.engram_n_embed, 0));
    if (!layerList || !layerList.length || dim <= 0) return null;
    const heads = Math.max(1, Math.round(num(c.engram_n_head_per_ngram, 1)));
    const lookups = Math.max(1, Math.round(num(c.engram_max_ngram_size, 1)));
    const bytes = c.engram_fp8_embedding ? 1 : num(c.engram_bytes, 2);
    /* 优先使用逐层逐头词表；否则用 engram_vocab_size 按层数展开。 */
    let vocabSum = 0;
    const lh = c.engram_layer_head_vocab_sizes;
    if (lh && typeof lh === "object") {
      Object.keys(lh).forEach(k => {
        const arr = lh[k];
        if (!Array.isArray(arr)) return;
        arr.forEach(sub => {
          if (Array.isArray(sub)) sub.forEach(v => { vocabSum += num(v, 0); });
          else vocabSum += num(sub, 0);
        });
      });
    }
    if (!vocabSum) {
      const vs = Array.isArray(c.engram_vocab_size)
        ? c.engram_vocab_size : [num(c.engram_vocab_size, 0)];
      vocabSum = vs.reduce((a, b) => a + num(b, 0), 0) * layerList.length;
    }
    const params = vocabSum * dim;
    return {
      params,
      layerList,
      layers: layerList.length,
      lookups,
      heads,
      dim,
      bytes,
      tableGB: params * bytes / 1e9
    };
  }

  /* 多模态视觉塔（ViT）：解析层数/隐藏维/头数/MLP/patch/merge 等结构，
   * 用于估算每张图片的视觉编码耗时与输出 token 数。 */
  function parseVision(vc, textHidden) {
    if (!vc || typeof vc !== "object") return null;
    const layers = Math.round(num(vc.num_hidden_layers || vc.layers, 0));
    const hidden = Math.round(num(vc.hidden_size, 0));
    if (!layers || !hidden) return null;
    const heads = Math.max(1, Math.round(num(vc.num_attention_heads, 1)));
    const kvHeads = Math.max(1, Math.round(num(vc.num_key_value_heads, heads)));
    const headDim = Math.max(1, Math.round(num(vc.head_dim, hidden / heads)));
    const inter = Math.max(1, Math.round(num(vc.intermediate_size, hidden * 4)));
    const patchSize = Math.max(1, Math.round(num(vc.patch_size, 16)));
    const mergeSize = Math.max(1, Math.round(num(vc.spatial_merge_size, 1)));
    const channels = Math.max(1, Math.round(num(vc.num_channels, 3)));
    const maxImageSize = Math.max(1, Math.round(
      num(vc.max_image_size || vc.anyres_vit_max_image_size, 2048)));
    const maxVitSeqLen = Math.round(num(vc.max_vit_seq_len, 0));
    const imgMaxTokens = Math.round(num(vc.img_max_token_num, 0));
    const outHidden = Math.max(1, Math.round(num(vc.out_hidden_size, textHidden)));
    const attnParams = hidden * heads * headDim
      + 2 * hidden * kvHeads * headDim
      + heads * headDim * hidden;
    const mlpParams = 2 * hidden * inter;
    const patchParams = channels * patchSize * patchSize * hidden;
    const projParams = hidden * outHidden + outHidden * textHidden;
    return {
      layers, hidden, heads, kvHeads, headDim, inter,
      patchSize, mergeSize, channels, maxImageSize, maxVitSeqLen, imgMaxTokens,
      outHidden, textHidden,
      projectorType: vc.projector_type || "mlp",
      estimated: !!vc.estimated,
      params: patchParams + layers * (attnParams + mlpParams) + projParams,
      patchParams, attnParams, mlpParams, projParams
    };
  }

  /* 单张图片的视觉 token 数：patch 数按 spatial_merge 合并后得到文本侧 token。 */
  function visionTokens(vision, imageSize) {
    if (!vision) return { patches: 0, tokens: 0 };
    const size = Math.max(1, Math.round(num(imageSize, vision.maxImageSize)));
    const p = Math.max(1, vision.patchSize);
    const patches = Math.ceil(size / p) * Math.ceil(size / p);
    const merge = Math.max(1, vision.mergeSize);
    let tokens = Math.ceil(patches / (merge * merge));
    if (vision.imgMaxTokens > 0) tokens = Math.min(tokens, vision.imgMaxTokens);
    return { patches, tokens };
  }

  /* 从 config 的 dtype / torch_dtype 推断权重与激活精度。 */
  function inferPrecFromDtype(dtype) {
    const t = String(dtype || "").toLowerCase();
    if (!t) return null;
    let key = null;
    if (t.includes("bfloat16") || t === "bf16") key = "bf16";
    else if (t.includes("float16") || t === "fp16" || t === "half") key = "fp16";
    else if (t.includes("float8") || t.includes("fp8")) key = "fp8";
    else if (t.includes("int8")) key = "int8";
    else if (t.includes("int4") || t.includes("uint4")) key = "int4";
    return key ? { weight: key, act: key } : null;
  }

  function normalizeModel(raw, fallbackName) {
    if (!raw || typeof raw !== "object") throw new Error("config 不是合法 JSON 对象");
    // 多模态：优先 text_config
    const c = raw.text_config && typeof raw.text_config === "object"
      ? Object.assign({}, raw, raw.text_config)
      : raw;

    const hidden = num(c.hidden_size || c.d_model || c.n_embd);
    if (!hidden) throw new Error("config 缺少 hidden_size 字段");

    const layers = num(c.num_hidden_layers || c.n_layer || c.num_layers);
    const heads = num(c.num_attention_heads || c.n_head || c.num_heads);
    if (!layers || !heads) throw new Error("config 缺少层数或注意力头数");

    const kvHeads = num(c.num_key_value_heads, heads);
    const headDim = num(c.head_dim, Math.round(hidden / heads));
    const inter = num(c.intermediate_size || c.ffn_dim || c.d_ff, hidden * 4);
    const vocab = num(c.vocab_size, 32000);
    const maxPos = num(c.max_position_embeddings, 4096);
    const tied = !!c.tie_word_embeddings;

    const isMLA = num(c.kv_lora_rank) > 0;
    const kvLoraRank = num(c.kv_lora_rank);
    const qkNope = num(c.qk_nope_head_dim, headDim);
    const qkRope = num(c.qk_rope_head_dim, 0);
    const vHeadDim = num(c.v_head_dim, headDim);
    const qLoraRank = num(c.q_lora_rank, 0);
    /* LoRA 分解的输出投影（DeepSeek-V4.1 等）：heads×v → o_lora_rank → hidden，
     * 权重为 heads·vHeadDim·o + o·hidden，而不是 heads·vHeadDim·hidden。 */
    const oLoraRank = num(c.o_lora_rank, 0);
    /* per-head QK RMSNorm（Qwen3 / GLM4-MoE / GLM-MoE-DSA / MiniMax-M2 等）：
     * 在 qkv_proj 之后、attention 之前分别对 Q/K 的 head_dim 做 RMSNorm。
     * config 未显式声明时按 model_type 推断；可用 qk_norm=false 覆盖。 */
    const modelType = String(c.model_type || "").toLowerCase();
    const qkNorm = c.qk_norm != null
      ? !!c.qk_norm
      : /^(qwen3|glm4_moe|glm_moe_dsa|minimax_m2)/.test(modelType);

    const nRouted = num(c.n_routed_experts || c.num_local_experts || c.num_experts || c.moe_num_experts);
    const topk = num(c.num_experts_per_tok || c.moe_topk || c.num_selected_experts, 2);
    const nShared = num(c.n_shared_experts, 0);
    /* 零计算专家（LongCat-Flash）：只参与路由，不产生专家 GEMM。
     * zero_expert_num 为池中零计算专家数；命中这些专家的 top-k 槽位
     * 不增加激活参数与专家计算量。 */
    const zeroExpertNum = Math.max(0, Math.round(num(c.zero_expert_num, 0)));
    const routerExperts = nRouted + zeroExpertNum;
    const zeroExpertShare = zeroExpertNum > 0
      ? clamp(num(c.zero_expert_share, zeroExpertNum / Math.max(1, routerExperts)), 0, 0.95)
      : 0;
    /* 平均有效专家数：top-k 槽位中按比例落到零计算专家。 */
    const effectiveTopk = Math.max(0, topk * (1 - zeroExpertShare));
    const moeInter = num(c.moe_intermediate_size, inter);
    /* 共享专家的中间维：多数模型与路由专家相同，但 Hunyuan v1 的
     * `shared_mlp` 使用 dense `intermediate_size`，不是 moe_intermediate_size。
     * 可用 shared_expert_intermediate_size 显式覆盖。 */
    const sharedExpertInter = num(
      c.shared_expert_intermediate_size || c.shared_expert_inter,
      /^hunyuan_v1_moe/.test(modelType) ? inter : moeInter);
    /* Qwen3.5/Next 系的门控：attention 输出门（q_proj 额外输出 gate，
     * attn_out * sigmoid(gate)）与共享专家门（hidden→1 的 sigmoid 缩放）。 */
    const attnOutputGate = !!c.attn_output_gate;
    const sharedExpertGate = !!c.shared_expert_gate;
    /* 线性注意力实现：kda（Kimi Delta Attention）/ gdn / lightning。
     * 目前仅 KDA 展开完整算子链，其余保持原有近似。 */
    const linearAttnKind = String(c.linear_attn_kind || "").toLowerCase();
    /* LatentMoE：路由专家在更窄的 latent 空间计算（Kimi K3/K3.1 为 3584），
     * MoE 前有 hidden→latent 下投影、专家后有 latent→hidden 上投影；
     * 共享专家仍在 hidden 空间。routed_expert_hidden_size 缺省表示标准 MoE。 */
    const routedExpertHiddenRaw = Math.round(num(c.routed_expert_hidden_size, 0));
    const moeLatent = routedExpertHiddenRaw > 0 && routedExpertHiddenRaw < hidden
      ? routedExpertHiddenRaw : 0;
    const latentMoeNorm = !!c.latent_moe_use_norm;
    const firstDense = num(c.first_k_dense_replace, 0);
    const isMoE = nRouted > 1;

    const denseLayers = isMoE ? clamp(firstDense, 0, layers) : layers;
    const moeLayers = layers - denseLayers;

    /* --- 稀疏注意力（CSA / DSA / NSA 类） ---
     * 这类结构不再对全部历史 token 做 O(L²) 注意力，而是：
     *   1. 用轻量 indexer/lightning 分支为每个 query 选出 top-k 个相关 token
     *   2. 只在这 k 个 token 上做注意力（k 远小于 L，通常 2K~8K）
     *   3. 常与线性注意力层交错（如 3:1），线性层 O(L)
     * 建模参数：
     *   sparse_attn_topk     每 query 选中的 token 数（默认 2048）
     *   sparse_attn_indexer  是否计入 indexer 开销（默认 true）
     */
    const sparseTopk = num(c.sparse_attn_topk || c.index_topk || c.dsa_topk, 0);
    const isSparse = sparseTopk > 0;
    const sparseIndexer = c.sparse_attn_indexer !== false;
    /* Lightning indexer（DSA）结构：H_I 个 query 头共享同一份 key。
     *   index_n_heads   indexer query 头数（DeepSeek-V4 为 64，GLM-5.3 为 32）
     *   index_head_dim  indexer 头维 / 每 token 的 index key 维度（通常 128）
     * 每个 token 的 index KV 只有 index_head_dim 个元素，而不是 H_I × d_I。 */
    const indexHeads = Math.max(1, Math.round(num(c.index_n_heads, 64)));
    const indexDim = Math.max(1, Math.round(num(c.index_head_dim, 128)));
    /* indexer 独立精度：lightning indexer 的权重/激活/KV 精度通常与主模型
     * 解耦（主模型 MXFP4 权重 + MXFP8 激活，indexer 常跑 MXFP4/FP8）。
     * 默认 MXFP4；可由 config 的 indexer_prec 覆盖，也可在 UI 中切换。 */
    const indexerPrec = c.indexer_prec || c.sparse_indexer_prec || "mxfp4";

    /* --- CSA 序列压缩 ---
     * 压缩稀疏注意力（CSA）除 top-k 选择外，还会把 KV Cache 的**序列长度**
     * 按比例 R 压缩：每 R 个 token 合并为 1 个 KV 条目。此时
     *   - KV 容量按 ceil(L/R) 计；
     *   - decode 的 KV 读取跨度、indexer/attention 的打分跨度按 ceil(L/R) 计；
     *   - query 数仍是实际 token 数（压缩的是 KV，不是 query）。
     * 默认 1（不压缩）；由 config 的 kv_compress_ratio 指定。 */
    const kvCompressRatio = Math.max(1, Math.round(num(
      c.kv_compress_ratio || c.csa_compress_ratio || c.kv_compress, 1)));
    /* 稀疏层在压缩历史之外叠加的原始滑动窗口（V4.1：sliding_window=128）。
     * 与 sliding_window 分开：后者用于 SWA-only 层，sparse_window 用于
     * 「窗口 + 压缩历史」的混合层。 */
    const sparseWindow = Math.max(0, Math.round(num(c.sparse_window, 0)));

    /* --- mHC（multi-Head Compression / hyper-connections） ---
     * 残差流扩成 hc_mult 条：每个子层前 pre 压成一条、后 post 分发回多条，
     * comb 在流间做动态混合。hc_mult=1 即普通单流 Transformer。
     * 该结构不改变 Attention/MLP 本身的形状，只增加残差流的读写与混合开销。 */
    const hcMult = Math.max(1, Math.round(num(
      c.hc_mult || c.mhc_mult || c.hc_streams, 1)));
    /* 压缩器投影瓶颈维：默认与 MLA latent KV 同宽（GQA 则取 2×headDim）。 */
    const mhcCompressDimRaw = Math.round(num(c.mhc_compress_dim, 0));
    const mhcCompressDim = mhcCompressDimRaw > 0
      ? mhcCompressDimRaw
      : (isMLA ? (kvLoraRank + qkRope) : (2 * headDim));

    /* --- 滑动窗口注意力（SWA） ---
     * 混合模型（如 HYV4 Flash）在部分层使用局部窗口注意力：
     * 计算只覆盖最近 window 个 token，KV 也只保留窗口内的部分。
     * swa_num_attention_heads 可与主注意力不同（本例 64 vs 32）。 */
    const slidingWindow = num(c.sliding_window || (Array.isArray(c.window_size) ? c.window_size[0] : 0), 0);
    const swaHeads = num(c.swa_num_attention_heads, 0);

    /* --- 层类型分组 ---
     * 支持同一模型内不同层采用不同 Attention（全注意力/线性注意力/MLA/稀疏/滑动窗口）
     * 与不同 FFN（Dense/MoE）。相同类型的层归为一组并记录循环次数。
     */
    const layerGroups = deriveLayerGroups(c, {
      layers, isMoE, isMLA, denseLayers, moeLayers, isSparse,
      heads, kvHeads, slidingWindow, swaHeads
    });

    /* --- 每层参数 ---
     * 混合注意力模型的各层头数可能不同（如 SWA 层 64 头、主注意力 32 头），
     * 因此按层分组分别计算注意力参数，而不是统一乘总层数。 */
    const attnParamsFor = (h, kvh) => {
      const hh = Math.max(1, num(h, heads));
      const kk = Math.max(1, num(kvh, kvHeads));
      if (isMLA) {
        const qkHead = qkNope + qkRope;
        const q = qLoraRank > 0
          ? hidden * qLoraRank + qLoraRank * hh * qkHead
          : hidden * hh * qkHead;
        const kva = hidden * (kvLoraRank + qkRope);
        const kvb = kvLoraRank * hh * (qkNope + vHeadDim);
        const o = oLoraRank > 0
          ? hh * vHeadDim * oLoraRank + oLoraRank * hidden
          : hh * vHeadDim * hidden;
        return q + kva + kvb + o;
      }
      return hidden * hh * headDim
        + 2 * hidden * kk * headDim
        + hh * headDim * hidden
        + (attnOutputGate ? hidden * hh * headDim : 0)
        + (qkNorm ? 2 * headDim : 0);
    };
    const attnParams = attnParamsFor(heads, kvHeads);
    let attnParamsTotal = layers * attnParams;
    if (layerGroups && layerGroups.length) {
      attnParamsTotal = layerGroups.reduce((sum, g) =>
        sum + g.count * attnParamsFor(g.heads, g.kvHeads), 0);
    }

    const denseMlp = 3 * hidden * inter;
    /* 路由专家在 latent 空间；共享专家仍在 hidden 空间。
     * LatentMoE 另有每层 hidden→latent 下投影 + latent→hidden 上投影。 */
    const routedExpert = 3 * (moeLatent || hidden) * moeInter;
    const sharedExpert = 3 * hidden * sharedExpertInter;
    const latentProj = moeLatent ? 2 * hidden * moeLatent : 0;
    const moeMlpTotal = isMoE
      ? nRouted * routedExpert + nShared * sharedExpert + hidden * nRouted + latentProj
      : 0;
    const moeMlpActive = isMoE
      ? effectiveTopk * routedExpert + nShared * sharedExpert
        + hidden * routerExperts + latentProj
      : 0;

    const mlpTotal = denseLayers * denseMlp + moeLayers * moeMlpTotal;
    const mlpActive = denseLayers * denseMlp + moeLayers * moeMlpActive;

    const embedParams = vocab * hidden;
    const lmHeadParams = tied ? 0 : vocab * hidden;

    let paramsTotal = attnParamsTotal + mlpTotal + embedParams + lmHeadParams;
    let paramsActive = attnParamsTotal + mlpActive + embedParams + lmHeadParams;

    /* 官方公布参数覆盖：部分新架构（LatentMoE、Causal-Encoder-Decoder 等）
     * 无法用标准 FFN 公式还原，允许 config 显式给出官方值。
     * 同时按比例缩放专家参数，使算子级建模与官方规模一致。 */
    const officialTotal = num(c.official_total_params, 0);
    const officialActive = num(c.official_active_params, 0);
    let paramScale = 1;
    if (officialTotal > 0) {
      /* Engram 查表参数不是矩阵乘参数：若官方总参**包含** Engram（如
       * Hunyuan 4.0 Flash 的 224B 含 64B Engram），缩放专家算力时必须先剔除，
       * 否则会把专家 GEMM 高估 40% 以上。DeepSeek-V4.1 的 552B 本身不含
       * Engram，故不设该标记。 */
      const engramInTotal = c.official_includes_engram
        ? num(c.engram && c.engram.params, 0) : 0;
      const transformerTotal = Math.max(1, officialTotal - engramInTotal);
      paramScale = transformerTotal / Math.max(1, paramsTotal);
      const ratio = paramsActive / Math.max(1, paramsTotal);
      paramsTotal = officialTotal;
      paramsActive = officialActive > 0 ? officialActive : transformerTotal * ratio;
    }

    /* Engram 条件记忆（DeepSeek-V4.1）：n-gram 查表，不产生矩阵计算。
     * 表常驻 Host DDR，按 token 查表后经 PCIe/H2D 搬到设备。 */
    const engram = parseEngram(c);
    const vision = parseVision(raw.vision_config || c.vision_config, hidden);

    return {
      name: fallbackName || c._name_or_path || c.model_type || "custom-model",
      type: c.model_type || "custom",
      hidden, layers, heads, kvHeads, headDim, inter, vocab, maxPos, tied,
      isMLA, kvLoraRank, qkNope, qkRope, vHeadDim, qLoraRank, oLoraRank, qkNorm,
      isMoE, nRouted, topk, nShared, moeInter, sharedExpertInter, firstDense,
      attnOutputGate, sharedExpertGate, linearAttnKind,
      moeLatent, latentMoeNorm,
      zeroExpertNum, routerExperts, effectiveTopk,
      denseLayers, moeLayers, layerGroups,
      isSparse, sparseTopk, sparseIndexer, indexHeads, indexDim, indexerPrec,
      kvCompressRatio, sparseWindow,
      hcMult, mhcCompressDim,
      slidingWindow, swaHeads,
      /* 线性注意力（KDA / GDN 等）的循环状态精度：
       * 状态不随序列增长，但每层每请求固定占用 heads × d × d × bytes。
       * 默认 FP32（KDA 参考实现），可用 config 的 linear_state_bytes 覆盖。 */
      linearStateBytes: num(c.linear_state_bytes || c.kda_state_bytes, 4),
      engram, vision,
      attnParams, denseMlp, moeExpert: routedExpert, moeMlpTotal, moeMlpActive,
      embedParams, lmHeadParams,
      paramsTotal, paramsActive, paramScale,
      official: officialTotal > 0,
      /* Causal-Encoder-Decoder 非对称结构（如 DeepSeek-V4.1）：
       * Prefill 只计算前 prefillLayers 层的完整 forward（Attention + FFN/MoE），
       * 这些层产生 KV Cache；后续层直接复用已生成的 KV Cache，不再参与 Prefill 计算。
       * 由 config 的 prefill_layers 指定（缺省 = 全部层，即普通模型）。 */
      prefillLayers: (() => {
        const v = num(c.prefill_layers, 0);
        return v > 0 ? Math.min(layers, Math.round(v)) : layers;
      })(),
      // 官方权重/激活/KV 精度（预设可写在 config 内或预设顶层；
      // 其次从 config 的 dtype / torch_dtype 推断权重与激活精度）
      defaultPrec: c.defaultPrec || raw.defaultPrec || inferPrecFromDtype(c.dtype || c.torch_dtype),
      /* Attention Q 的数据格式：模型显式定义优先（defaultPrec.q 或 config 的
       * q_dtype/q_precision/q_format），否则默认 BF16。K/V 仍用 KV Cache 精度。 */
      qPrec: (() => {
        const dp = c.defaultPrec || raw.defaultPrec;
        if (dp && dp.q) return dp.q;
        const qd = inferPrecFromDtype(
          c.q_dtype || c.q_precision || c.q_format || c.attention_q_dtype);
        return qd ? qd.weight : "bf16";
      })(),
      /* 线性注意力（GDN / KDA 等）的数据格式：模型显式定义优先
       * （defaultPrec.linear 或 config 的 linear_* 字段），否则默认 BF16。 */
      linearPrec: (() => {
        const dp = c.defaultPrec || raw.defaultPrec;
        if (dp && dp.linear) return dp.linear;
        const ld = inferPrecFromDtype(
          c.linear_dtype || c.linear_precision || c.linear_format ||
          c.linear_attn_dtype || c.gdn_dtype || c.kda_dtype);
        return ld ? ld.weight : "bf16";
      })(),
      raw: c
    };
  }

  /* ---------------- 层类型分组 ----------------
   * 从 config 中识别：
   *   - 注意力类型：全注意力 / 线性注意力 / MLA（按层列表或比例）
   *   - FFN 类型：Dense / MoE（first_k_dense_replace 或 mlp_layer_types）
   * 输出有序分组，每组 { attn, ffn, count, layers, label }
   */
  function deriveLayerGroups(c, ctx) {
    const { layers, isMoE, isMLA, denseLayers, moeLayers, isSparse } = ctx;
    const heads = num(ctx.heads, 0);
    const kvHeads = num(ctx.kvHeads, heads);
    const slidingWindow = num(ctx.slidingWindow, 0);
    const swaHeads = num(ctx.swaHeads, 0);

    /* ---- 1. 解析注意力类型序列 ---- */
    // 显式层列表优先
    const attnTypeList = c.attn_type_list || c.attention_type_list || c.layer_types;
    let attnSeq = null;
    if (Array.isArray(attnTypeList) && attnTypeList.length === layers) {
      attnSeq = attnTypeList.map(v => {
        if (typeof v === "string") {
          const t = v.toLowerCase();
          // 滑动窗口注意力：局部窗口，计算与 KV 都只覆盖 window 个 token
          if (t.includes("sliding") || t.includes("window") || t.includes("local")) return "sliding";
          if (t.includes("linear") || t.includes("recurrent") || t.includes("kda") || t.includes("gdn")) return "linear";
          if (t.includes("sparse") || t.includes("dsa") || t.includes("csa") || t.includes("nsa")) return "sparse";
          if (t.includes("mla")) return "mla";
          return "full";
        }
        // 0 = 全注意力, 1 = 线性注意力（MiniMax 约定）
        return Number(v) === 1 ? "linear" : "full";
      });
    }
    /* swa_pattern：0/1 标记哪些层使用滑动窗口（HYV4 等混合模型）。
     * 仅在缺少显式 layer_types 时使用。 */
    if (!attnSeq && Array.isArray(c.swa_pattern) && c.swa_pattern.length === layers) {
      attnSeq = c.swa_pattern.map(v => Number(v) === 1 ? "sliding" : "full");
    }

    // 周期模式：如 "每 7 层线性 + 1 层全注意力"
    if (!attnSeq) {
      // 混合比例写法 "7:1" = 每 7 层线性后接 1 层全注意力
      const pattern = String(c.attn_hybrid_pattern || "").match(/(\d+)\s*:\s*(\d+)/);
      const period = num(c.attn_linear_period || c.linear_attn_period, 0);
      const linearCount = num(c.attn_linear_layers || c.num_linear_attention_layers, 0);
      /* 混合周期中的「非线性格」类型：默认 full；
       * GLM-5.3-Flash 等模型为 linear + sparse（DSA）交错。 */
      const fullKind = (() => {
        const t = String(c.attn_hybrid_full_type || "").toLowerCase();
        if (t.includes("sparse") || t.includes("dsa")) return "sparse";
        if (t.includes("mla")) return "mla";
        if (t.includes("sliding") || t.includes("window")) return "sliding";
        return "full";
      })();
      if (pattern) {
        const lin = Math.max(1, Number(pattern[1]));
        const full = Math.max(1, Number(pattern[2]));
        const cycle = lin + full;
        // 起始类型：默认线性优先；Kimi KDA 等为首层全注意力
        const startFull = String(c.attn_hybrid_start || "").toLowerCase() === "full";
        attnSeq = [];
        for (let i = 0; i < layers; i++) {
          const pos = i % cycle;
          const isFull = startFull ? (pos < full) : (pos >= lin);
          attnSeq.push(isFull ? fullKind : "linear");
        }
      } else if (period > 1) {
        attnSeq = [];
        for (let i = 0; i < layers; i++) {
          attnSeq.push(((i + 1) % period === 0) ? fullKind : "linear");
        }
      } else if (linearCount > 0 && linearCount < layers) {
        // 前 N 层线性，其余按非线性格类型
        attnSeq = [];
        for (let i = 0; i < layers; i++) {
          attnSeq.push(i < linearCount ? "linear" : fullKind);
        }
      }
    }

    // 默认：全部同一类型（稀疏注意力模型标记为 sparse）
    const fullType = isSparse ? "sparse" : (isMLA ? "mla" : "full");
    if (!attnSeq) {
      attnSeq = new Array(layers).fill(fullType);
    } else {
      // 显式给出的类型保留，其余按该模型的主注意力类型
      attnSeq = attnSeq.map(t =>
        (t === "linear" || t === "sliding" || t === "sparse" || t === "mla") ? t : fullType);
    }

    /* ---- 2. 解析 FFN 类型序列 ---- */
    let ffnSeq = null;
    const mlpTypes = c.mlp_layer_types;
    if (Array.isArray(mlpTypes) && mlpTypes.length === layers) {
      /* 不同框架的写法：moe / sparse / expert 都表示专家层，
       * dense / mlp 表示稠密层（HYV4 等模型使用 "sparse"）。 */
      ffnSeq = mlpTypes.map(v => {
        const t = String(v).toLowerCase();
        return (t.includes("moe") || t.includes("sparse") || t.includes("expert")) ? "moe" : "dense";
      });
    }
    if (!ffnSeq) {
      ffnSeq = [];
      for (let i = 0; i < layers; i++) {
        ffnSeq.push(isMoE ? (i < denseLayers ? "dense" : "moe") : "dense");
      }
    }

    /* ---- 3. 按类型归类（相同类型合并，记录层范围与循环次数） ---- */
    const byKey = new Map();
    for (let i = 0; i < layers; i++) {
      const attn = attnSeq[i];
      const ffn = ffnSeq[i];
      /* 滑动窗口层可能使用独立的头数（swa_num_attention_heads）。 */
      const gHeads = attn === "sliding" && swaHeads > 0 ? swaHeads : heads;
      const key = attn + "|" + ffn + "|" + gHeads;
      let g = byKey.get(key);
      if (!g) {
        g = {
          key, attn, ffn, heads: gHeads, kvHeads,
          window: attn === "sliding" ? slidingWindow : 0,
          count: 0, indices: []
        };
        byKey.set(key, g);
      }
      g.count++;
      g.indices.push(i);
    }

    return Array.from(byKey.values()).sort((a, b) => a.indices[0] - b.indices[0]).map(g => {
      // 连续层合并为区间，非连续则标注交错分布
      const ranges = [];
      let s = g.indices[0], prev = g.indices[0];
      for (let i = 1; i < g.indices.length; i++) {
        const cur = g.indices[i];
        if (cur === prev + 1) { prev = cur; continue; }
        ranges.push([s, prev]);
        s = cur; prev = cur;
      }
      ranges.push([s, prev]);
      const seg = r => r[0] === r[1] ? `L${r[0]}` : `L${r[0]}-L${r[1]}`;
      const rangeText = ranges.length === 1
        ? seg(ranges[0])
        : ranges.slice(0, 3).map(seg).join(", ") + (ranges.length > 3 ? ` …（共 ${ranges.length} 段）` : "");
      return {
        attn: g.attn,
        ffn: g.ffn,
        heads: g.heads,
        kvHeads: g.kvHeads,
        window: g.window,
        count: g.count,
        start: g.indices[0],
        end: g.indices[g.indices.length - 1],
        ranges,
        label: `${attnLabel(g.attn)} + ${ffnLabel(g.ffn)}`,
        range: rangeText
      };
    });
  }

  function attnLabel(t) {
    return {
      full: "全注意力", linear: "线性注意力", mla: "MLA",
      sparse: "稀疏注意力", sliding: "滑动窗口注意力"
    }[t] || t;
  }
  function ffnLabel(t) {
    return { dense: "Dense", moe: "MoE" }[t] || t;
  }

  /* ---------------- 精度 ----------------
   * 精度按权重 / 激活 / KV / Q / 线性注意力五个维度分别配置：
   *   { weight: "fp8", act: "bf16", kv: "fp8", q: "bf16", linear: "bf16" }
   * 算力档位由激活精度决定（矩阵乘在激活 dtype 下执行）。
   * Q 只影响 Attention 的 Q 张量读写与 QK/PV 计算精度；K/V 沿用 KV Cache 精度。
   * linear 只影响线性注意力（GDN / KDA 等）的 Q/K/V 与计算精度，默认 BF16。
   */
  /* 量化格式的等效字节宽度 = 数值位宽 + scale 开销。
   * MXFP4/MXFP8 每 32 元素 1B E8M0、NVFP4 每 16 元素 1B E4M3、
   * INT8/INT4 每 128 元素 4B（FP16 scale + zero-point）、FP8 每 128 元素 4B。 */
  function precisionEffBytes(p) {
    const g = num(p.scaleGroup, 0);
    return p.bytes + (g > 0 ? num(p.scaleBytes, 0) / g : 0);
  }

  function precisionInfo(key) {
    const P = global.IE_DATA.PRECISIONS;
    const p = P[key] || P.bf16;
    if (p.effBytes != null) return p;
    let cached = PREC_CACHE.get(p);
    if (!cached) {
      /* 不修改共享的 PRECISIONS 对象：缓存带 effBytes 的副本。 */
      cached = Object.assign({}, p, { effBytes: precisionEffBytes(p) });
      PREC_CACHE.set(p, cached);
    }
    return cached;
  }

  function precisionSpec(spec) {
    if (typeof spec === "string") {
      const p = precisionInfo(spec);
      return {
        weightKey: spec, actKey: spec, kvKey: spec, qKey: spec, linearKey: spec,
        weightBytes: p.effBytes, actBytes: p.effBytes, kvBytes: p.effBytes,
        qBytes: p.effBytes, linearBytes: p.effBytes,
        weightRawBytes: p.bytes, actRawBytes: p.bytes, kvRawBytes: p.bytes,
        qRawBytes: p.bytes, linearRawBytes: p.bytes,
        weightScaleBytes: p.effBytes - p.bytes,
        actScaleBytes: p.effBytes - p.bytes,
        kvScaleBytes: p.effBytes - p.bytes,
        qScaleBytes: p.effBytes - p.bytes,
        linearScaleBytes: p.effBytes - p.bytes,
        computeKey: p.computeKey
      };
    }
    const s = spec || {};
    const w = precisionInfo(s.weight || "bf16");
    const a = precisionInfo(s.act || "bf16");
    const k = precisionInfo(s.kv || "bf16");
    /* Q / 线性注意力默认 BF16：模型未定义时不继承激活精度。 */
    const q = precisionInfo(s.q || "bf16");
    const ln = precisionInfo(s.linear || "bf16");
    return {
      weightKey: s.weight || "bf16",
      actKey: s.act || "bf16",
      kvKey: s.kv || "bf16",
      qKey: s.q || "bf16",
      linearKey: s.linear || "bf16",
      weightBytes: w.effBytes,
      actBytes: a.effBytes,
      kvBytes: k.effBytes,
      qBytes: q.effBytes,
      linearBytes: ln.effBytes,
      weightRawBytes: w.bytes,
      actRawBytes: a.bytes,
      kvRawBytes: k.bytes,
      qRawBytes: q.bytes,
      linearRawBytes: ln.bytes,
      weightScaleBytes: w.effBytes - w.bytes,
      actScaleBytes: a.effBytes - a.bytes,
      kvScaleBytes: k.effBytes - k.bytes,
      qScaleBytes: q.effBytes - q.bytes,
      linearScaleBytes: ln.effBytes - ln.bytes,
      computeKey: a.computeKey
    };
  }

  /* QK^T / PV 的混合精度：Q 与 KV 格式不同时，张量核按两者中更宽的精度执行
   * （BF16 > FP8 > FP4）。返回对应的精度 key，供 chipPeak 选算力档位。 */
  const PREC_RANK = { fp4: 0, fp8: 1, bf16: 2, fp16: 2 };
  function higherPrecKey(a, b) {
    const ra = PREC_RANK[precisionInfo(a).computeKey];
    const rb = PREC_RANK[precisionInfo(b).computeKey];
    return (ra != null ? ra : 2) >= (rb != null ? rb : 2) ? a : b;
  }

  /* 算子的数据格式（输入 / 输出 / 权重 / KV / 计算单元）。
   * 默认由该算子的精度规格推导；特殊算子（反量化、KV 量化）显式覆盖。
   * 该元数据只用于明细展示，不参与耗时计算。 */
  function defaultOpFormats(p, kind, name) {
    const f = {
      in: p.actKey,
      out: p.actKey,
      weight: kind === "linear" ? p.weightKey : null,
      kv: null,
      /* Attention 的 Q/K/V 分别展示：Q 用独立精度，K/V 沿用 KV Cache。 */
      q: kind === "attention" ? p.qKey : null,
      k: kind === "attention" ? p.kvKey : null,
      v: kind === "attention" ? p.kvKey : null,
      compute: kind === "elementwise" ? "vector" : p.computeKey
    };
    if (name === "embedding") {
      f.in = "int32"; f.out = p.actKey; f.compute = "hbm";
    } else if (name === "weight_dequant") {
      f.in = p.weightKey; f.out = p.actKey; f.weight = null; f.compute = "vector";
    } else if (name === "kv_quant") {
      f.in = p.actKey; f.out = p.kvKey; f.kv = p.kvKey; f.compute = "vector";
    } else if (name === "kv_dequant") {
      f.in = p.kvKey; f.out = p.actKey; f.kv = p.kvKey; f.compute = "vector";
    }
    return f;
  }

  function chipPeak(chip, precKey) {
    const p = precisionSpec(precKey);
    if (p.computeKey === "fp8") return num(chip.fp8, chip.bf16 * 2);
    if (p.computeKey === "fp4") return num(chip.fp4, num(chip.fp8, chip.bf16 * 2) * 2);
    return num(chip.bf16);
  }

  /* Vector（向量/SIMD）算力：norm、激活、残差等 elementwise 算子的执行单元。
   * 默认取矩阵算力的 1/16（典型 NPU/GPU 的 vector : cube 比例），可用 chip.vector 覆盖。 */
  function chipVectorPeak(chip) {
    return num(chip.vector, num(chip.bf16) / 16) * 1e12 * num(chip.computeEff, 0.7);
  }

  /* 算子头尾开销（us / kernel）：kernel 派发、流水填充/排空与尾块的
   * **不可掩盖**固定成本，作为每个 kernel 的下限。
   * 默认按芯片系列取：
   *   910 系列 3.5us、950 系列 2.1us、GPU（NVIDIA/AMD）1.5us。
   * 可由芯片字段 kernelFloorUs 显式覆盖（硬件编辑表单可改）。 */
  function chipKernelFloorUs(chip) {
    if (!chip) return GRAPH_KERNEL_FLOOR_US;
    const explicit = num(chip.kernelFloorUs, 0);
    if (explicit > 0) return explicit;
    const tag = `${chip.id || ""} ${chip.name || ""}`;
    if (/950/.test(tag)) return 2.1;
    if (/910/.test(tag)) return 3.5;
    const vs = VENDOR_SPEC[chip.vendor] || VENDOR_SPEC.NVIDIA;
    return num(vs.kernelFloorUs, GRAPH_KERNEL_FLOOR_US);
  }

  /* 按算子类型的固定头尾开销（us/kernel）。
   * 评估口径是 **roofline 极限性能**：固定开销只保留不可掩盖的 kernel 头尾
   * 成本（由 chipKernelFloorUs 决定），不再按算子类型或精度额外放大。
   * 若某款芯片确有更细的实测依据，可用 chip.kindFloorUs / chip.mmaFloorUs
   * 显式覆盖，但默认不引入。 */
  function chipKindFloorUs(chip, kind, baseUs) {
    /* baseUs 由调用方（buildOps）预先算好并透传，避免逐算子重复解析芯片名。 */
    const base = baseUs != null ? baseUs : chipKernelFloorUs(chip);
    const explicit = chip && chip.kindFloorUs;
    if (explicit && typeof explicit === "object") {
      const us = num(explicit[kind], 0);
      if (us > 0) return us;
    }
    if (kind === "linear") {
      const us = num(chip && chip.mmaFloorUs, 0);
      if (us > 0) return us;
    }
    return base;
  }

  /* ---------------- 并行策略解析（对齐 vLLM / vLLM-Ascend） ----------------
   * vLLM 的并行维度是相互独立的三个轴：
   *   TP  tensor_parallel_size      切注意力头 / MLP 中间维 / 专家权重
   *   PP  pipeline_parallel_size    切层
   *   DP  data_parallel_size        复制模型，各副本处理不同请求
   * 世界规模 world = TP × PP × DP，卡数即 world。
   *
   * EP（enable_expert_parallel）不是独立的乘数：它把专家分摊到
   * 「TP × DP」这个 rank 空间上（PP 不参与专家切分），
   * 因此 EP 度 = min(TP × DP, nRouted)，且 world 不变。
   * 例：vLLM-Ascend 推荐的 Prefill「DP 2 / TP 8 / EP 16」即 world=16、EP=16。
   *
   * Attention：TP>1 时按头切分；否则各 DP 副本独立处理自己的请求
   * （即 vLLM 的 DP attention），attnDp = DP。
   */
  function resolveParallel(model, par) {
    const p = par || {};
    const tp = Math.max(1, num(p.tp, 1));
    const pp = Math.max(1, num(p.pp, 1));
    const epIn = Math.max(1, num(p.ep, 1));
    // 兼容旧调用：只给 EP 未给 DP 时，DP 取 EP（TP=1 时二者等价）
    const dpIn = num(p.dp, 0);
    const dp = dpIn > 0 ? Math.max(1, dpIn) : (epIn > 1 ? epIn : 1);
    /* Context Parallel（长序列低时延）：
     *   PCP（prefill_context_parallel_size）：切分 prefill 的 token 序列，
     *     是独立并行维度，会**增加卡数**（world = TP × PP × DP × PCP）；
     *   DCP（decode_context_parallel_size）：在 TP 组内沿序列切分 KV Cache，
     *     不增加卡数，用于消除 GQA/MLA 的 KV 冗余副本（要求 DCP | TP）。
     * 两者可独立启用；同时启用时 KV 的序列切分度为 PCP × DCP。 */
    const pcp = Math.max(1, num(p.pcp, 1));
    let dcp = Math.max(1, num(p.dcp, 1));
    if (tp % dcp !== 0) dcp = 1;   // vLLM 约束：无 PCP 时 DCP 必须整除 TP
    const kvShard = Math.max(1, pcp * dcp);
    const world = tp * pp * dp * pcp;
    /* EP 的 rank 空间是 TP × DP（PP 不参与专家切分）。
     * 因此只要 TP×DP > 1 且模型是 MoE，专家就应该被分摊；
     * 之前只在 epIn>1 || dp>1 时开启，漏掉了 TP>1 的场景，
     * 导致 TP=8/DP=1 时 EP 退化为 1、每卡被迫加载全部 256 个专家权重。 */
    const expertRanks = Math.max(1, tp * dp);
    const epOn = model.isMoE && p.epEnabled !== false
      && (p.epEnabled === true || epIn > 1 || expertRanks > 1);
    const ep = epOn ? Math.min(expertRanks, Math.max(1, model.nRouted)) : 1;
    return { tp, pp, dp, ep, pcp, dcp, kvShard, cards: world, world, epEnabled: epOn, expertRanks };
  }

  /* ---------------- 单算子建模 ---------------- */
  function makeOp(name, kind, flops, bytes, meta) {
    return {
      name, kind,
      flops: Math.max(0, flops),
      bytes: Math.max(0, bytes),
      meta: meta || {}
    };
  }

  // 固定开销：kernel 启动 + 同步
  const STEP_OVERHEAD_S = 0.0003;        // 每步 0.3ms
  // 集合通信基础开销改用芯片 collUs（见 VENDOR_SPEC / commFixed），不再用全局常量

  /* ---------------- 执行单元与基础开销参数 ----------------
   * 各厂商算子库（CUDA/cuBLAS/cuDNN、CANN/aclNN、ROCm/hipBLASLt）的 kernel
   * 耗时都由三部分组成：
   *   1) 计算时间   FLOPs / (峰值算力 × 有效利用率)
   *   2) 访存时间   Bytes / (HBM 峰值带宽 × 有效利用率)
   *   3) 基础开销   kernel launch + 调度/同步 + 流水填充与尾块
   * 其中有效利用率不是常数：受 tile 量化（wave/tail）、累加深度 K、
   * 行宽 M 与访存粒度共同影响，小算子会显著偏离峰值。
   *   tileM/tileN  : 单核 MMA/Cube 的输出分块（NVIDIA 128×128、昇腾 Cube 128×128）
   *   launchUs     : 单次 kernel launch 的端到端延迟（含驱动/流调度）
   *   floorRatio   : 即使无 launch 开销，kernel 仍有流水填充/排空的最小占比
   *   vecWidth     : 向量单元单次处理的元素数（SIMD 宽度）
   *   memRow       : 访存达到满带宽所需的最小连续行宽（字节）
   */
  const VENDOR_SPEC = {
    /* schedBaseUs / schedPerReqUs / schedPerTokenUs：
     * vLLM V1 每个 ITL 在 Host CPU 上执行 Batch Scheduler + 输入准备（block table、
     * slot mapping、采样元数据）的经验开销。vLLM-Ascend 的 Python 侧路径更长，
     * 默认值更高；可用芯片字段 schedBaseUs / schedPerReqUs / schedPerTokenUs 覆盖。 */
    NVIDIA: { tileM: 128, tileN: 128, cores: 132, launchUs: 2.6, collUs: 12, floorRatio: 0.5, vecWidth: 128, memRow: 4096,
      kernelFloorUs: 1.5,
      schedBaseUs: 100, schedPerReqUs: 2.0, schedPerTokenUs: 0.08, commFixedScale: 1.0 },
    AMD:    { tileM: 128, tileN: 128, cores: 304, launchUs: 3.0, collUs: 15, floorRatio: 0.55, vecWidth: 128, memRow: 4096,
      kernelFloorUs: 1.5,
      schedBaseUs: 120, schedPerReqUs: 2.4, schedPerTokenUs: 0.10, commFixedScale: 1.0 },
    Ascend: { tileM: 128, tileN: 128, cores: 32,  launchUs: 4.2, collUs: 20, floorRatio: 0.6, vecWidth: 256, memRow: 2048,
      kernelFloorUs: 3.5,
      schedBaseUs: 180, schedPerReqUs: 3.5, schedPerTokenUs: 0.15, commFixedScale: 1.4 }
  };

  /* ---------------- 理论 Roofline（无标定） ----------------
   * 时间域 Roofline：t = t_launch + max(t_compute, t_mem)
   *   t_mem = t_lat + traffic / (BW_peak × η_protocol)
   * 所有效率取协议/ISA 上限，不拟合实测：
   *   读 0.93（refresh 3–4% + ECC/命令总线 3%）
   *   写 0.92
   *   混合读写 0.93（上界假设分块读写、无总线转向损失；实测的转向损失即优化空间）
   *   L2 0.90（bank/port）
   *   Cube 发射率 0.95、Vector 发射率 0.90
   * 结果是实测的下界（性能上界），用于衡量优化空间。
   * 注意：这不是“带宽爬坡”；小 B 的上升来自 t_lat + t_launch 的常数项。 */
  const ROOFLINE_THEORY = {
    protocolRead: 0.93,
    protocolWrite: 0.92,
    turnaround: 1.0,
    l2: 0.90,
    issueCube: 0.95,
    issueVector: 0.90,
    latHbmUs: 0.45,
    latL2Us: 0.10
  };

  /* 形状效率系数（由 bench/ 下的实测数据校准，见 bench/calibration.md）
   *   tailAmp : 尾块量化损失幅度（stream-K 已把大部分尾块摊平，只留少量）
   *   kAmp/kTau: K 过浅时累加流水填充损失
   *   mAmp/mTau: M 过小时行方向并行损失
   * 校准依据：RTX 4090 + 昇腾 950DT 的 9 组 GEMM 形状实测上包络。 */
  const SHAPE_COEF = { tailAmp: 0.08, kAmp: 0.10, kTau: 96, mAmp: 0.12, mTau: 16 };

  /* 单 kernel 的 device 侧最短驻留时间（微秒）——仅在芯片既无 kernelFloorUs、
   * 也无法按系列判定时兜底。实际取值见 chipKernelFloorUs：
   * 910 系列 3.5us、950 系列 2.1us、GPU（NVIDIA/AMD）1.5us。 */
  const GRAPH_KERNEL_FLOOR_US = 1.0;

  /* tile 量化 + 流水效率：把输出矩阵切成 tile，铺到 cores 个执行单元上。
   * 输出 tile 数不足 cores 时，库（cuBLAS split-K / hipBLASLt / CANN）会把 K 维
   * 再切开并行累加，因此按 split-K 后的有效 tile 数计算占用率；
   * waves 非整数时最后一波是尾块，造成量化浪费。K 太浅时累加流水填不满，
   * M 太小时行方向并行不足。 */
  function tileEff(m, n, k, cores, vs, isCube, batch) {
    const c = SHAPE_COEF;
    const tm = vs.tileM, tn = vs.tileN;
    /* batch>1：多头/多请求的同类 GEMM 可同时铺到执行单元上，tile 总数按 batch 倍计。 */
    const tiles = Math.max(1, Math.ceil(m / tm) * Math.ceil(n / tn)) * Math.max(1, batch || 1);
    // split-K / stream-K：把 K 切给空闲的执行单元，上限受 K 的深度限制
    const splitK = Math.max(1, Math.min(Math.floor(cores / tiles), Math.floor(Math.max(1, k) / 128)));
    const effTiles = tiles * splitK;
    const waves = effTiles / cores;
    // 尾块：现代库（cuBLAS stream-K / CANN tiling）已能把尾块摊平，
    // 只保留少量量化损失；waves<1 时按实际占用比例线性折减
    const parEff = waves >= 1 ? 1 - c.tailAmp / Math.ceil(waves) : effTiles / cores;
    const kEff = isCube ? 1 - c.kAmp * Math.exp(-Math.max(1, k) / c.kTau) : 1;
    const mEff = 1 - c.mAmp * Math.exp(-Math.max(1, m) / c.mTau);
    return clamp(parEff * kEff * mEff, 0.02, 1);
  }

  /* 窄维 dense GEMM 的实测效率（950DT 487T，M=N=4096 扫描）：
   *   K 或 N = 128 → 81.0%，192 → 88.9%，256 → 92.4%，≥512 → 96~97%。
   * 注意力 kernel 的 QK^T 收缩维（headDim）与 PV 输出维（vDim）都是窄维，
   * 因此按这条实测曲线取形状效率，而不是假设能跑满大 GEMM 的 tile 效率。 */
  const NARROW_GEMM = { ceil: 0.97, amp: 0.5565, tau: 102.7 };
  function gemmNarrowEff(d) {
    return NARROW_GEMM.ceil
      - NARROW_GEMM.amp * Math.exp(-Math.max(1, d) / NARROW_GEMM.tau);
  }

  /* QK^T：收缩维是 headDim（窄 K），用实测窄维曲线替换 tileEff 的 K 深度折减；
   * PV：输出维是 vDim（窄 N），在 tileEff 之上叠加窄 N 折减。
   * 两者都保留 tile 量化与 M 方向并行的影响。 */
  function attnQkEff(m, n, k, heads, cores, vs) {
    const base = tileEff(m, n, k, cores, vs, true, heads);
    const kModel = 1 - SHAPE_COEF.kAmp * Math.exp(-Math.max(1, k) / SHAPE_COEF.kTau);
    return clamp(base / kModel * gemmNarrowEff(k), 0.02, 1);
  }
  function attnPvEff(m, n, k, heads, cores, vs) {
    return clamp(tileEff(m, n, k, cores, vs, true, heads) * gemmNarrowEff(n), 0.02, 1);
  }

  /* Grouped GEMM（MoE 专家）：每个专家一组独立权重，token 按专家分组后
   * 各做一次 [groupM × n] × [n × k] 的矩阵乘（vLLM fused_moe / torch._grouped_mm）。
   *
   * 与单一大 GEMM 的差异：
   *  1. **行方向填充浪费**：每组 M 需向上取整到 tileM，decode 时 groupM 往往
   *     只有几行（如 6 行），却要占满一个 128 行的 tile，利用率 = groupM/tileM。
   *  2. **组间无法共享 wave**：tile 数按「每组独立切块」累计，尾块在每组各出现一次。
   *  3. **K 维流水**：与普通 GEMM 相同的浅 K 损失。
   * 因此有效算力 = 峰值 × 行填充效率 × wave 效率 × K 效率。 */
  /* 分组 GEMM 的 M tile 会随每组行数自适应：decode 时每组只有几行，
   * 调优过的 fused_moe kernel（vLLM / Triton）会把 BLOCK_SIZE_M 降到 16~64，
   * 而不是沿用 prefill 的 128，否则会高估行填充损失。下限取 16 行。 */
  function groupTileM(groupM, vs) {
    const pow2 = Math.pow(2, Math.ceil(Math.log2(Math.max(1, groupM))));
    return Math.min(vs.tileM, Math.max(16, pow2));
  }

  /* m 为**每专家 M**（与 shape.m 语义一致），总行数 = groups × m。
   * totalM 可选：精确的总分配数（避免 groups × m 的取整误差）。 */
  function groupedGemmEff(m, n, k, groups, cores, vs, totalM) {
    const g = Math.max(1, Math.round(groups));
    if (g <= 1) return tileEff(m, n, k, cores, vs, true);
    const tn = vs.tileN;
    const groupM = Math.max(1, m);
    const tm = groupTileM(groupM, vs);
    const padM = Math.ceil(groupM / tm) * tm;
    const realM = totalM != null ? totalM : g * groupM;
    // 行方向填充：真实 token 行 / 补齐后的行
    const rowEff = Math.min(1, realM / (g * padM));
    const tilesPerGroup = Math.max(1, Math.ceil(padM / tm) * Math.ceil(n / tn));
    const totalTiles = g * tilesPerGroup;
    const splitK = Math.max(1, Math.min(Math.floor(cores / totalTiles),
      Math.floor(Math.max(1, k) / 128)));
    const waves = totalTiles * splitK / cores;
    const parEff = waves >= 1 ? 1 - SHAPE_COEF.tailAmp / Math.ceil(waves) : waves;
    const kEff = 1 - SHAPE_COEF.kAmp * Math.exp(-Math.max(1, k) / SHAPE_COEF.kTau);
    return clamp(rowEff * parEff * kEff, 0.02, 1);
  }

  /* 向量算子效率：按 SIMD 宽度切分元素，铺满各核的向量单元 */
  function vectorEff(elems, cores, vs) {
    const per = Math.max(1, vs.vecWidth * 8);
    const tiles = Math.max(1, Math.ceil(elems / per));
    const waves = tiles / cores;
    return clamp(waves >= 1 ? waves / Math.ceil(waves) : tiles / cores, 0.02, 1);
  }

  /* 访存效率：连续大行宽接近峰值带宽；窄行/小粒度访存利用率下降 */
  function memEffShape(rowBytes, vs) {
    return 0.70 + 0.30 * Math.min(1, Math.max(0, rowBytes) / vs.memRow);
  }

  /* 算子形状描述：把 shape 元数据转成可读文本与结构化明细，
   * 供算子明细表与 tooltip 展示「这个耗时是按什么形状算出来的」。 */
  function describeShape(engine, sh, vs, flops, bytes, wBytes) {
    if (!sh) return { text: "—", rows: [] };
    if (sh.elems != null) {
      const per = Math.max(1, vs.vecWidth * 8);
      const tiles = Math.max(1, Math.ceil(sh.elems / per));
      const waves = tiles / vs.cores;
      return {
        text: `elems=${fmtInt(sh.elems)}`,
        rows: [
          ["元素数", fmtInt(sh.elems)],
          ["SIMD 粒度", `${vs.vecWidth}×8 = ${fmtInt(per)} 元素/块`],
          ["块数 / 核数", `${fmtInt(tiles)} / ${vs.cores}`],
          ["wave 数", waves.toFixed(2) + (waves < 1 ? "（未铺满）" : "")],
        ],
      };
    }
    if (sh.attn) {
      const rows = [];
      rows.push(["Q × KV 条目", `${fmtInt(sh.qRows)} × ${fmtInt(sh.kvRows)}`]);
      rows.push(["QK^T 收缩维", `${fmtInt(sh.qkDim)}（qk_nope + qk_rope）`]);
      rows.push(["PV 收缩维", `${fmtInt(sh.kvRows)}（选中的 KV 条目数）`]);
      rows.push(["合成 GEMM", `M${fmtInt(sh.qRows)} · N${fmtInt(sh.heads)}×(${fmtInt(sh.qkDim)}+${fmtInt(sh.vDim)}) · K${fmtInt(sh.kvRows)}`]);
      rows.push(["K 轴含义", "K 是「选中的 KV 条目数」，用于让 2·M·N·K 与 QK^T+PV 的 FLOPs 对齐；单次 QK^T 的真实收缩维是 qkDim，PV 的真实收缩维是 K。"]);
      return {
        text: `Q${fmtInt(sh.qRows)}·KV${fmtInt(sh.kvRows)}·H${fmtInt(sh.heads)}·(QK${fmtInt(sh.qkDim)}+V${fmtInt(sh.vDim)})`,
        rows
      };
    }
    if (sh.m != null && sh.n != null && sh.k != null) {
      const tm = vs.tileM, tn = vs.tileN;
      const groups = Math.max(1, Math.round(sh.groups || 1));
      /* 分组 GEMM 的 sh.m 语义是**每专家 M**（不是总行数），
       * 这样 groups × m 就是总 token 行数，与「专家数 × 每专家 Token」直接对应。
       * sh.totalM 为精确的总分配数（避免 groups × m 的取整误差）。 */
      const groupM = sh.m;
      const totalM = sh.totalM != null ? sh.totalM : (groups > 1 ? sh.m * groups : sh.m);
      // 分组 GEMM 的 M tile 随每组行数自适应（decode 时降到 16~64）
      const tileM = groups > 1 ? groupTileM(groupM, vs) : tm;
      const padM = Math.ceil(groupM / tileM) * tileM;
      const tilesM = Math.ceil(padM / tileM), tilesN = Math.ceil(sh.n / tn);
      const tilesPerGroup = Math.max(1, tilesM * tilesN);
      const tiles = tilesPerGroup * groups;
      const splitK = Math.max(1, Math.min(Math.floor(vs.cores / tiles), Math.floor(Math.max(1, sh.k) / 128)));
      const waves = (tiles * splitK) / vs.cores;
      const rowEff = Math.min(1, totalM / (groups * padM));
      // 每专家 token 可能非整数（激活专家数非整数时），展示保留 1 位小数
      const fmtRows = v => Number.isInteger(v) ? fmtInt(v) : v.toFixed(1);
      const rows = [];
      rows.push([
        "M × N × K", groups > 1
          ? `每组 ${fmtRows(groupM)} × ${fmtInt(sh.n)} × ${fmtInt(sh.k)}（${groups} 组共 ${fmtRows(totalM)} 行）`
          : `${fmtInt(sh.m)} × ${fmtInt(sh.n)} × ${fmtInt(sh.k)}`
      ]);
      if (groups > 1) {
        rows.push(["分组数（专家）", `${groups} 组（Grouped GEMM）`]);
        rows.push(["专家数 × 每专家 Token", `${groups} × ${fmtRows(groupM)} = ${fmtRows(totalM)} 行`]);
        rows.push(["平均每专家 Token", `${(totalM / groups).toFixed(1)} 行 ← 决定本算子 AI 的主导量`]);
        rows.push(["补齐", `${fmtRows(groupM)} → ${fmtInt(padM)}（tile ${tileM}）`]);
        rows.push(["行填充效率", (rowEff * 100).toFixed(1) + "%"]);
        // 单组：2·groupM·n·k FLOP 读 n·k 个权重元素 → 每权重元素 2·groupM FLOP
        rows.push(["单组权重算术强度", `${(2 * groupM).toFixed(1)} FLOP/权重元素（仅权重，与 N、K 无关）`]);
      }
      if (flops > 0 && bytes > 0) {
        rows.push(["实际算术强度", `${(flops / bytes).toFixed(1)} FLOP/Byte（ΣFLOPs ÷ ΣBytes，含权重 + 激活流量）`]);
        if (groups > 1) {
          /* 各组行数不等时，先算每组的 AI 再取算术平均是错的：
           * AI 是强度量，只有按访存字节加权才等于聚合值。
           * 这里直接给出聚合口径，避免被误读成「各组 AI 的平均」。 */
          rows.push(["聚合口径", "Σ各组 FLOPs ÷ Σ各组 Bytes（等价于按 Bytes 加权，不可取各组 AI 的算术平均）"]);
          const wShare = bytes > 0 ? Math.max(0, wBytes) / bytes : 0;
          if (wShare > 0) {
            rows.push(["权重占比", `${(wShare * 100).toFixed(1)}%（专家越多、每组 token 越少，该占比越高、AI 越低）`]);
          }
        }
      }
      rows.push(["输出 tile", groups > 1
        ? `${groups} × ${tilesM}×${tilesN} = ${fmtInt(tiles)}（${tileM}×${tn}）`
        : `${tilesM} × ${tilesN} = ${fmtInt(tiles)}（${tm}×${tn}）`]);
      rows.push(["split-K", `×${splitK}${splitK > 1 ? "（K 维并行累加）" : ""}`]);
      rows.push(["wave 数", waves.toFixed(2) + (waves < 1 ? "（未铺满）" : "")]);
      return {
        text: groups > 1
          ? `G${groups}·M${fmtRows(groupM)}·N${fmtInt(sh.n)}·K${fmtInt(sh.k)}`
          : `M${fmtInt(sh.m)}·N${fmtInt(sh.n)}·K${fmtInt(sh.k)}`,
        rows,
      };
    }
    if (sh.m != null && sh.n != null) {
      return {
        text: `rows=${fmtInt(sh.m)}·rowBytes=${fmtInt(sh.rowBytes != null ? sh.rowBytes : sh.n)}`,
        rows: [
          ["行数", fmtInt(sh.m)],
          ["行宽", `${fmtInt(sh.rowBytes != null ? sh.rowBytes : sh.n)} B`],
          ["满带宽行宽", `${fmtInt(vs.memRow)} B`],
        ],
      };
    }
    return { text: "—", rows: [] };
  }

  function fmtInt(v) {
    const n = Math.round(num(v, 0));
    if (Math.abs(n) >= 1e9) return (n / 1e9).toFixed(2) + "G";
    if (Math.abs(n) >= 1e6) return (n / 1e6).toFixed(2) + "M";
    if (Math.abs(n) >= 1e4) return (n / 1e3).toFixed(1) + "K";
    return String(n);
  }

  /**
   * 构建某一阶段（prefill/decode）的算子列表（已按并行切分到单卡）
   * par: {tp, pp, ep, dp}
   */
  function buildOps(model, chip, precKey, par, wl, phase, tokensPerStep, specOpts) {
    const so = specOpts || {};
    /* fast：只计算聚合耗时/吞吐，跳过算子形状明细与时间线所需的格式化。
     * 帕累托/并行寻优会调用上万次 estimate，明细信息在此场景完全用不到。 */
    const fast = !!so.fast;
    const rooflineMode = so.rooflineMode === "theoretical" ? "theoretical" : "calibrated";
    const specK = Math.max(0, Math.round(num(so.specK, 0)));
    const draftRatio = clamp(num(so.draftRatio, 0.02), 0, 1);
    const hostDdrBw = Math.max(1, num(so.hostDdrBw, 200));
    const engramOverlap = clamp(num(so.engramOverlap, 0.5), 0, 1);
    /* EP 负载均衡：关闭时用绝对平均负载（原口径）；
     * 开启时按「峰值 rank / 平均 rank」放大专家计算与激活流量的关键路径。
     * 默认峰均比 1.1（稀疏 MoE 的典型路由倾斜）。 */
    const epBalance = !!so.epBalance;
    /* 峰均比上限放宽到 64：EPLB 仿真在大 EP 下可能得到 10~30 的残余不均衡，
     * 若仍按 4 截断会让不同 EP 档位的负载影响饱和、无法比较。 */
    const epPar = clamp(num(so.epPar, 1.1), 1, 64);
    const prec = precisionSpec(precKey);
    const wb = prec.weightBytes;      // 权重字节
    const ab = prec.actBytes;         // 激活字节
    const kb = prec.kvBytes;          // KV Cache 字节（K/V 共用）
    const qb = prec.qBytes;           // Attention Q 字节（默认 BF16）
    const lb = prec.linearBytes;      // 线性注意力（GDN/KDA）Q/K/V 字节（默认 BF16）
    const rp = resolveParallel(model, par);
    const tp = rp.tp;
    const pp = rp.pp;
    const dp = rp.dp;
    const ep = rp.ep;

    const isPrefill = phase === "prefill";
    /* PCP 只作用于 prefill（切 token 序列），DCP 只作用于 decode（切 KV 序列） */
    const pcp = isPrefill ? rp.pcp : 1;
    const dcp = isPrefill ? 1 : rp.dcp;
    /* 长序列下 PCP/DCP 的序列切分不能超过实际 token 数 */
    const pcpEff = Math.max(1, Math.min(pcp, Math.max(1, Math.round(wl.promptLen || 1))));
    const dcpEff = Math.max(1, Math.min(dcp, Math.max(1, Math.round((wl.promptLen || 1) + (wl.outputLen || 0) / 2))));
    /* 非对称 Encoder-Decoder（如 DeepSeek-V4.1）：Prefill 只计算前 prefillLayers 层，
     * 这些层产出 KV Cache；后续层复用已有 KV Cache，不再参与 Prefill 计算。
     * Decode 仍需跑全部层（每步都要读取全量 KV 并逐层前向）。 */
    const effectiveLayers = isPrefill ? model.prefillLayers : model.layers;
    const layersPerStage = effectiveLayers / pp;
    const batch = Math.max(1, wl.batch);
    const prefixHitRaw = clamp(num(wl.prefixHit, 0), 0, 1);
    /* 优先使用 estimate 已算好的有效命中率（图片 token 已扣除）；直接调用
     * buildOps 的场景（分层并行等）回退到本地计算。 */
    const prefixHit = wl.prefixHitEff != null
      ? clamp(num(wl.prefixHitEff, 0), 0, 1)
      : effectivePrefixHit(prefixHitRaw, wl.promptLen, wl.blockSize);
    // 命中 Prefix Cache 的部分无需重算，仅需读取已缓存 KV；
    // 图片 token 不参与文本 Prefix Cache，始终需要计算。
    const imageTokens = Math.max(0, num(wl.imageTokens, 0));
    /* 变长批：promptLenSum 为批内各请求 prompt 长度之和（缺省 = batch×promptLen）。
     * 计算量/激活流量按 token 总和计（ragged），注意力跨度与 KV 访存仍按
     * 最大 promptLen（保守上界）——真实 ragged kernel 逐请求处理，不会把所有
     * 请求补齐到最长，旧口径会把计算量高估 max/avg 倍。 */
    const promptTotal = Math.max(0, num(wl.promptLenSum, 0)) || batch * wl.promptLen;
    const textTotal = Math.max(0, promptTotal - batch * imageTokens);
    const computeTokens = isPrefill
      ? (textTotal * (1 - prefixHit) + batch * imageTokens)
      : batch * Math.max(1, tokensPerStep);
    // 注意力跨度始终覆盖完整上下文（缓存前缀 + 新增 token）
    const seqRaw = isPrefill
      ? Math.max(1, wl.promptLen)
      : Math.max(1, wl.promptLen + wl.outputLen / 2);
    /* CSA 序列压缩：KV 条目数 = ceil(原始序列长度 / 压缩比)。
     * query 数（at / tokens）仍是实际 token 数，不随压缩比变化。 */
    const kvCompressRatio = Math.max(1, Math.round(num(model.kvCompressRatio, 1)));
    const seq = Math.max(1, Math.ceil(seqRaw / kvCompressRatio));
    /* 稀疏混合层额外保留的原始窗口 token 数（V4.1：128）。 */
    const sparseWindow = Math.max(0, Math.round(num(model.sparseWindow, 0)));
    const tokens = computeTokens;

    /* Attention 的请求切分度 = DP（vLLM DP attention）：
     * 每个 DP 副本独立处理 1/DP 的请求，TP 只在副本内切注意力头。
     * DP 度不能超过实际请求数，否则单请求会被错误地拆到多个副本。 */
    const attnDp = dp > 1 ? Math.min(dp, batch) : 1;
    /* PCP 把 prefill 的 token 序列切到 pcp 个 rank 上：每卡只算 1/pcp 的 query。
     * DCP 不切 query（每卡仍处理全部新 token），只切 KV 序列。 */
    const attnTokens = tokens / attnDp / pcpEff;
    const attnBatch = batch / attnDp;

    const peak = chipPeak(chip, precKey) * 1e12 * num(chip.computeEff, 0.7);
    const bw = num(chip.bw) * 1e9 * num(chip.memEff, 0.8);
    /* 设备规格中的 scaleUp / scaleOut 是**双向聚合带宽**（如 H100 NVLink
     * 900 GB/s、B200 1800 GB/s 均为双向）。单次集合通信/传输耗时按**单向**
     * 带宽计算，因此这里除以 2；commEff 再叠加链路效率。
     * 如某款设备的规格本身已是单向值，可在芯片字段设 commBidirectional:false。 */
    const commBwDiv = chip.commBidirectional === false ? 1 : 2;
    const scaleUp = num(chip.scaleUp) * 1e9 * num(chip.commEff, 0.75) / commBwDiv;
    const scaleOut = num(chip.scaleOut, 50) * 1e9 * num(chip.commEff, 0.75) / commBwDiv;

    /* ---- vLLM 优化开关 ----
     * fuseOps    : 融合算子（QKV / gate_up / silu_and_mul / fused_add_rms_norm /
     *              rotary 融合进 attention / MoE gate+topk），减少 kernel 数与中间激活落盘
     * overlapComm: 计算通信并行（TP AllReduce 与下一层重叠、MoE Dispatch/Combine 与
     *              共享专家计算重叠），降低通信暴露时间
     * graphMode  : 图模式（CUDA Graph / ACL Graph），消除 host 侧 kernel launch 与调度开销
     *              （device 侧每 kernel 仍有「算子头尾开销」下限，见 chipKernelFloorUs）
     */
    const fuseOps = wl.fuseOps !== false;
    const overlapComm = wl.overlapComm !== false;
    const graphMode = wl.graphMode !== false;
    /* MegaMoE（DeepGEMM fp8_mega_moe / sm100_fp8_fp4_mega_moe）：
     * 把 Dispatch → 专家 GEMM（SwiGLU 融合进第一段 epilogue）→ Combine
     * 收进**单个融合 kernel**，用 warp specialization 让通信与张量核计算
     * 在 kernel 内重叠，而不是先等全量 Dispatch 再算、算完再全量 Combine。
     * 因此一层 MoE 的耗时从「计算 + 通信」变为 max(计算, 通信) + kernel 头尾。 */
    const megaMoe = !!wl.megaMoe && ep > 1;

    const ops = [];
    // rep：该算子在其层分组内重复的次数（循环次数）
    const add = (name, kind, flops, bytes, meta, rep) => {
      const m = meta || {};
      const op = makeOp(name, kind, flops, bytes, m);
      /* 每算子精度：默认沿用全局精度；indexer 等算子可用 meta.precKey
       * 指定独立精度（影响算力档位、反量化判断与数据格式展示）。 */
      const opPrec = m.precKey ? precisionSpec(m.precKey) : prec;
      op.precKey = m.precKey || null;
      op.actBytes = m.actBytes != null ? m.actBytes : opPrec.actBytes;
      op.weightBytes = m.weightBytes != null ? m.weightBytes : opPrec.weightBytes;
      op.kvBytes = m.kvBytes != null ? m.kvBytes : opPrec.kvBytes;
      op.qBytes = m.qBytes != null ? m.qBytes : opPrec.qBytes;
      op.formats = m.formats || defaultOpFormats(opPrec, kind, name);
      op.perLayer = m.perLayer !== false;
      op.repeat = Math.max(1, rep == null ? 1 : rep);
      op.groupLabel = m.groupLabel || "";
      op.fusedFrom = m.fusedFrom || null;
      // 算子形状：linear/attention 用 {m,n,k}，elementwise 用 {elems}
      op.shape = m.shape || null;
      /* 融合算子消除的是**中间激活**的 HBM 往返，不减少权重读取：
       * 例如 gate_proj + up_proj 融合后，输入激活只读一次（而非两次），
       * 但两份权重仍必须完整加载。因此折扣只施加在激活流量上。
       * meta.wBytes 给出该算子的权重字节；未提供时视为纯激活算子
       * （layernorm / silu_and_mul / attention 等），整块按折扣处理。
       *
       * meta.bytesFused 表示该算子的字节构造式**已按融合后形态**给出
       * （如 gate_up 只计一次输入读取）。此时融合开启不应再打折，否则
       * 同一份融合收益被计入两次；融合关闭时才需要把激活流量放大。 */
      op.fused = !!m.fused && fuseOps;
      // MoE 专家算子：EP 负载均衡开启时按峰均比放大关键路径
      op.balance = !!m.balance;
      if (m.fused) {
        const wB = Math.max(0, num(m.wBytes, 0));
        const actB = Math.max(0, op.bytes - wB);
        const k = fuseOps ? (m.bytesFused ? 1 : 0.85) : 1.15;
        op.bytes = wB + actB * k;
      }
      /* 输出写回：GEMM 的 C 矩阵同样占用 HBM 带宽（读权重 + 读输入 + 写输出）。
       * 之前的字节只计了读流量，在 prefill 大 M 场景下会显著高估算术强度
       * （如 down_proj 输出 1.88GB > 输入 0.44GB）。融合不减少输出写回，
       * 因此该项在融合折扣之后叠加。 */
      if (kind === "linear" && m.shape && m.shape.n != null) {
        const outRows = m.shape.totalM != null ? m.shape.totalM : m.shape.m;
        if (outRows != null) op.bytes += ab * outRows * m.shape.n;
      }
      // 每个算子至少一次 kernel launch；融合关闭时按子算子数各一次
      const subKernels = m.fused && !fuseOps ? (m.fusedFrom || "").split("+").length : 1;
      op.launches = Math.max(1, m.launches || subKernels);
      ops.push(op);

      /* 权重反量化：权重精度与激活/计算精度不一致时（如 W4A8 / W4A16），
       * GEMM 前需把权重从 wb 转成 ab。该转换由 Vector 单元执行：
       *   - 融合开启：随 GEMM 在片上完成，只计 Vector 算力，不额外读写 HBM；
       *   - 融合关闭：独立 kernel，读低精度权重 + 写反量化后的权重。 */
      if (kind === "linear" && m.shape && m.shape.n != null
          && opPrec.weightKey !== opPrec.actKey) {
        const wElems = m.wBytes != null
          ? m.wBytes / Math.max(1e-12, opPrec.weightBytes)
          : m.shape.n * m.shape.k;
        const qBytes = fuseOps ? 0 : wElems * (opPrec.weightBytes + opPrec.actBytes);
        add("weight_dequant", "elementwise", wElems, qBytes, {
          groupLabel: m.groupLabel || "",
          precKey: m.precKey,
          weightBytes: opPrec.weightBytes,
          actBytes: opPrec.actBytes,
          shape: { elems: wElems }
        }, rep);
      }
    };

    const at = attnTokens;
    const abatch = attnBatch;

    /* ---- 按层类型分组构建 ---- */
    const groups = (model.layerGroups && model.layerGroups.length)
      ? model.layerGroups
      : [{ attn: model.isMLA ? "mla" : "full", ffn: model.isMoE ? "moe" : "dense", count: model.layers }];

    /* 分组层数计算分两步：
     * 1. **截断**：Prefill 只取前 effectiveLayers 层（非对称 Encoder-Decoder 时
     *    effectiveLayers < 总层数），按累计边界截断，而不是等比抽样——
     *    因为前 N 层是真实执行的那批层，层类型分布可能不均匀（如首 3 层 Dense）。
     * 2. **PP 切分**：在该 stage 的层数内按比例分摊到各分组，
     *    用累计边界取整保证各分组循环次数之和等于 stage 层数。 */
    let accLayers = 0;
    const stageGroupCounts = groups.map(g => {
      const before = accLayers;
      accLayers += g.count;
      // 取该分组落在 [0, effectiveLayers) 内的层数
      return Math.max(0, Math.min(accLayers, effectiveLayers) - Math.min(before, effectiveLayers));
    });
    const stageLayers = Math.max(1, Math.round(layersPerStage));
    let accStage = 0;
    const groupReps = stageGroupCounts.map(cnt => {
      const before = Math.round(accStage * stageLayers / Math.max(1, effectiveLayers));
      accStage += cnt;
      const after = Math.round(accStage * stageLayers / Math.max(1, effectiveLayers));
      return Math.max(0, after - before);
    });

    /* ---- Embedding（首 stage；vLLM VocabParallelEmbedding） ----
     * 这是 **gather**，不是 GEMM：只按 token id 读取对应行，不读整张词表。
     * Prefill 读 batch×promptLen 行，Decode 每步读 batch×(MTP+1) 行
     * （每步都要嵌入当前输入 token，因此 Decode 阶段同样存在该算子）。 */
    /* Embedding 位于首 stage。PP>1 时 buildOps 只建单 stage，无法知道当前 stage
     * 序号，因此**始终**建出该算子，再由 estimate 通过 edgeTime 在 PP 展开时
     * 只计一次（否则 PP>1 会把 embedding/lm_head 整体漏掉）。 */
    add("embedding", "memory",
      0,
      ab * at * model.hidden * 2,   // 读 token 行 + 写隐藏状态
      { perLayer: false, shape: { m: at, n: model.hidden, rowBytes: model.hidden * ab } }, 1);

    /* mHC 入口：embedding 复制成 hc_mult 条残差流。 */
    if (model.hcMult > 1) {
      const hc = model.hcMult;
      add("mhc_embed", "memory",
        0,
        ab * at * model.hidden * (1 + hc),   // 读单流 + 写 hc 条流
        { perLayer: false, shape: { m: at, n: model.hidden * hc, rowBytes: model.hidden * hc * ab } }, 1);
    }

    /* ---- 多模态视觉编码器（ViT） ----
     * 只在 Prefill 阶段、且每请求图片数 > 0 时执行：
     *   patch_embed → N 层 ViT（attention + MLP）→ projector → 文本侧 token。
     * 视觉塔按 DP 副本分摊图片（每个 DP 副本处理自己的请求），不做 TP 切分。 */
    const imageCount = Math.max(0, Math.round(num(wl.imageCount, 0)));
    if (isPrefill && model.vision && imageCount > 0) {
      const v = model.vision;
      const vt = visionTokens(v, wl.imageSize);
      const vImages = Math.max(1, batch / attnDp) * imageCount;
      const vPatches = Math.max(1, vt.patches);
      const vToks = Math.max(1, vt.tokens);
      const vLabel = "视觉编码器";
      const vMeta = { groupLabel: vLabel, vision: true };
      // patch embedding（Conv2d 等价于 linear）
      add("vision_patch_embed", "linear",
        2 * vImages * vPatches * v.channels * v.patchSize * v.patchSize * v.hidden,
        wb * v.channels * v.patchSize * v.patchSize * v.hidden
          + ab * vImages * vPatches * v.hidden * 2,
        Object.assign({ perLayer: false, shape: {
          m: vImages * vPatches, n: v.hidden,
          k: v.channels * v.patchSize * v.patchSize
        } }, vMeta), 1);
      add("vision_layernorm", "elementwise",
        vImages * vPatches * v.hidden * 6 * 2,
        ab * vImages * vPatches * v.hidden * 4,   // 读 + 写
        Object.assign({ shape: { elems: vImages * vPatches * v.hidden } }, vMeta), v.layers);
      const vQkvOut = (v.heads + 2 * v.kvHeads) * v.headDim;
      add("vision_qkv_proj", "linear",
        2 * vImages * vPatches * v.hidden * vQkvOut,
        wb * v.hidden * vQkvOut + ab * vImages * vPatches * v.hidden,
        Object.assign({ fused: true, bytesFused: true,
          fusedFrom: "q_proj + k_proj + v_proj",
          wBytes: wb * v.hidden * vQkvOut,
          shape: { m: vImages * vPatches, n: vQkvOut, k: v.hidden } }, vMeta), v.layers);
      add("vision_attention", "attention",
        4 * vImages * v.heads * vPatches * vPatches * v.headDim,
        ab * vImages * v.heads * vPatches * v.headDim * 4,
        Object.assign({ seq: vPatches, heads: v.heads,
          fused: true, bytesFused: true, fusedFrom: "rotary + vit_attn",
          shape: { m: vImages * vPatches, n: v.heads * v.headDim, k: vPatches } }, vMeta), v.layers);
      add("vision_o_proj", "linear",
        2 * vImages * vPatches * v.heads * v.headDim * v.hidden,
        wb * v.heads * v.headDim * v.hidden + ab * vImages * vPatches * v.heads * v.headDim,
        Object.assign({ shape: { m: vImages * vPatches, n: v.hidden, k: v.heads * v.headDim } }, vMeta), v.layers);
      add("vision_mlp_up", "linear",
        2 * vImages * vPatches * v.hidden * v.inter,
        wb * v.hidden * v.inter + ab * vImages * vPatches * v.hidden,
        Object.assign({ shape: { m: vImages * vPatches, n: v.inter, k: v.hidden } }, vMeta), v.layers);
      add("vision_mlp_down", "linear",
        2 * vImages * vPatches * v.inter * v.hidden,
        wb * v.inter * v.hidden + ab * vImages * vPatches * v.inter,
        Object.assign({ shape: { m: vImages * vPatches, n: v.hidden, k: v.inter } }, vMeta), v.layers);
      // projector：视觉 hidden → out_hidden → 文本 hidden
      add("vision_projector", "linear",
        2 * vImages * vToks * v.hidden * v.outHidden
          + 2 * vImages * vToks * v.outHidden * v.textHidden,
        wb * (v.hidden * v.outHidden + v.outHidden * v.textHidden)
          + ab * vImages * vToks * (v.hidden + v.textHidden),
        Object.assign({ perLayer: false, shape: {
          m: vImages * vToks, n: v.textHidden, k: v.hidden
        } }, vMeta), 1);
    }

    /* Dense MLP：对应 vLLM `MergedColumnParallelLinear(gate_up_proj)` →
     * `SiluAndMul` → `RowParallelLinear(down_proj)`。
     * gate_up 在 vLLM 中本就是融合算子（gate 与 up 一次 GEMM）。 */
    const denseMlpOps = (inter, tag, rep, gLabel) => {
      add(tag + "gate_up_proj", "linear",
        2 * at * model.hidden * 2 * inter / tp,
        wb * model.hidden * 2 * inter / tp + ab * at * model.hidden,
        { groupLabel: gLabel, fused: true, bytesFused: true, fusedFrom: "gate_proj + up_proj",
          wBytes: wb * model.hidden * 2 * inter / tp,
          shape: { m: at, n: 2 * inter / tp, k: model.hidden } }, rep);
      add(tag === "mlp_" ? "silu_and_mul" : tag + "silu_and_mul", "elementwise",
        at * inter / tp * 5,
        ab * at * 3 * inter / tp,   // 读 gate + up（2×），写结果（1×）
        { groupLabel: gLabel, fused: true, fusedFrom: "silu + mul",
          shape: { elems: at * inter / tp } }, rep);
      add(tag + "down_proj", "linear",
        2 * at * inter * model.hidden / tp,
        wb * inter * model.hidden / tp + ab * at * inter / tp,
        { groupLabel: gLabel, shape: { m: at, n: model.hidden / tp, k: inter / tp } }, rep);
    };

    /* LatentMoE 的专家空间宽度：路由专家 GEMM 与 Dispatch/Combine 都按它计。 */
    const moeExpertHidden = model.moeLatent > 0 ? model.moeLatent : model.hidden;

    groups.forEach((g, gi) => {
      // 分组在该 stage 内的层数；PP 切分后可能为 0，此时跳过该组
      const rep = groupReps[gi];
      if (rep <= 0) return;
      const gLabel = g.label || "";
      /* 没有 top-k 参数时无法按稀疏注意力建模，退化为全注意力。 */
      const isSparse = g.attn === "sparse" && model.sparseTopk > 0;
      /* 稀疏注意力（CSA/DSA）建立在哪种投影结构上，取决于模型本身：
       * DeepSeek CSA 是 MLA + 稀疏选择，GLM DSA 是 GQA + 稀疏选择。
       * 因此 sparse 层要继承 model.isMLA，不能一律按 GQA 处理。 */
      const isMLA = g.attn === "mla" || ((g.attn === "sparse" || g.attn === "sliding") && model.isMLA);
      const isLinear = g.attn === "linear";
      const isSliding = g.attn === "sliding";
      /* 滑动窗口层可使用独立的头数（swa_num_attention_heads）。 */
      const gHeads = Math.max(1, num(g.heads, model.heads));
      const gKvHeads = Math.max(1, num(g.kvHeads, model.kvHeads));
      const gHeadsPerCard = Math.max(1, gHeads / tp);
      const gKvHeadsPerCard = Math.max(1, gKvHeads / tp);
      const gWindow = Math.max(1, num(g.window, model.slidingWindow || 1));

      /* ======== 以下严格按 vLLM modeling 文件的 forward 顺序 ========
       * LlamaDecoderLayer / DeepseekV3DecoderLayer.forward:
       *   residual = x
       *   x = input_layernorm(x)            ← 融合 residual add
       *   x = self_attn(x)
       *   x = residual + x
       *   residual = x
       *   x = post_attention_layernorm(x)   ← 融合 residual add
       *   x = mlp(x)
       *   x = residual + x
       */

      /* ---- 1. mHC Pre：Attention 子层前的多流压缩 ----
       * mHC（Manifold-Constrained Hyper-Connections）用 hc_mult 条并行残差流，
       * 每个子层前的 pre 把多条流压成一条单流，随后才对单流做 RMSNorm 和子层计算。
       * 因此 pre 必须排在 input_layernorm 之前（mHC 的 delayed-pre + RMSNorm 融合路径）。
       * POST 与 Comb 在 o_proj 之后单独建算子，这样结构图与算子明细里
       * Pre / POST / 计算 三类各自可见。 */
      if (model.hcMult > 1) {
        const hc = model.hcMult;
        add("mhc_attn_pre", "elementwise",
          2 * at * model.hidden * hc,
          at * model.hidden * (hc + 1) * ab,
          { groupLabel: gLabel,
            precKey: prec.actKey, actBytes: ab,
            formats: { in: prec.actKey, out: prec.actKey, weight: null },
            shape: { elems: at * model.hidden * hc } }, rep);
      }

      /* ---- 1b. input_layernorm ----
       * 普通模型为 fused_add_rms_norm（残差加 + norm）；
       * mHC 模型的残差由 pre/comb 承担，此处只对压缩后的单流做纯 RMSNorm。 */
      add("input_layernorm", "elementwise",
        model.hcMult > 1 ? at * model.hidden * 6 : at * model.hidden * 6 * 2,
        model.hcMult > 1 ? ab * at * model.hidden * 2 : ab * at * model.hidden * 4,
        { groupLabel: gLabel,
          fused: model.hcMult <= 1,
          fusedFrom: model.hcMult > 1 ? undefined : "rms_norm + residual_add",
          shape: { elems: at * model.hidden } }, rep);

      /* ---- 2. self_attn: 投影 ----
       * 稀疏注意力（CSA/DSA）通常建立在 MLA 之上（DeepSeek CSA、Kimi DSA），
       * 也可能建立在 GQA 之上（GLM DSA）。投影结构沿用模型本身的注意力类型。 */
      if (isLinear && model.linearAttnKind === "kda") {
        /* ---- KDA（Kimi Delta Attention）线性层 ----
         * 与 MLA 不同，KDA 用独立的 q/k/v 投影，随后是短卷积、Swish、
         * Q/K L2 norm、beta/gate 投影，核心循环更新后再做输出 norm+gate。
         * 头维沿用 v_head_dim（Kimi K3 为 128），头数按每卡头数。 */
        const linQk = model.vHeadDim || model.headDim;
        const linV = model.vHeadDim || model.headDim;
        const qkOut = gHeadsPerCard * linQk;
        const vOut = gHeadsPerCard * linV;
        add("kda_q_proj", "linear",
          2 * at * model.hidden * qkOut / tp,
          wb * model.hidden * qkOut / tp + ab * at * model.hidden,
          { groupLabel: gLabel, shape: { m: at, n: qkOut / tp, k: model.hidden } }, rep);
        add("kda_k_proj", "linear",
          2 * at * model.hidden * qkOut / tp,
          wb * model.hidden * qkOut / tp + ab * at * model.hidden,
          { groupLabel: gLabel, shape: { m: at, n: qkOut / tp, k: model.hidden } }, rep);
        add("kda_v_proj", "linear",
          2 * at * model.hidden * vOut / tp,
          wb * model.hidden * vOut / tp + ab * at * model.hidden,
          { groupLabel: gLabel, shape: { m: at, n: vOut / tp, k: model.hidden } }, rep);
        /* 短卷积（depthwise，默认 kernel=4）作用在 q/k/v 上。 */
        const convK = 4;   // KDA 短卷积 kernel 固定为 4
        const convElems = at * (2 * qkOut + vOut);
        add("kda_conv1d", "elementwise",
          convElems * convK * 2,
          ab * convElems * (convK + 1),
          { groupLabel: gLabel, shape: { elems: convElems } }, rep);
        add("kda_swish", "elementwise",
          convElems * 5,
          ab * convElems * 2,
          { groupLabel: gLabel, shape: { elems: convElems } }, rep);
        /* Q/K 的 L2 norm（逐头）。 */
        const qkElems = at * 2 * qkOut;
        add("kda_l2norm", "elementwise",
          qkElems * 6,
          ab * qkElems * 2,
          { groupLabel: gLabel, shape: { elems: qkElems } }, rep);
        /* beta（每头标量）与遗忘门。 */
        add("kda_beta_proj", "linear",
          2 * at * model.hidden * gHeadsPerCard / tp,
          wb * model.hidden * gHeadsPerCard / tp + ab * at * model.hidden,
          { groupLabel: gLabel, shape: { m: at, n: gHeadsPerCard / tp, k: model.hidden } }, rep);
        add("kda_gate_proj", "linear",
          2 * at * model.hidden * vOut / tp,
          wb * model.hidden * vOut / tp + ab * at * model.hidden,
          { groupLabel: gLabel, shape: { m: at, n: vOut / tp, k: model.hidden } }, rep);
        /* 输出 RMSNorm + 输出门在核心循环更新（linear_attention）之后发射，
         * 见 attention 核心算子之后的分支。 */
      } else if (model.isMLA) {
        const qkHead = model.qkNope + model.qkRope;
        if (model.qLoraRank > 0) {
          add("q_a_proj", "linear",
            2 * at * model.hidden * model.qLoraRank / tp,
            wb * model.hidden * model.qLoraRank / tp + ab * at * model.hidden,
            { groupLabel: gLabel, shape: { m: at, n: model.qLoraRank / tp, k: model.hidden } }, rep);
          /* MLA 的 q_a_layernorm：对压缩后的 q latent 做 RMSNorm，再进 q_b_proj。
           * 与 DeepSeek-V2/V3 的 `q_a_layernorm` 对应，不能省略。 */
          add("q_a_layernorm", "elementwise",
            at * model.qLoraRank / tp * 6,
            ab * at * model.qLoraRank / tp * 2,
            { groupLabel: gLabel, shape: { elems: at * model.qLoraRank / tp } }, rep);
          add("q_b_proj", "linear",
            2 * at * model.qLoraRank * gHeadsPerCard * qkHead,
            wb * model.qLoraRank * gHeads * qkHead / tp + ab * at * model.qLoraRank,
            { groupLabel: gLabel,
              shape: { m: at, n: gHeadsPerCard * qkHead, k: model.qLoraRank } }, rep);
        } else {
          add("q_proj", "linear",
            2 * at * model.hidden * gHeadsPerCard * qkHead,
            wb * model.hidden * gHeads * qkHead / tp + ab * at * model.hidden,
            { groupLabel: gLabel,
              shape: { m: at, n: gHeadsPerCard * qkHead, k: model.hidden } }, rep);
        }
        add("kv_a_proj_with_mqa", "linear",
          2 * at * model.hidden * (model.kvLoraRank + model.qkRope) / tp,
          wb * model.hidden * (model.kvLoraRank + model.qkRope) / tp + ab * at * model.hidden,
          { groupLabel: gLabel,
            shape: { m: at, n: (model.kvLoraRank + model.qkRope) / tp, k: model.hidden } }, rep);
        /* MLA 的 kv_a_layernorm：只归一化压缩 KV latent（kv_lora_rank），
         * RoPE 分量（qk_rope）不经过该 norm，直接与 K 拼接。 */
        add("kv_a_layernorm", "elementwise",
          at * model.kvLoraRank / tp * 6,
          ab * at * model.kvLoraRank / tp * 2,
          { groupLabel: gLabel, shape: { elems: at * model.kvLoraRank / tp } }, rep);
        add("kv_b_proj", "linear",
          2 * at * model.kvLoraRank * gHeadsPerCard * (model.qkNope + model.vHeadDim),
          wb * model.kvLoraRank * gHeads * (model.qkNope + model.vHeadDim) / tp + ab * at * model.kvLoraRank,
          { groupLabel: gLabel,
            shape: { m: at, n: gHeadsPerCard * (model.qkNope + model.vHeadDim), k: model.kvLoraRank } }, rep);
      } else {
        // vLLM 用 QKVParallelLinear 一次算出 Q/K/V（融合算子）
        /* Qwen3.5/Next 的 attention output gate 由 q_proj 多输出一份
         * heads×head_dim 的 gate，因此融合 QKV 的输出宽度要加上它。 */
        const qkvOut = (gHeads + 2 * gKvHeads) * model.headDim
          + (model.attnOutputGate ? gHeads * model.headDim : 0);
        add("qkv_proj", "linear",
          2 * at * model.hidden * qkvOut / tp,
          wb * model.hidden * qkvOut / tp + ab * at * model.hidden,
          { groupLabel: gLabel, fused: true, bytesFused: true, fusedFrom: "q_proj + k_proj + v_proj",
            wBytes: wb * model.hidden * qkvOut / tp,
            shape: { m: at, n: qkvOut / tp, k: model.hidden } }, rep);
        /* per-head QK RMSNorm：Qwen3 / GLM4-MoE 等在 qkv_proj 后分别对
         * Q、K 的 head_dim 做 RMSNorm，再进 attention。 */
        /* 线性注意力（GDN/KDA）没有学习型 per-head QK RMSNorm，
         * 只在 full/sparse attention 层发射。 */
        if (model.qkNorm && !isLinear) {
          add("q_norm", "elementwise",
            at * gHeadsPerCard * model.headDim * 6,
            ab * at * gHeadsPerCard * model.headDim * 2,
            { groupLabel: gLabel, shape: { elems: at * gHeadsPerCard * model.headDim } }, rep);
          add("k_norm", "elementwise",
            at * gKvHeadsPerCard * model.headDim * 6,
            ab * at * gKvHeadsPerCard * model.headDim * 2,
            { groupLabel: gLabel, shape: { elems: at * gKvHeadsPerCard * model.headDim } }, rep);
        }
      }

      /* ---- Attention 核心 ---- */
      const attnHeads = gHeadsPerCard;
      /* 线性注意力（KDA/GDN）的 q/k/v 头维统一为 vHeadDim（缺省 headDim），
       * 不使用 MLA 的 qk_nope+qk_rope 拼接维。 */
      const linDim = model.vHeadDim || model.headDim;
      const qkDim = isLinear ? linDim : (model.isMLA ? (model.qkNope + model.qkRope) : model.headDim);
      const vDim = isLinear ? linDim : (model.isMLA ? model.vHeadDim : model.headDim);
      const kvHeads = model.isMLA ? 1 : gKvHeadsPerCard;
      const kvElem = model.isMLA ? (model.kvLoraRank + model.qkRope) : 2 * model.headDim;

      let attnFlops, attnBytes;
      /* 稀疏注意力实际使用的 k（64 对齐后），供后续 shape 元数据复用。 */
      let kForShape = 0;
      /* 稠密注意力的**有效** KV 跨度（因果平均），用于形状效率；
       * shape.k 仍保留完整序列用于展示。 */
      let kForEff = 0;
      /* KV 工作集超过 L2 时，FlashAttention 的外层 KV 循环会按 Q tile
       * 反复从 HBM 重读；按 measuredTheory 同一口径记录分遍数。 */
      let attnKvPasses = 1;
      if (isLinear) {
        // 线性注意力：复杂度 O(L)，无 KV Cache 增长
        const linFlops = 6 * at * attnHeads * qkDim * vDim / Math.max(1, qkDim);
        attnFlops = linFlops + 2 * at * attnHeads * qkDim * vDim / 16;
        /* 线性注意力（GDN/KDA）没有 KV Cache：Q/K/V 与循环中间量统一用
         * 线性注意力精度（默认 BF16）。 */
        attnBytes = at * attnHeads * (qkDim + vDim) * lb
          + at * attnHeads * qkDim * vDim / 16 * lb;
      } else {
        /* 稠密注意力的有效跨度 */
        /* 因果平均跨度按**压缩后的 KV 条目数**计：L/R 个条目。 */
        let span = isPrefill
          ? (wl.promptLen * prefixHit + wl.promptLen * (1 - prefixHit) / 2) / kvCompressRatio
          : seq;
        /* 滑动窗口注意力：每个 query 只覆盖最近 window 个 token。 */
        if (isSliding) span = Math.min(span, gWindow);
        /* 稀疏注意力（CSA / DSA / NSA）：
         * 每个 query 只对 top-k 个 token 做注意力，复杂度从 O(L²) 降为 O(L·k)。
         * indexer / lightning 分支负责打分选 token，其开销按「轻量线性投影 + 稀疏打分」计：
         *   投影 2*L*hidden*d_idx，打分 2*L*L*d_idx/稀疏采样率
         * 这里用 indexer 相对主注意力的比例系数简化建模。 */
        if (isSparse) {
          /* 块稀疏 kernel 以 64 token 为 block，k 向上取整到 block 边界；
           * 避免 top-k 很小时把 attention 时间算得过低。 */
          /* 压缩历史之外再叠加原始滑动窗口（V4.1：128 token）。
           * 窗口 token 不参与 indexer top-k，是每个 query 都会读的稠密分支。 */
          const winTokens = Math.min(seqRaw, sparseWindow);
          const kRaw = Math.min(model.sparseTopk, Math.max(1, span));
          const kBlock = 64;
          const k = Math.min(Math.max(1, span), Math.ceil(kRaw / kBlock) * kBlock) + winTokens;
          kForShape = k;
          // 主注意力：只在选中的 k 个 token 上做 QK^T 与 PV
          // DCP 下每个 rank 只算 1/dcp 的 KV 分片，再合并 partial output
          attnFlops = (2 * at * attnHeads * k * qkDim
            + 2 * at * attnHeads * k * vDim) / dcpEff;
          /* KV 读取：**必须按 query 计**，不能按请求计。
           *
           * 每个 query 都要读它自己选中的 k 个 token 的 KV 行，因此总读取量是
           *   (query 数) × 每 query 的有效行数
           * 而不是 (请求数) × k。旧写法用 abatch（rank 上的请求数）是错误的：
           * decode 下每个请求恰好 1 个 query，二者相等所以碰巧正确；
           * prefill 下单请求有 promptLen 个 query，旧写法把 KV 读取低估了
           * promptLen 倍（32K 时低估 32768 倍），且该值**与序列长度无关**，
           * 使算子永远被判成 compute-bound，而真实 sparse-MLA 必然访存受限。
           *
           * 实测（950DT sparse FA，随机分散 top-k）显示：相邻 query 的选中行
           * 基本不重叠，18.25GB / 5.88ms ≈ 3.1TB/s，说明 kernel 没有跨 query
           * 复用 KV。因此按**每 query k 行**计（最坏情形），不再乘 tile 并集
           * 折扣。真实块稀疏（相邻 query 共享 block）会优于该上界，但模型
           * 不应假设未经实测验证的复用。
           * 注意：prefill 下 at 是 rank 上的 query 总数（含 batch），
           * 不能再用 abatch 代替，否则会低估 promptLen 倍。 */
          const queries = Math.max(1, at);
          const kvRows = queries * k;
          // KV 读取：按 query 选中的行计（DCP 再按序列切分）
          attnBytes = kvRows * kvHeads * kvElem * kb / dcpEff
            + at * attnHeads * qkDim * qb + at * attnHeads * vDim * ab;
          /* Lightning indexer（DSA）：
           *   - query 投影 hidden → H_I·d_I；key 投影 hidden → d_I（所有 query 头共享 key）
           *   - 打分：每个 query 头与全部历史 key 做点积，O(L·H_I·d_I)
           *   - index KV 读取：每 token 仅 d_I 个元素（不是 H_I·d_I）
           *   - top-k 选择：分数在片上流式聚合（不在 HBM 物化 L×L 矩阵），
           *     只写出每 query 的 k 个索引
           * 之前用固定 idxDim=64 且未计 index KV/选择开销，长上下文下会低估一个数量级。
           *
           * TP 口径：indexer 需要完整 key 才能做 top-k，跨 TP rank 复制计算
           * （不做头切分，否则要对 L×L 分数做 AllReduce，代价更高），
           * 因此打分与权重都按**整份**计，不除 tp；DCP 只切 KV 序列，故除 dcpEff。 */
          if (model.sparseIndexer) {
            const idxHeads = Math.max(1, model.indexHeads || 64);
            const idxDim = Math.max(1, model.indexDim || 128);
            const idxProj = idxHeads * idxDim;
            /* indexer 独立精度（默认 MXFP4）：算力档位与权重/激活/KV 字节
             * 都按该精度计算，不再沿用主模型的激活精度。 */
            const indexerPrecKey = so.indexerPrec || model.indexerPrec || "mxfp4";
            const idxPrec = precisionSpec(indexerPrecKey);
            const iwb = idxPrec.weightBytes;
            const iab = idxPrec.actBytes;
            const ikb = idxPrec.kvBytes;
            /* DSA indexer 的 q 投影（wq_b）输入是 q_lora_rank（MLA 压缩后的
             * q latent），不是 hidden；key 投影（wk）才是 hidden→head_dim。
             * 另含 weights_proj（hidden→n_heads）与 key 的 LayerNorm(k_norm)。 */
            const idxQIn = (model.isMLA && model.qLoraRank > 0)
              ? model.qLoraRank : model.hidden;
            const idxFlops = 2 * at * idxQIn * idxProj
              + 2 * at * model.hidden * idxDim
              + 2 * at * model.hidden * idxHeads
              + 2 * at * span * idxProj / dcpEff
              + seq * idxDim * 6 / dcpEff;
            /* 访存口径与 sparse_attention 不同，不能照搬「按 query 计」：
             *   - sparse_attention 是**散列 gather**：每个 query 选中的 top-k 互不
             *     相同，跨 query 无法复用，故按 query 数计（at·k）。
             *   - indexer 打分是**稠密 GEMM**：`[qTile×idxProj] × [seq×idxDim]^T`，
             *     index KV（每 token 仅 d_I 个元素）会被同一请求的所有 query tile
             *     反复读取，典型上下文下可驻留 L2（131K×128×2B≈33MB < 50MB），
             *     因此 HBM 唯一读取量是**每请求一份完整 index KV**，与 query 数无关。
             * 旧写法用 at（prefill 下 = 每请求 promptLen 个 query），把 KV 读取
             * 放大 promptLen 倍，使 indexer 从「O(L²·d_I) 算力受限」被误判成
             * 访存受限，131K 时耗时虚高约 5 倍（15.5s vs 3.2s）。
             * 读取用 seq（完整上下文并集），打分 FLOPs 仍用因果平均 span。 */
            const idxBytes = iwb * (idxQIn * idxProj + model.hidden * idxDim
                + model.hidden * idxHeads)
              + iab * at * model.hidden
              + abatch * idxDim * ikb * seq / dcpEff  // 每请求一份完整 index KV
              + at * idxDim * ikb / kvCompressRatio   // 新 token 的 index KV 写回（压缩后条目）
              + at * k * 4                            // top-k 索引
              + seq * idxDim * 2 / dcpEff;            // k_norm 读+写
            add("sparse_indexer", "linear", idxFlops, idxBytes,
              { groupLabel: gLabel, fused: true, bytesFused: true,
                precKey: indexerPrecKey,
                /* indexer 的 mxfp4 是打分精度，不是量化线性层，
                 * 固定开销按 indexer 档位算，不乘 GEMM 的精度放大系数。 */
                floorKind: "indexer",
                weightBytes: iwb, actBytes: iab, kvBytes: ikb,
                formats: {
                  in: idxPrec.actKey, out: idxPrec.actKey,
                  weight: idxPrec.weightKey, kv: idxPrec.kvKey,
                  compute: idxPrec.computeKey
                },
                fusedFrom: `indexer_score + topk_select(${model.sparseTopk})`,
                wBytes: iwb * model.hidden * (idxProj + idxDim),
                /* 真实 kernel 链（DeepSeek-V3.2 起 indexer 走 DeepGEMM）：
                 *   index q rope 投影 → index kv 投影/写缓存 → FP8 打分+ReLU
                 *   → top-k 选择（分块归约 / radix）
                 * 至少 4 个串行 kernel（top-k 必须等打分完成）。
                 * 之前按 1 个计，在图模式下每层只摊 1us，低并发/短上下文时
                 * 会把这个算子算得过快。 */
                launches: 4,
                shape: { m: at, n: idxProj + idxDim, k: model.hidden } }, rep);
          }
        } else {
          kForEff = span;
          attnFlops = (2 * at * attnHeads * span * qkDim
            + 2 * at * attnHeads * span * vDim) / dcpEff;
          /* 计算量按因果平均跨度 span（≈L/2）计，但 KV **读取**是按 query 数
           * 访问的：每个 query 读它之前的全部 key。
           *
           * 一卡上的 KV 访问量 = Σ_请求 Σ_query (该 query 读的 key 数)
           *   decode  （每请求 1 query）        = B × seq
           *   prefill （每请求 L 个因果 query） = B × L(L+1)/2 / tile 复用
           *
           * 旧实现用 abatch（请求数）代替 query 数，把 prefill 低估 promptLen 倍。
           * 注意 `seq` 是**单请求**上下文长度，不能与 abatch 之外再乘一次请求数
           * （否则会重复计 batch）。 */
          const kvReadSpan = isSliding ? Math.min(seq, gWindow) : seq;
          const denseReqs = Math.max(1, abatch);
          /* 单个请求内的 KV 读取行数：
           *   decode ：1 个 query，读全上下文 → kvReadSpan
           *   prefill：L 个因果 query，按 query-tile 复用后并集 ≈ L + tile（≈ L）
           * 两种情形下都 ≈ kvReadSpan，故再按 request 数放大即可。 */
          const denseReqRows = kvReadSpan;
          const kvRowsDense = denseReqRows * denseReqs;
          const kvRowBytes = kvHeads * kvElem * kb;
          /* KV 在 query 之间复用依赖 L2：单请求工作集（DCP 分片后）超过 L2 时，
           * 每个 Q tile 都要重新流一遍 KV。至少保证 1 遍。 */
          const l2CapBytes = num(chip.l2Capacity, 0) * 1e6;
          const perReqKv = kvRowBytes * kvReadSpan / dcpEff;
          attnKvPasses = l2CapBytes > 0
            ? Math.max(1, Math.ceil(perReqKv / l2CapBytes)) : 1;
          attnBytes = kvRowsDense * kvRowBytes * attnKvPasses / dcpEff
            + at * attnHeads * qkDim * qb + at * attnHeads * vDim * ab;
        }
      }
      /* ---- 3. attention 核心（vLLM 中 rotary / KV 写入已融合进 attention kernel） ---- */
      const attnName = isLinear ? "linear_attention"
        : isSparse ? "sparse_attention"
          : isSliding ? "sliding_attention" : "attention";
      /* 稠密注意力：Q 与 K/V 格式不同时，QK^T/PV 按两者中更宽的精度执行。
       * 线性注意力（GDN/KDA）：Q/K/V 与计算统一用 linear 精度（默认 BF16）。 */
      const qPrecKey = isLinear ? prec.linearKey : prec.qKey;
      const kvPrecKey = isLinear ? prec.linearKey : prec.kvKey;
      const attnPrecKey = isLinear ? prec.linearKey : higherPrecKey(prec.qKey, prec.kvKey);
      const attnPrec = precisionSpec(attnPrecKey);

      /* ---- 3a. Attention 侧输入：mHC 压缩器 / KV 精度转换 ----
       * 结构图把这三者画在 Attention 之前的「Q/K/V 投影 · 侧输入」阶段，
       * 因此引擎按同一顺序发射，保证时间线与算子流图的顺序与结构图一致。 */
      /* mHC 压缩器：把 R 个 token 的 KV 投影/合并成 1 个条目。
       * 之前只按 kv_compress_ratio 缩短 KV 长度，压缩器本身的算力/访存按 0 计。
       * 这里补一个显式投影：每个压缩条目读 R 个 token 的 KV，投影到 compDim。
       *   FLOPs = 2·tokens·compDim²（等价于 (tokens/R) 个 [R·compDim → compDim] GEMM）
       *   Bytes = tokens·compDim·kvBytes + compDim²·weightBytes（读 KV + 读权重）
       * 输出写回由 add() 的 linear 分支自动计入。 */
      if (!isLinear && !isSliding && model.kvCompressRatio > 1) {
        const R = model.kvCompressRatio;
        const compDim = model.mhcCompressDim;
        const compEntries = Math.max(1, at / R);
        add("mhc_compress", "linear",
          2 * at * compDim * compDim,
          at * compDim * kb + compDim * compDim * wb,
          { groupLabel: gLabel, fused: true, bytesFused: true,
            fusedFrom: `mHC compressor (R=${R})`,
            precKey: kvPrecKey, weightBytes: wb, actBytes: kb, kvBytes: kb,
            formats: {
              in: kvPrecKey, out: kvPrecKey, weight: prec.weightKey, kv: kvPrecKey,
              compute: precisionSpec(kvPrecKey).computeKey
            },
            shape: { m: compEntries, n: compDim, k: R * compDim },
            launches: 1 }, rep);
      }

      /* KV Cache 精度转换：KV 精度与激活精度不一致时，
       * 写入前量化（act → kv）、读取后反量化（kv → act），均由 Vector 单元执行。
       * 融合开启时随 attention kernel 在片上完成，只计 Vector 算力。 */
      if (!isLinear && prec.kvKey !== prec.actKey) {
        /* KV 写入按压缩后的条目数计：每 R 个 token 合并为 1 个条目。 */
        const kvWriteElems = at * kvHeads * kvElem / kvCompressRatio;
        add("kv_quant", "elementwise", kvWriteElems,
          fuseOps ? 0 : kvWriteElems * (ab + kb),
          { groupLabel: gLabel, shape: { elems: kvWriteElems } }, rep);
        /* 反量化读取的是 attention 实际读取的 KV 并集——同样按 **query 数** 计，
         * 不能按请求数（旧写法 abatch 在 prefill 下会低估 promptLen 倍）。
         * 稀疏/滑动只读选中的 token，稠密则读完整上下文。 */
        const kvReadSpan = isSparse
          ? Math.min(model.sparseTopk, Math.max(1, seq))
          : isSliding
            ? Math.min(gWindow, Math.max(1, seq))
            : seq;
        const kvReadElems = Math.max(1, at) * kvHeads * kvElem * kvReadSpan / dcpEff;
        add("kv_dequant", "elementwise", kvReadElems,
          fuseOps ? 0 : kvReadElems * (kb + ab),
          { groupLabel: gLabel, shape: { elems: kvReadElems } }, rep);
      }

      add(attnName, "attention", attnFlops, attnBytes,
        { seq, heads: attnHeads, dp: attnDp, groupLabel: gLabel,
          linear: isLinear, sparse: isSparse, sliding: isSliding,
          precKey: attnPrecKey,
          actBytes: isLinear ? lb : ab, kvBytes: isLinear ? lb : kb,
          qBytes: isLinear ? lb : qb,
          formats: {
            in: qPrecKey, out: isLinear ? prec.linearKey : prec.actKey, weight: null,
            q: qPrecKey, k: kvPrecKey, v: kvPrecKey,
            compute: attnPrec.computeKey
          },
          window: isSliding ? gWindow : 0,
          sparseWindow: isSparse ? Math.min(seqRaw, sparseWindow) : 0,
          topk: isSparse ? model.sparseTopk : 0,
          kvPasses: attnKvPasses,
          fused: true, bytesFused: true,
          fusedFrom: isLinear
            ? (model.linearAttnKind === "kda" ? "chunk_kda_fwd + state_update" : "chunk_gated_delta_rule")
            : isSparse
              ? `block_table + sparse_attn(topk=${model.sparseTopk})`
              : isSliding ? `window(${gWindow}) + sliding_attn`
                : "rotary_emb + kv_cache_write + attn",
          /* 稀疏注意力核心的真实 kernel 链：
           *   block-table 构建 → gather + QK^T → softmax/online-max → PV
           *   → output merge（分块归约）
           * 按 3 个串行 kernel 计（gather 与 QK^T 融合、PV 与 merge 融合）。
           * 稠密/sliding attention 用 1 个（FA 单 kernel）。 */
          launches: isSparse ? 3 : 1,
          /* Attention 的 shape 是**合成 GEMM**：
           *   M = query 数，N = heads × (qkDim + vDim)，K = 选中的 KV 条目数。
           * 这样 2·M·N·K 恰好等于 QK^T + PV 的总 FLOPs，可直接复用 GEMM 的
           * tile/wave 效率估算。注意它**不是**单次 GEMM 的真实收缩维：
           *   QK^T 的收缩维是 qkDim，PV 的收缩维是 K（选中的 KV 条目数）。
           * 这里把两者显式写进 shape.attn，供明细表如实展示。 */
          shape: { m: at, n: attnHeads * (qkDim + vDim),
            k: isLinear ? 1 : (isSparse ? kForShape : (isSliding ? gWindow : seq)),
            /* 稠密因果注意力的有效 KV 跨度：FLOPs 用 L/2，形状效率也应同步，
             * 否则 tile/wave 会按满序列计算（chunked prefill 下偏差放大）。 */
            kEff: !isLinear && kForEff > 0 ? kForEff : undefined,
            attn: !isLinear,
            qRows: at,
            kvRows: isLinear ? 1 : (isSparse ? kForShape : (isSliding ? gWindow : seq)),
            qkDim, vDim, heads: attnHeads, mla: isLinear ? false : !!model.isMLA } }, rep);

      /* KDA 输出 RMSNorm + 输出门：核心循环更新（linear_attention）之后、
       * o_proj 之前，对每头输出做 RMSNorm 并乘 sigmoid 门。 */
      if (isLinear && model.linearAttnKind === "kda") {
        const linV = model.vHeadDim || model.headDim;
        const vOut = gHeadsPerCard * linV;
        add("kda_output_norm", "elementwise",
          at * vOut * 6,
          ab * at * vOut * 2,
          { groupLabel: gLabel, shape: { elems: at * vOut } }, rep);
        add("kda_output_gate", "elementwise",
          at * vOut * 2,
          ab * at * vOut * 3,
          { groupLabel: gLabel, shape: { elems: at * vOut } }, rep);
      }

      /* attention 输出门：attn_out * sigmoid(gate)，再进 o_proj。
       * 门控张量由 qkv_proj 一并算出，这里只计 sigmoid×mul 的 elementwise。 */
      if (model.attnOutputGate && !isLinear) {
        const gateElems = at * gHeadsPerCard * model.headDim;
        add("attn_output_gate", "elementwise",
          gateElems * 2,
          ab * gateElems * 3,
          { groupLabel: gLabel, shape: { elems: gateElems } }, rep);
      }

      /* ---- 4. o_proj（RowParallelLinear） ---- */
      if (isMLA && model.oLoraRank > 0) {
        /* LoRA 分解输出投影：o_a（heads·v → o_lora）→ o_b（o_lora → hidden）。
         * 末段仍命名为 o_proj，保证 AllReduce 插入位置与既有口径一致。
         * 与 q_lora / kv_lora 不同，输出低秩分解是纯线性因子分解，
         * 中间没有 RMSNorm 或激活（DeepSeek MLA 的 o_proj 语义）。 */
        add("o_a_proj", "linear",
          2 * at * gHeadsPerCard * model.vHeadDim * model.oLoraRank / tp,
          wb * gHeads * model.vHeadDim * model.oLoraRank / tp + ab * at * gHeadsPerCard * model.vHeadDim,
          { groupLabel: gLabel,
            shape: { m: at, n: model.oLoraRank / tp, k: gHeadsPerCard * model.vHeadDim } }, rep);
        add("o_proj", "linear",
          2 * at * model.oLoraRank * model.hidden / tp,
          wb * model.oLoraRank * model.hidden / tp + ab * at * model.oLoraRank,
          { groupLabel: gLabel,
            shape: { m: at, n: model.hidden / tp, k: model.oLoraRank } }, rep);
      } else if (isMLA) {
        add("o_proj", "linear",
          2 * at * gHeadsPerCard * model.vHeadDim * model.hidden / tp,
          wb * gHeads * model.vHeadDim * model.hidden / tp + ab * at * gHeadsPerCard * model.vHeadDim,
          { groupLabel: gLabel,
            shape: { m: at, n: model.hidden / tp, k: gHeadsPerCard * model.vHeadDim } }, rep);
      } else {
        add("o_proj", "linear",
          2 * at * gHeadsPerCard * model.headDim * model.hidden / tp,
          wb * gHeads * model.headDim * model.hidden / tp + ab * at * gHeadsPerCard * model.headDim,
          { groupLabel: gLabel,
            shape: { m: at, n: model.hidden / tp, k: gHeadsPerCard * model.headDim } }, rep);
      }

      /* ---- 4b. mHC POST / Comb：Attention 输出分发回多流并做流间混合 ---- */
      if (model.hcMult > 1) {
        const hc = model.hcMult;
        add("mhc_attn_post", "elementwise",
          2 * at * model.hidden * hc,
          at * model.hidden * (1 + hc) * ab,
          { groupLabel: gLabel,
            precKey: prec.actKey, actBytes: ab,
            formats: { in: prec.actKey, out: prec.actKey, weight: null },
            shape: { elems: at * model.hidden * hc } }, rep);
        add("mhc_attn_comb", "elementwise",
          2 * at * model.hidden * (hc + hc * hc),
          at * model.hidden * 2 * hc * ab,
          { groupLabel: gLabel,
            precKey: prec.actKey, actBytes: ab,
            formats: { in: prec.actKey, out: prec.actKey, weight: null },
            shape: { elems: at * model.hidden * hc } }, rep);
      }

      /* ---- 5. mHC Pre：MLP 子层前的多流压缩（同 Attention 子层，先 pre 后 norm） ---- */
      if (model.hcMult > 1) {
        const hc = model.hcMult;
        add("mhc_mlp_pre", "elementwise",
          2 * at * model.hidden * hc,
          at * model.hidden * (hc + 1) * ab,
          { groupLabel: gLabel,
            precKey: prec.actKey, actBytes: ab,
            formats: { in: prec.actKey, out: prec.actKey, weight: null },
            shape: { elems: at * model.hidden * hc } }, rep);
      }

      /* ---- 5b. post_attention_layernorm ----
       * 普通模型为 fused_add_rms_norm；mHC 模型残差由 pre/comb 承担，只做纯 RMSNorm。 */
      add("post_attention_layernorm", "elementwise",
        model.hcMult > 1 ? at * model.hidden * 6 : at * model.hidden * 6 * 2,
        model.hcMult > 1 ? ab * at * model.hidden * 2 : ab * at * model.hidden * 4,
        { groupLabel: gLabel,
          fused: model.hcMult <= 1,
          fusedFrom: model.hcMult > 1 ? undefined : "rms_norm + residual_add",
          shape: { elems: at * model.hidden } }, rep);

      /* ---- 6. MLP / MoE ---- */
      if (g.ffn === "dense") {
        denseMlpOps(model.inter, "mlp_", rep, gLabel);
      } else {
        /* vLLM FusedMoE.forward 顺序：
         *   gate(hidden) → topk_softmax（融合 router + topk + softmax）
         *   → dispatch（AllToAll / DeepEP）
         *   → experts(gate_up_proj → silu_and_mul → down_proj)
         *   → combine
         *   → shared_experts（本地计算，可与 dispatch 重叠）
         */
        /* 专家计算量按「专家-token 分配数」计：
         * 每个 token 路由 top-k 个专家，全局共 tokens*topk 次分配。
         * 低并发时分配数不足以铺满所有 EP rank，只有 activeRanks 个 rank 参与专家计算，
         * 每卡承担 tokens*topk/activeRanks 次；并发增大后铺满全部 rank，
         * 每卡承担 tokens*topk/ep。总计算量始终守恒为 tokens*topk。 */
        /* 零计算专家不产生专家 GEMM：按有效 top-k（扣除命中零专家的槽位）计。 */
        const totalAssignments = tokens * model.effectiveTopk;
        const activeRanks = Math.min(ep, Math.max(1, totalAssignments));
        /* 每卡承载的专家-token 分配数（= 本地 token × top-k，EP 摊平后）。
         * 恒等式：专家数 × 每专家 Token = BS × (MTP+1) × top-k
         *   BS      = 单个 DP 组的平均 Batch
         *   MTP+1   = 投机解码每步产出 token 数
         * 因此下面把 shape 的 m 定义为**每专家 Token 数**（而非总行数），
         * 这样 groups × m 直接等于每卡总分配数，与公式一一对应。 */
        /* 绝对平均负载：每卡分配数 = 总分配数 ÷ 活跃 EP rank 数。
         * 负载均衡的影响在 scaled 阶段按「关键路径系数」施加，避免直接放大
         * assignments 触发 tile 补齐的离散跳变。 */
        const assignmentsPerCard = totalAssignments / activeRanks;
        /* 权重访存按「本步实际被激活的本地专家数」计：
         * 低并发时只有少量专家被命中，只需加载这部分专家权重；
         * 并发增大（每卡分配数超过本地专家数）后本地专家全部激活，权重全量加载。
         * 预填充阶段分配数远大于专家数，恒为全量激活。 */
        const expertsPerCard = Math.max(1, model.nRouted / ep);
        const activatedExperts = Math.min(expertsPerCard, Math.max(1, assignmentsPerCard));
        /* 每专家承载的 token 数：总分配数 ÷ 激活专家数。
         * 激活专家数可能非整数（如低并发下平均 1.5 个专家被命中），
         * 但物理上组数必须取整。这里让 shape 的 m = totalM / 取整后的组数，
         * 保证恒等式 groups × m ≡ totalM 严格成立；非整数部分体现为
         * 各组的平均行数（0.75 行/组），并计入行填充效率。 */
        const groupCount = Math.max(1, Math.round(activatedExperts));
        const expertTokens = assignmentsPerCard / activatedExperts;
        const expertTokensPerGroup = assignmentsPerCard / groupCount;
        /* Router 需要全部专家（含零计算专家）的 logits 才能做 top-k，
         * 跨 TP rank **复制**计算（不按头切分），因此不除 tp。 */
        add("moe_gate_topk", "linear",
          2 * at * model.hidden * model.routerExperts,
          wb * model.hidden * model.routerExperts + ab * at * model.hidden,
          { groupLabel: gLabel, fused: true, bytesFused: true, fusedFrom: "router_gemm + topk + softmax",
            wBytes: wb * model.hidden * model.routerExperts,
            balance: true,
            /* epilogue 的 Vector 成本：每个 logit 约 5 次向量操作（softmax），
             * top-k 选择按 E·log2(E) 次比较/交换计。与 GEMM 串行相加。 */
            gpFlops: at * (5 * model.routerExperts
              + 2 * model.routerExperts * Math.log2(Math.max(2, model.routerExperts))),
            gpElems: at * model.routerExperts,
            shape: { m: at, n: model.routerExperts, k: model.hidden } }, rep);
        /* 专家算力与权重访存都按「每卡」计：
         * expertTokens 已是 EP 切分后每卡的分配数，EP 覆盖了 TP×DP 的 rank 空间，
         * 因此这里不能再除以 tp（否则会二次切分）。 */
        const ps = model.paramScale || 1;
        /* LatentMoE：路由前先做 hidden→latent 下投影（ReplicatedLinear，不切 TP）。
         * 专家 GEMM 与 Dispatch/Combine 都在 latent 空间进行。 */
        if (model.moeLatent > 0) {
          add("routed_expert_down_proj", "linear",
            2 * at * model.hidden * moeExpertHidden,
            wb * model.hidden * moeExpertHidden + ab * at * model.hidden,
            { groupLabel: gLabel, wBytes: wb * model.hidden * moeExpertHidden,
              shape: { m: at, n: moeExpertHidden, k: model.hidden } }, rep);
        }
        /* 专家 GEMM 用 Grouped Batch MatMul（vLLM fused_moe / torch._grouped_mm）：
         * 每个被激活的本地专家一组独立权重，token 按专家分组后各做一次矩阵乘。
         * 因此 shape 带 groups = 激活专家数，形状效率按「组内行填充 + 组间不共享 wave」算。 */
        add("moe_expert_gate_up_proj", "linear",
          2 * assignmentsPerCard * moeExpertHidden * 2 * model.moeInter * ps,
          wb * activatedExperts * moeExpertHidden * 2 * model.moeInter * ps + ab * assignmentsPerCard * moeExpertHidden,
          { groupLabel: gLabel, fused: true, bytesFused: true, fusedFrom: "w1 + w3",
            wBytes: wb * activatedExperts * moeExpertHidden * 2 * model.moeInter * ps,
            activatedExperts, expertsPerCard, expertTokens, groupCount,
            assignmentsPerCard, activeRanks, grouped: true,
            balance: true,
            shape: { m: expertTokensPerGroup, n: 2 * model.moeInter * ps, k: moeExpertHidden,
              groups: groupCount,
              totalM: assignmentsPerCard } }, rep);
        add("moe_silu_and_mul", "elementwise",
          assignmentsPerCard * model.moeInter * ps * 5,
          // 读 2× + 写 1×；MegaMoE 把 SwiGLU 折进 gate_up GEMM 的 epilogue，
          // 中间激活不再落 HBM（Vector 算力仍保留）。
          megaMoe ? 0 : ab * assignmentsPerCard * 3 * model.moeInter * ps,
          { groupLabel: gLabel, fused: true, fusedFrom: "silu + mul", balance: true,
            shape: { elems: assignmentsPerCard * model.moeInter * ps } }, rep);
        add("moe_expert_down_proj", "linear",
          2 * assignmentsPerCard * model.moeInter * ps * moeExpertHidden,
          wb * activatedExperts * model.moeInter * ps * moeExpertHidden + ab * assignmentsPerCard * model.moeInter * ps,
          { groupLabel: gLabel, activatedExperts, expertsPerCard, expertTokens, groupCount,
            assignmentsPerCard, activeRanks, grouped: true,
            wBytes: wb * activatedExperts * model.moeInter * ps * moeExpertHidden,
            balance: true,
            shape: { m: expertTokensPerGroup, n: moeExpertHidden, k: model.moeInter * ps,
              groups: groupCount,
              totalM: assignmentsPerCard } }, rep);
        /* 共享专家与路由专家同属结构图的「专家 / MLP」阶段，
         * 因此先发射共享专家，再进入 Combine → TP AllReduce → Latent 上投影。 */
        if (model.nShared > 0) {
          denseMlpOps(model.sharedExpertInter * model.nShared, "shared_expert_", rep, gLabel);
          /* 共享专家门：hidden→1 的 Linear + sigmoid，乘到共享专家输出上。 */
          if (model.sharedExpertGate) {
            add("shared_expert_gate", "linear",
              2 * at * model.hidden,
              wb * model.hidden + ab * at * model.hidden,
              { groupLabel: gLabel, shape: { m: at, n: 1, k: model.hidden } }, rep);
          }
        }
        /* LatentMoE：Combine 之后对 latent 做可选 RMSNorm，再上投影回 hidden。 */
        if (model.moeLatent > 0) {
          if (model.latentMoeNorm) {
            add("routed_expert_norm", "elementwise",
              at * moeExpertHidden * 6 * 2,
              ab * at * moeExpertHidden * 2,
              { groupLabel: gLabel, shape: { elems: at * moeExpertHidden } }, rep);
          }
          add("routed_expert_up_proj", "linear",
            2 * at * moeExpertHidden * model.hidden,
            wb * moeExpertHidden * model.hidden + ab * at * moeExpertHidden,
            { groupLabel: gLabel, wBytes: wb * moeExpertHidden * model.hidden,
              shape: { m: at, n: model.hidden, k: moeExpertHidden } }, rep);
        }
      }

      /* ---- 6b. mHC POST / Comb：MLP 输出分发回多流并做流间混合 ---- */
      if (model.hcMult > 1) {
        const hc = model.hcMult;
        add("mhc_mlp_post", "elementwise",
          2 * at * model.hidden * hc,
          at * model.hidden * (1 + hc) * ab,
          { groupLabel: gLabel,
            precKey: prec.actKey, actBytes: ab,
            formats: { in: prec.actKey, out: prec.actKey, weight: null },
            shape: { elems: at * model.hidden * hc } }, rep);
        add("mhc_mlp_comb", "elementwise",
          2 * at * model.hidden * (hc + hc * hc),
          at * model.hidden * 2 * hc * ab,
          { groupLabel: gLabel,
            precKey: prec.actKey, actBytes: ab,
            formats: { in: prec.actKey, out: prec.actKey, weight: null },
            shape: { elems: at * model.hidden * hc } }, rep);
      }
    });

    /* mHC 出口：最后一层输出仍是 hc_mult 条流，进入 LM Head 前压回一条。 */
    if (model.hcMult > 1) {
      const hc = model.hcMult;
      add("mhc_final", "elementwise",
        2 * at * model.hidden * hc,
        ab * at * model.hidden * (hc + 1),
        { perLayer: false, fused: true, bytesFused: true,
          fusedFrom: `mHC final compress (hc_mult=${hc})`,
          shape: { elems: at * model.hidden * hc } }, 1);
    }

    /* ---- Final RMSNorm（model.norm）----
     * 所有 Transformer 在 LM Head 之前都有一次最终 RMSNorm（Llama/Qwen/DeepSeek
     * 的 `model.norm`）；此前漏建，会少一次 hidden 维 norm 的耗时。 */
    add("final_layernorm", "elementwise",
      at * model.hidden * 6,
      ab * at * model.hidden * 2,
      { perLayer: false, shape: { elems: at * model.hidden } }, 1);

    /* ---- LM Head（尾 stage；vLLM 中为 ParallelLMHead + logits processor） ----
     * 与 embedding 同理：始终建出，PP 展开时通过 edgeTime 只计一次。
     *
     * Prefill 真实只对每条序列的**最后一个 token** 取 logits（vLLM
     * `selected_token_indices`），而不是全部 prompt token；只有请求了
     * prompt logprobs 时才需要全 token logits。旧实现用 `at`（rank 上全部
     * query）作 M，短 prompt / 大词表下会把 lm_head 高估 promptLen 倍。
     * PCP 下每条序列的末 token 只落在一个 rank 上，按 rank 平均为
     * `abatch/pcpEff`。Decode 每个草稿/校验 token 都要 logits，仍用 `at`。 */
    const logitTokens = isPrefill
      ? (so.promptLogprobs ? at : Math.max(1, abatch / Math.max(1, pcpEff)))
      : at;
    if (!model.tied) {
      add("lm_head", "linear",
        2 * logitTokens * model.hidden * model.vocab / tp,
        wb * model.vocab * model.hidden / tp + ab * logitTokens * model.hidden,
        { perLayer: false, shape: { m: logitTokens, n: model.vocab / tp, k: model.hidden } }, 1);
    }

    /* ---- 按层放大 & 计算时间 ----
     * 执行单元细分：
     *   cube  — 矩阵乘（Linear / Attention 的 QK^T·PV），受矩阵算力与 HBM 带宽约束
     *   vector— 向量单元（norm、激活、残差、路由 softmax），受 vector 算力约束
     *   hbm   — 纯访存（embedding 查表、KV 读写），受 HBM 带宽约束
     * 每类算子分别给出 cube / vector / mem 三条时间，取实际执行单元的那条。
     */
    const vpeak = chipVectorPeak(chip);
    const rawVecPeak = num(chip.vector, num(chip.bf16) / 16) * 1e12;   // Vector 峰值（未折算）
    const rawPeak = chipPeak(chip, precKey) * 1e12;   // 峰值算力（未折算）
    const rawBw = num(chip.bw) * 1e9;                 // 峰值带宽（未折算）
    const vsBase = VENDOR_SPEC[chip.vendor] || VENDOR_SPEC.NVIDIA;
    const vs = {
      tileM: vsBase.tileM, tileN: vsBase.tileN,
      cores: Math.max(1, num(chip.cores, vsBase.cores)),
      // 图模式整图 replay：host 侧 launch 被摊薄，但 kernel 仍有派发/驻留成本
      launchUs: graphMode ? 0.3 : num(chip.launchUs, vsBase.launchUs),
      floorRatio: vsBase.floorRatio,
      vecWidth: vsBase.vecWidth,
      memRow: vsBase.memRow,
      // 每个 kernel 的算子头尾开销下限（按芯片系列，可被 kernelFloorUs 覆盖）
      kernelFloorUs: chipKernelFloorUs(chip)
    };
    const scaled = ops.map(op => {
      // 算子已按层分组添加，循环次数由 op.repeat 表示（PP 切分时已按 stage 比例缩放）
      const mult = op.perLayer ? op.repeat : 1;
      const flops = op.flops * mult;
      const bytes = op.bytes * mult;
      const engine = op.kind === "elementwise" ? "vector"
        : op.kind === "memory" ? "hbm" : "cube";
      const sh = op.shape || {};

      /* ---- 形状相关的有效利用率 ----
       * 大 GEMM 能铺满执行单元并跑满累加流水，利用率接近全局 computeEff；
       * 小算子（router、q_a_proj、norm、激活）受 tile 量化与尾块影响，
       * 有效算力/带宽显著低于峰值。这里把「形状效率」作为全局效率之上的
       * 二次折减，得到该算子自己的有效峰值。 */
      const isCube = engine === "cube";
      const elems = sh.elems != null ? sh.elems : (sh.m || 1) * Math.max(1, sh.n || 1);
      const groups = Math.max(1, Math.round(sh.groups || 1));
      const shapeEff = isCube
        ? (groups > 1
            // sh.m 为每专家 M；totalM 为精确总行数（缺省时 groups×m）
            ? groupedGemmEff(sh.m || 1, sh.n || 1, sh.k || 1, groups, vs.cores, vs,
                sh.totalM != null ? sh.totalM : null)
            : tileEff(sh.m || 1, sh.n || 1, sh.k || 1, vs.cores, vs, true))
        : engine === "vector"
          ? vectorEff(elems, vs.cores, vs)
          : 1;
      /* 每算子精度：默认沿用全局；indexer 等算子用独立精度，
       * 因而其峰值算力档位（FP4/FP8/BF16）与激活/权重字节也不同。 */
      const oab = op.actBytes != null ? op.actBytes : ab;
      const owb = op.weightBytes != null ? op.weightBytes : wb;
      const opRawPeak = op.precKey ? chipPeak(chip, op.precKey) * 1e12 : rawPeak;
      const opPeakFull = op.precKey
        ? opRawPeak * num(chip.computeEff, 0.7) : peak;
      const rowBytes = sh.rowBytes != null
        ? sh.rowBytes
        : (sh.n ? sh.n * oab : bytes / Math.max(1, sh.m || 1));
      const memShape = engine === "hbm" ? memEffShape(rowBytes, vs) : 1;

      let opPeak = opPeakFull * shapeEff;        // 该算子有效算力
      let opVecPeak = vpeak * shapeEff;          // 该算子有效向量算力

      /* ---- L2 Cache 与 Tiling ----
       * 超大矩阵无法整体放进 UB / register，必须按 tile 分块计算：
       *   - 每个输出 tile 都要读一次 A tile（tileM×K）与 B tile（K×tileN），
       *     并把 C tile（tileM×tileN）写回；
       *   - 因此 tile 级访存总量 = tiles × (A_tile + B_tile + C_tile)，
       *     通常远大于「A + B + C 各读一次」的理想字节数；
       *   - 这些重复读写主要落在 L2（中间结果/相邻 tile 复用），
       *     只有首次装入与最终写回走 HBM。
       * 访存时间取 HBM 与 L2 两条路径的较大者：
       *   tMem = max(理想HBM字节 / HBM带宽, tile级L2字节 / L2带宽)
       * 非矩阵算子（norm / 激活 / embedding / KV）没有 tile 复用，
       * 仍按工作集能否装进 L2 在 HBM 与 L2 带宽之间线性混合。 */
      const l2CapBytes = num(chip.l2Capacity, 0) * 1e6;
      const l2BwPeak = num(chip.l2Bw, 0) * 1e9;
      const hbmBw = bw * memShape;
      const l2BwEff = l2BwPeak * memShape;
      /* 访存可按读/写/读写分别给出（msModeling 口径）。默认三者带宽相同，
       * 结果与「总字节 / 带宽」完全一致；芯片可用 bwRead/bwWrite 覆盖。 */
      const hasSplitMem = !!(op.meta && (op.meta.readBytes != null
        || op.meta.writeBytes != null || op.meta.rwBytes != null));
      const hbmReadBw = num(chip.bwRead, 0) > 0 ? num(chip.bwRead) * 1e9 * memShape : hbmBw;
      const hbmWriteBw = num(chip.bwWrite, 0) > 0 ? num(chip.bwWrite) * 1e9 * memShape : hbmBw;
      /* 随路格式转换（ND↔NZ、token 重排等）的额外搬运字节。 */
      const transBytes = Math.max(0, num(op.meta && op.meta.transBytes, 0)) * mult;
      const hbmTimeOf = () => (hasSplitMem
        ? num(op.meta.readBytes, 0) / Math.max(1, hbmReadBw)
          + num(op.meta.writeBytes, 0) / Math.max(1, hbmWriteBw)
          + num(op.meta.rwBytes, 0) / Math.max(1, hbmBw)
        : bytes / Math.max(1, hbmBw)) + transBytes / Math.max(1, hbmBw);

      let l2Fit = 0, l2Bytes = 0, tileCount = 0, tMemHbm = 0, tMemL2 = 0, opBw = hbmBw;
      /* Attention 的 KV 是流式读取，不适用 GEMM 的 tile 重读模型；
       * 其字节已按「每请求一份 KV（稠密）/ 每 query gather（稀疏）」给出。 */
      const hasGemmShape = isCube && !sh.attn && sh.m != null && sh.n != null && sh.k != null;
      if (hasGemmShape) {
        const groups = Math.max(1, Math.round(sh.groups || 1));
        const tm = groups > 1 ? groupTileM(sh.m, vs) : vs.tileM;
        const tn = vs.tileN;
        const tilesM = Math.max(1, Math.ceil(sh.m / tm));
        const tilesN = Math.max(1, Math.ceil(sh.n / tn));
        tileCount = tilesM * tilesN * groups;
        const aTile = tm * sh.k * oab;
        const bTile = sh.k * tn * owb;
        const cTile = tm * tn * oab;
        const tileL2 = tileCount * (aTile + bTile + cTile);
        /* L2 复用：标准 GEMM 按 K 分块，A/B 的每个元素只从 HBM 读一次，
         * C 按 K-panel 累加。旧模型假设每个输出 tile 都重读 A/B（零复用），
         * 对能放进 L2 的权重/激活会高估访存 20%+。取两者较小值：
         *   - 唯一流量上界：A + B + kPanel·C
         *   - 零复用上界：tileCount·(A_tile + B_tile + C_tile) */
        const abBytes = groups * (sh.m * sh.k * oab + sh.k * sh.n * owb);
        const cBytes = (sh.totalM != null ? sh.totalM : groups * sh.m) * sh.n * oab;
        const kPanel = Math.max(1, Math.ceil(abBytes / Math.max(1, l2CapBytes)));
        l2Bytes = Math.min(tileL2, abBytes + kPanel * cBytes);
        tMemHbm = hbmTimeOf();
        tMemL2 = l2Bytes / Math.max(1, l2BwEff);
        l2Fit = (l2CapBytes > 0 && l2Bytes > 0)
          ? Math.min(1, l2CapBytes / l2Bytes) : 0;
        // 有效带宽 = 理想字节 / 实际访存时间（含 L2 重复读写）
        opBw = bytes / Math.max(1e-12, Math.max(tMemHbm, tMemL2));
      } else {
        /* 非矩阵算子没有 tile 复用：工作集装进 L2 时按 L2 流式带宽，
         * 装不下则回落到 HBM 流式带宽。旧写法在容量处硬切换，会让模型在
         * 容量两侧都与实测反向偏离（950DT 125.8MB 实测 4.06TB/s、251.7MB
         * 3.69TB/s；GPU 62.9MB 2.32TB/s、125.8MB 仅 1.08TB/s）。这里拆成
         * 两个独立效率并做窄带过渡：
         *   L2 流式带宽 = 标称 L2 × l2Eff（实测 950DT≈0.77、GPU≈0.93）
         *   HBM 流式带宽 = 标称 HBM × memEffStream（缺省=memEff）
         *   hit = clamp(1 − (工作集/容量 − 1)/band, 0, 1)，band=0.15
         * 容量内 hit=1，超出 15% 后 hit=0；过渡带内线性混合，无跳变。
         * 若芯片显式给出 cacheHitRatio，则用「命中/未命中」两点混合：
         *   effBw = r·L2Bw + (1-r)·HBM/penalty
         * r 必须来自实测标定，不能由工作集/容量推导。 */
        const cacheR = num(chip.cacheHitRatio, -1);
        if (cacheR >= 0 && cacheR <= 1 && l2CapBytes > 0 && l2BwPeak > 0) {
          const missPenalty = Math.max(1, num(chip.cacheMissPenalty, 4.5));
          const effBw = cacheR * Math.max(hbmBw, l2BwEff) + (1 - cacheR) * hbmBw / missPenalty;
          l2Fit = cacheR;
          opBw = Math.max(hbmBw / missPenalty, effBw);
        } else {
          const memEff = num(chip.memEff, 0.8);
          const hbmStreamBw = hbmBw * num(chip.memEffStream, memEff) / Math.max(1e-9, memEff);
          const l2StreamBw = l2BwPeak * num(chip.l2Eff, 1) * memShape;
          const ratio = bytes / Math.max(1, l2CapBytes);
          const hit = (l2CapBytes > 0 && l2BwPeak > 0)
            ? clamp(1 - (ratio - 1) / 0.15, 0, 1) : 0;
          l2Fit = hit;
          opBw = hit * Math.max(hbmStreamBw, l2StreamBw) + (1 - hit) * hbmStreamBw;
        }
        tMemHbm = bytes / Math.max(1, opBw) + transBytes / Math.max(1, opBw);
      }

      /* Attention 不是单个大 GEMM：QK^T → softmax → PV 串行依赖。
       * 合成 GEMM 形状会把窄维藏进 heads·(qk+v) 的大 N 里，掩盖 tile 量化，
       * 也漏掉 softmax 的向量成本。这里按三段分别估：QK/PV 用同形状 dense
       * GEMM 的实测效率，再乘当前融合 kernel 的实现效率（可随调优提升）。 */
      let tCompute;
      if (engine === "cube" && op.kind === "attention" && sh.attn && sh.qkDim && sh.vDim) {
        const qk = sh.qkDim, v = sh.vDim;
        const kvLen = sh.kEff != null ? sh.kEff : (sh.k || 1);
        const fQK = flops * qk / Math.max(1, qk + v);
        const fPV = flops * v / Math.max(1, qk + v);
        const qkEff = attnQkEff(sh.m || 1, kvLen, qk, sh.heads || 1, vs.cores, vs);
        const pvEff = attnPvEff(sh.m || 1, v, kvLen, sh.heads || 1, vs.cores, vs);
        const kernelEff = sh.mla
          ? num(chip.mlaKernelEff, MLA_KERNEL_EFF)
          : num(chip.attnKernelEff, ATTN_KERNEL_EFF);
        const tQK = fQK / Math.max(1, opPeakFull * qkEff * kernelEff);
        const tPV = fPV / Math.max(1, opPeakFull * pvEff * kernelEff);
        /* 每个 query-key 分数约 5 个向量操作（online max / exp / sum / 归一化）。 */
        const scoreCount = flops / Math.max(1e-9, 2 * (qk + v));
        const tSoft = scoreCount * ATTN_SOFT_OPS / Math.max(1, vpeak);
        tCompute = tQK + tPV + tSoft;
      } else if (engine === "cube" && op.meta && op.meta.gpFlops != null) {
        /* 一个算子内同时有 Cube 与 Vector 工作（如 router = GEMM + topk/softmax）。
         * 两者在同一 kernel/同一 core 上串行执行，因此时间相加而不是取 max。
         *   mmaFlops 缺省用总 flops；gpFlops 用 Vector 峰值 × 向量形状效率。 */
        const mmaF = op.meta.mmaFlops != null ? op.meta.mmaFlops : flops;
        const gpF = Math.max(0, num(op.meta.gpFlops, 0));
        const gpElems = Math.max(1, Math.round(num(op.meta.gpElems, gpF)));
        const gpEff = vectorEff(gpElems, vs.cores, vs);
        const tMma = mmaF / Math.max(1, opPeak);
        const tGp = gpF / Math.max(1, vpeak * gpEff);
        tCompute = tMma + tGp;
      } else {
        tCompute = flops / Math.max(1, opPeak);
      }
      let tMem = Math.max(tMemHbm, tMemL2);

      /* ---- 理论 Roofline（无标定）----
       * 用协议/ISA 上限替换标定效率；访存 = 一次延迟 + 稳态流量/带宽，
       * L2 按工作集容量硬切换，不做带宽爬坡。 */
      if (rooflineMode === "theoretical") {
        const th = ROOFLINE_THEORY;
        const issue = engine === "vector" ? th.issueVector : th.issueCube;
        /* 每算子精度：indexer 等用独立峰值（FP4/FP8），不能沿用全局精度。 */
        const peakTh = engine === "vector" ? rawVecPeak : opRawPeak;
        /* 形状效率沿用几何量化（wave/tile/窄维），只替换全局效率：
         * computeEff(0.7) → issue(0.95)，并去掉实测 kernelEff。 */
        opPeak = peakTh * issue * shapeEff;
        opVecPeak = rawVecPeak * th.issueVector * shapeEff;

        if (engine === "cube" && op.kind === "attention" && sh.attn && sh.qkDim && sh.vDim) {
          const qk = sh.qkDim, v = sh.vDim;
          const kvLen = sh.kEff != null ? sh.kEff : (sh.k || 1);
          const fQK = flops * qk / Math.max(1, qk + v);
          const fPV = flops * v / Math.max(1, qk + v);
          const qkEff = attnQkEff(sh.m || 1, kvLen, qk, sh.heads || 1, vs.cores, vs);
          const pvEff = attnPvEff(sh.m || 1, v, kvLen, sh.heads || 1, vs.cores, vs);
          const tQK = fQK / Math.max(1, peakTh * issue * qkEff);
          const tPV = fPV / Math.max(1, peakTh * issue * pvEff);
          const scoreCount = flops / Math.max(1e-9, 2 * (qk + v));
          const tSoft = scoreCount * ATTN_SOFT_OPS / Math.max(1, rawVecPeak * th.issueVector);
          tCompute = tQK + tPV + tSoft;
        } else if (engine === "cube" && op.meta && op.meta.gpFlops != null) {
          const mmaF = op.meta.mmaFlops != null ? op.meta.mmaFlops : flops;
          const gpF = Math.max(0, num(op.meta.gpFlops, 0));
          const gpElems = Math.max(1, Math.round(num(op.meta.gpElems, gpF)));
          const gpEff = vectorEff(gpElems, vs.cores, vs);
          tCompute = mmaF / Math.max(1, peakTh * issue * shapeEff)
            + gpF / Math.max(1, rawVecPeak * th.issueVector * gpEff);
        } else {
          tCompute = flops / Math.max(1, peakTh * issue * shapeEff);
        }

        /* 方向感知：读写混合时总线共享并计入转向，不能把 R/W 当并行相加。 */
        const hasR = hasSplitMem ? num(op.meta.readBytes, 0) > 0 : true;
        const hasW = hasSplitMem ? num(op.meta.writeBytes, 0) > 0 : true;
        const mixed = hasR && hasW;
        const hbmEff = mixed ? th.protocolRead * th.turnaround
          : (hasW && !hasR ? th.protocolWrite : th.protocolRead);
        const hbmBwTh = rawBw * hbmEff;
        const l2BwTh = Math.max(1, l2BwPeak) * th.l2;
        const latHbm = th.latHbmUs * 1e-6;
        const latL2 = th.latL2Us * 1e-6;
        const trafficTh = hasSplitMem
          ? num(op.meta.readBytes, 0) + num(op.meta.writeBytes, 0) + num(op.meta.rwBytes, 0)
          : bytes;
        if (hasGemmShape) {
          tMemHbm = (trafficTh + transBytes) / Math.max(1, hbmBwTh);
          tMemL2 = l2Bytes / Math.max(1, l2BwTh);
          tMem = Math.max(latHbm + tMemHbm, latL2 + tMemL2);
          l2Fit = (l2CapBytes > 0 && l2Bytes > 0) ? Math.min(1, l2CapBytes / l2Bytes) : 0;
        } else if (l2CapBytes > 0 && bytes <= l2CapBytes) {
          tMemHbm = 0;
          tMemL2 = (trafficTh + transBytes) / Math.max(1, l2BwTh);
          tMem = latL2 + tMemL2;
          l2Fit = 1;
        } else {
          tMemHbm = (trafficTh + transBytes) / Math.max(1, hbmBwTh);
          tMemL2 = 0;
          tMem = latHbm + tMemHbm;
          l2Fit = 0;
        }
        opBw = bytes / Math.max(1e-12, tMem);
      }

      const tVector = flops / Math.max(1, opVecPeak);
      const tExec = engine === "vector" ? tVector : engine === "hbm" ? 0 : tCompute;
      const tBody = Math.max(tExec, tMem);

      /* ---- 基础开销 ----
       * 基础开销是**不可被掩盖**的那部分：kernel 派发、块调度、流水填充/排空。
       * 它不能与 kernel 本体互相抵消，因此直接加在本体时间上，而不是取 max。
       * 每个 kernel 至少计入芯片的「算子头尾开销」（910=3.5us、950=2.1us、
       * GPU=1.5us，可由 kernelFloorUs 覆盖），图模式也不例外；
       * eager 下再叠加厂商 launch 延迟与流水填充成本。
       * 融合关闭时一个融合算子拆成多个子 kernel，开销按 kernel 数累计。 */
      const kernels = Math.max(1, op.launches || 1) * mult;
      const launchUs = vs.launchUs;
      const tLaunch = kernels * launchUs * 1e-6;
      // 真实 launch 的流水填充/排空（非图模式）
      const tMinBody = kernels * launchUs * 1e-6 * (engine === "hbm" ? 1.0 : 1.5);
      /* 硬性下限：每个 kernel 的算子头尾开销（图模式也不例外）。
       * roofline 极限口径：默认只取芯片的 kernelFloorUs，不按算子类型或精度
       * 额外放大；芯片可用 kindFloorUs / mmaFloorUs 显式覆盖。 */
      const floorKind = (op.meta && op.meta.floorKind) || op.kind;
      const floorUs = chipKindFloorUs(chip, floorKind, vs.kernelFloorUs);
      const tFloor = kernels * floorUs * 1e-6;
      let tFixed = Math.max(tMinBody, tLaunch, tFloor);
      /* 理论模式只保留不可掩盖的 kernel 头尾下限，不叠加 eager launch 放大。 */
      if (rooflineMode === "theoretical") tFixed = kernels * vs.kernelFloorUs * 1e-6;

      /* ---- EP 负载均衡（仅 MoE 专家算子） ----
       * 峰均比描述的是** token 数量**的倾斜：最热 EP rank 承载更多 token，
       * 因此其专家计算与激活流量按峰均比放大；权重流量不放大——每卡加载的
       * 本地专家权重只取决于该卡负责的专家集合，与命中多少 token 无关。
       * 放大的是「时间」而不是 token 数，避免触发 tile 补齐的离散跳变。 */
      const bal = (op.balance && epBalance) ? epPar : 1;
      const wBytesTotal = ((op.meta && op.meta.wBytes) || 0) * mult;
      const wShare = bytes > 0 ? Math.min(1, wBytesTotal / bytes) : 0;
      const tComputeB = tCompute * bal;
      const tVectorB = tVector * bal;
      const tMemB = tMem * (wShare + (1 - wShare) * bal);
      const tExecB = engine === "vector" ? tVectorB : engine === "hbm" ? 0 : tComputeB;
      const tBodyB = Math.max(tExecB, tMemB);
      const time = tBodyB + tFixed;
      const memScale = tMem > 0 ? tMemB / tMem : 1;
      const tMemHbmB = tMemHbm * memScale;
      const tMemL2B = tMemL2 * memScale;
      const opBwB = tMemB > 0 ? bytes / tMemB : opBw;

      let bottleneck = "balanced";
      if (tExecB > tMemB * 1.15) bottleneck = "compute";
      else if (tMemB > tExecB * 1.15) bottleneck = "memory";
      // 固定开销占主导时单独标注，避免被误读成算力/带宽瓶颈
      if (tFixed > Math.max(tExecB, tMemB) * 1.0) bottleneck = "overhead";

      /* fast 模式只服务帕累托/寻优的聚合耗时，不需要形状明细、利用率、
       * 诊断三元组与数据格式等展示字段。返回精简对象可显著减少逐算子
       * 分配与 GC；下游 estimate 仍会读取 name/engine/kind/meta/bytes/
       * repeat/time/flops/tFixed/launches/fused/bottleneck 等聚合字段。 */
      if (fast) {
        return {
          name: op.name, kind: op.kind, engine, meta: op.meta,
          repeat: op.perLayer ? mult : 1,
          groupLabel: op.groupLabel || "",
          fused: op.fused, launches: op.launches,
          flops, bytes, time, tFixed, bottleneck, shape: sh,
          /* 算子级 Batch 曲线（renderOpBatchCurve）用 fast 模式逐档估算，
           * 仍需要 MFU / MBU，因此这里保留利用率字段。 */
          utilCompute: time > 0
            ? flops / time / Math.max(1, engine === "vector" ? rawVecPeak : opRawPeak)
            : 0,
          utilMem: time > 0 ? bytes / time / Math.max(1, rawBw) : 0
        };
      }

      /* 诊断三元组：瓶颈通路 / 屋顶率 / 资源占比。
       *   boundPath：工作点最靠近哪条屋顶（cube/vector/hbm/l2）；
       *   roofRate ：min(计算, 访存) / 实际耗时，越接近 1 越贴近屋顶；
       *   share    ：计算 / 访存 / 固定开销 各占实际耗时的比例。 */
      const boundPath = engine === "vector" ? "vector"
        : engine === "hbm" ? "hbm"
        : (tExecB >= tMemB ? "cube" : (tMemL2 > tMemHbm ? "l2" : "hbm"));
      const roofRate = time > 0 ? Math.min(tExecB, tMemB) / time : 0;
      const share = time > 0
        ? { compute: tExecB / time, mem: tMemB / time, fixed: tFixed / time }
        : { compute: 0, mem: 0, fixed: 0 };

      // meta.wBytes 是单次循环的权重字节，需与 bytes 同口径放大
      const shapeInfo = describeShape(engine, sh, vs, flops, bytes, wBytesTotal);
      if (bal > 1) {
        shapeInfo.rows.unshift(["负载峰均比", `${bal}×（专家计算与激活流量；权重流量不放大）`]);
      }
      if (hasGemmShape) {
        shapeInfo.rows.push(["Tiling", `${tileCount} 个输出 tile（${vs.tileM}×${vs.tileN}）`]);
        shapeInfo.rows.push(["L2 中间流量", `${(l2Bytes / 1e6).toFixed(2)} MB（tile 级重复读写）`]);
        shapeInfo.rows.push(["HBM / L2 时间（单次）", `${(tMemHbmB / mult * 1e6).toFixed(1)} / ${(tMemL2B / mult * 1e6).toFixed(1)} us`]);
      } else if (l2CapBytes > 0) {
        shapeInfo.rows.push(["L2 工作集（单次）", `${(bytes / mult / 1e6).toFixed(2)} MB / 容量 ${(l2CapBytes / 1e6).toFixed(0)} MB`]);
        shapeInfo.rows.push(["L2 命中比例", `${(l2Fit * 100).toFixed(1)}% · 有效带宽 ${(opBwB / 1e9).toFixed(0)} GB/s`]);
      }
      return {
        name: op.name, kind: op.kind, engine, meta: op.meta,
        rooflineMode,
        repeat: op.perLayer ? mult : 1,
        groupLabel: op.groupLabel || "",
        fused: op.fused, fusedFrom: op.fusedFrom,
        launches: op.launches,
        flops, bytes, tCompute: tComputeB, tVector: tVectorB, tMem: tMemB, time, bottleneck,
        tBody: tBodyB, tFixed, tLaunch, fixedUs: floorUs,
        boundPath, roofRate, share,
        shapeEff, memShape, opPeak, opRawPeak, opVecPeak, opRawVecPeak: rawVecPeak,
        opBw: opBwB, l2Fit,
        precKey: op.precKey, formats: op.formats,
        l2Bytes, tileCount, tMemHbm: tMemHbmB, tMemL2: tMemL2B,
        balancePar: bal,
        shape: sh, shapeText: shapeInfo.text, shapeRows: shapeInfo.rows,
        // 每卡/每次循环的规模（repeat 已摊到单层）
        perRepeatFlops: op.flops, perRepeatBytes: op.bytes,
        // 利用率：相对硬件峰值。Vector 算子必须用 Vector 峰值，
        // 否则会拿 Cube 峰值作分母，利用率被低估一个数量级。
        utilCompute: time > 0
          ? flops / time / Math.max(1, engine === "vector" ? rawVecPeak : opRawPeak)
          : 0,
        utilMem: time > 0 ? bytes / time / Math.max(1, rawBw) : 0,
        ai: bytes > 0 ? flops / bytes : 0,
        achieved: time > 0 ? flops / time : 0
      };
    });

    /* ---- 通信 ----
     * 超节点内走 Scale-Up（高带宽、低时延），跨超节点走 Scale-Out（RoCE/IB）。
     * 集合通信按「组内节点数」拆分：组内部分用 scaleUp，跨组部分用 scaleOut。
     * 两条通道是相互独立的物理链路，可并行搬运各自的目的地数据；因此
     * 传输耗时取较慢的一条，而不是两段耗时相加。
     */
    const comms = [];
    const actBytes = ab;
    const superSize = Math.max(1, num(chip.supernodeSize, 8));
    const groupCount = Math.max(1, Math.ceil(ep / superSize));

    /* DeepEP 类通信优化参数（由调用方通过 wl.commOpts 传入） */
    const commOpts = {
      // Dispatch 传输精度相对激活精度的字节比：1=同精度，0.5=FP8 传输
      precisionScale: clamp(num(wl.commPrecisionScale, 1), 0.25, 1),
      // 节点内先聚合再跨节点发送
      intraNodeMerge: wl.intraNodeMerge !== false,
      // 同一 token 命中同 rank 多专家时去重
      groupDedup: wl.groupDedup !== false
    };
    /* Combine 的精度比 Dispatch 高一档（DeepEP 实践）：
     *   Dispatch MXFP8 → Combine BF16
     *   Dispatch MXFP4 → Combine MXFP8
     * 即 combine 每元素字节 = min(2, dispatch 每元素字节 × 2)，
     * 上限 BF16（2B）——激活本身已是 BF16 时两者相同。
     * 原因：Dispatch 只需把 token 隐状态送到目标 rank，精度损失可由专家权重吸收；
     * Combine 回传的是专家计算结果，若再用低精度会直接叠加到最终输出上。 */
    const dispatchBytesPerElem = ab * commOpts.precisionScale;
    const combineBytesPerElem = Math.min(2, dispatchBytesPerElem * 2);
    let commDebug = null;

    /* 通信耗时 = 传输时间 + 基础开销。
     * 传输时间：组内 + 跨组两段；interScale 用于跨节点流量压缩（如节点内先聚合）。
     * 基础开销：每次集合通信的固定成本，包括
     *   - kernel launch / 下发（host 侧构造通信任务）
     *   - 建链与同步（barrier、flag 轮询）
     *   - 流水填充/排空（首包延迟，与 rank 数相关）
     * 实测参考：节点内 NVLink AllReduce 单次固定开销 ~10–15us，
     * 昇腾 HCCS/UB 约 15–25us。按芯片 vendor 取 collUs，并随 rank 数轻微增长。 */
    const collBaseUs = num(chip.collUs, (VENDOR_SPEC[chip.vendor] || VENDOR_SPEC.NVIDIA).collUs);
    /* collUs 是 eager 下单次集合通信的固定成本（含 host 侧下发 + 建链 + 流水填充）。
     * 图模式下 host 侧下发被整图 replay 摊薄，只剩 device 侧的建链/同步/填充，
     * 与计算 kernel 的处理口径保持一致（扣除 launchUs，换入 0.3us）。 */
    const eagerLaunchUs = num(chip.launchUs, (VENDOR_SPEC[chip.vendor] || VENDOR_SPEC.NVIDIA).launchUs);
    // collUs 中属于 host 下发的部分（eager 实测含一次 kernel launch）
    const commHostUs = Math.min(collBaseUs, eagerLaunchUs);
    // device 侧真实成本：建链、barrier、flag 轮询、流水填充
    const commDevUs = Math.max(0, collBaseUs - commHostUs);
    // 图模式只摊薄 host 侧下发，device 侧成本不变
    const commBaseUs = graphMode ? 0.3 + commDevUs : commHostUs + commDevUs;
    /* collUs 的实测基准就是「超节点内典型规模」的一次集合通信：
     * rank 数不超过超节点规模时固定开销不再放大（域内高带宽互联的
     * 建链/barrier 成本基本恒定），只有跨出超节点、建链与流水填充
     * 随 rank 数增加时才按 log2 增长。
     * 若参考规模取 min(8, S)，S=128 时域内 128 rank 会被放大 4 倍，
     * 反而得出「超节点越大越慢」，与拓扑语义矛盾。 */
    const commRefRanks = Math.max(2, superSize);
    /* Scale-Out（跨超节点，RoCE/IB）比 Scale-Up（NVLink/UB）多一次
     * NIC/RDMA 建链、交换机排队与跨节点 barrier，固定开销默认 +20us。
     * 该值可按芯片字段 soExtraUs 覆盖（IB 可下调，RoCE 可上调）。 */
    const soExtraUs = Math.max(0, num(chip.soExtraUs, 20));
    /* 集合通信算法与拓扑（NCCL/HCCL）：
     *   ring  : 大消息带宽利用率高，固定开销低；
     *   tree  : 小消息延迟低，但建链/barrier 固定开销更高。
     * railOptimized=false 时跨节点流量无法按 rail 均匀分摊，有效带宽按 0.75 折减。 */
    const collectiveAlgo = so.collectiveAlgo === "tree" ? "tree"
      : so.collectiveAlgo === "ring" ? "ring" : "auto";
    const commAlgoScale = collectiveAlgo === "tree" ? 0.85 : 1.0;
    const commAlgoFixedScale = collectiveAlgo === "tree" ? 1.25 : 1.0;
    /* 单步流水延迟（us）：ring 有 2(N-1) 步、tree 有 2log2(N) 步。
     * 小消息时它决定算法选择；大消息时带宽项主导。 */
    const commStepLatUs = Math.max(0, num(chip.commStepLatUs, 0.5));
    const railOptimized = so.railOptimized !== false;
    const railScale = railOptimized ? 1.0 : 0.75;
    const vendorCommScale = num(chip.commFixedScale,
      (VENDOR_SPEC[chip.vendor] || VENDOR_SPEC.NVIDIA).commFixedScale || 1.0);
    function commFixed(ranks, crossNode) {
      if (ranks <= 1) return 0;
      const grow = Math.max(0, Math.log2(Math.max(1, ranks) / commRefRanks));
      const extra = crossNode ? soExtraUs : 0;
      return (commBaseUs * commAlgoFixedScale * vendorCommScale * (1 + 0.25 * grow) + extra) * 1e-6;
    }

    function transferTime(bytes, groupSize, totalRanks, interScale, stepFactor) {
      if (totalRanks <= 1) return 0;
      const intraFrac = groupSize > 1 ? (groupSize - 1) / Math.max(1, totalRanks - 1) : 0;
      const intraBytes = bytes * intraFrac;
      const interBytes = (bytes - intraBytes) * (interScale == null ? 1 : interScale);
      /* 是否跨超节点必须按本次集合通信的 rank 数判断：
       * groupCount 由 EP 派生，TP/PCP/DCP 的 rank 数与 EP 无关，
       * 用 groupCount 会把「TP 跨超节点」误判为域内、错用 Scale-Up 带宽。 */
      const crossGroup = totalRanks > superSize;
      const interBw = crossGroup ? scaleOut : scaleUp;
      const crossScale = crossGroup ? railScale : 1;
      const factor = stepFactor == null ? commAlgoScale : stepFactor;
      /* 未跨超节点时两段共用 Scale-Up 链路，需按总字节计（串行占用）；
       * 跨超节点时组内走 Scale-Up、跨组走 Scale-Out，两条通道并行，
       * 关键路径 = max(组内耗时, 跨组耗时)。 */
      if (!crossGroup) {
        return ((intraBytes + interBytes) / scaleUp) * factor;
      }
      return Math.max(intraBytes / scaleUp, interBytes / (interBw * crossScale)) * factor;
    }

    /* AllReduce 的算法选择：
     *   ring 传输 = 2(N-1)/N · M，延迟 = 2(N-1) 步；
     *   tree 传输 = 2M，      延迟 = 2·log2(N) 步。
     * 大消息 ring 带宽更优，小消息 tree 延迟更低；auto 取较小者。 */
    function allReduceTime(rawBytes, groupSize, totalRanks) {
      if (totalRanks <= 1) return { time: 0, algo: "none", ring: 0, tree: 0 };
      const N = totalRanks;
      const ringXfer = transferTime(rawBytes, groupSize, totalRanks, null, 2 * (N - 1) / N);
      const treeXfer = transferTime(rawBytes, groupSize, totalRanks, null, 2);
      const fixed = commFixed(totalRanks, totalRanks > superSize);
      const ringLat = 2 * (N - 1) * commStepLatUs * 1e-6;
      const treeLat = 2 * Math.ceil(Math.log2(Math.max(2, N))) * commStepLatUs * 1e-6;
      const ring = ringXfer + fixed + ringLat;
      const tree = treeXfer + fixed * 1.25 + treeLat;
      const algo = collectiveAlgo === "ring" || collectiveAlgo === "tree"
        ? collectiveAlgo : (ring <= tree ? "ring" : "tree");
      return { time: algo === "tree" ? tree : ring, algo, ring, tree };
    }

    // 兼容旧调用：传输 + 一次基础开销
    function collectiveTime(bytes, groupSize, totalRanks, interScale) {
      if (totalRanks <= 1) return 0;
      return transferTime(bytes, groupSize, totalRanks, interScale)
        + commFixed(totalRanks, totalRanks > superSize);
    }

    /* 计算通信并行：vLLM 的 TP AllReduce 可与下一层计算部分重叠
     * （async output / 双流调度），暴露时间按 0.35 折算。 */
    const OVERLAP_TP = 0.35;
    const OVERLAP_MOE = 0.55;   // Dispatch/Combine 与共享专家/Attention 重叠

    if (tp > 1) {
      /* TP AllReduce 每次归约 [tokens × hidden]：
       *  - Attention 的 o_proj 按 TP 切分，每层 1 次；
       *  - FFN 的 down_proj：dense MLP 与「共享专家」按 TP 切分，各 1 次；
       *    路由专家按 EP 切分、输出完整 hidden，不需要 TP AllReduce。
       * 因此 mlp AllReduce 只统计 dense 层与含共享专家的 MoE 层，
       * 否则纯路由专家 MoE 会被多算一次全 hidden 的 AllReduce。 */
      let mlpARLayers = 0;
      groups.forEach((g, gi) => {
        const rep = groupReps[gi] || 0;
        if (rep <= 0) return;
        if (g.ffn !== "moe" || model.nShared > 0) mlpARLayers += rep;
      });
      const attnARLayers = stageLayers;
      /* 单次归约的原始 payload（未乘算法因子）：每卡 [tokens × hidden]。
       * ring/tree 的步数因子由 allReduceTime 内部处理，调用点不再手工乘。 */
      const perAR = tokens * model.hidden * actBytes;
      const count = attnARLayers + mlpARLayers;
      const bytes = perAR * count;
      const perCall = allReduceTime(perAR, Math.min(tp, superSize), tp);
      const fixedPerCall = commFixed(tp, tp > superSize) * (perCall.algo === "tree" ? 1.25 : 1);
      const xferPerCall = Math.max(0, perCall.time - fixedPerCall);
      const xfer = xferPerCall * count;
      const fixed = fixedPerCall * count;
      const raw = perCall.time * count;
      comms.push({
        name: "TP AllReduce", bytes, kind: "comm",
        time: overlapComm ? raw * OVERLAP_TP : raw,
        rawTime: raw, overlapped: overlapComm,
        calls: count, attnCalls: attnARLayers, mlpCalls: mlpARLayers,
        perCallBytes: perAR,
        algo: perCall.algo,
        ringTime: perCall.ring * count,
        treeTime: perCall.tree * count,
        transferTime: overlapComm ? xfer * OVERLAP_TP : xfer,
        fixedTime: overlapComm ? fixed * OVERLAP_TP : fixed,
        groupSize: tp, ranks: tp,
        // 单次 AllReduce 的归约张量：每卡 [token 数 × hidden]
        payloadShape: { rows: tokens, cols: model.hidden, bytesPerElem: actBytes },
        payloadText: `${fmtInt(tokens)} × ${fmtInt(model.hidden)}`,
        position: "o_proj / (dense|shared) down_proj → [AllReduce] → residual"
      });
    }
    /* ---- Context Parallel 通信 ----
     * PCP：prefill 的 KV 按序列切到 pcp 个 rank，attention 前需 AllGather
     *      其余 rank 的 KV 分片（ring/all-gather 语义）。
     * DCP：decode 每个 rank 只算 1/dcp 的 KV 分片，最后需合并 partial output/LSE。 */
    const kvElemPerToken = model.isMLA
      ? (model.kvLoraRank + model.qkRope)
      : 2 * model.kvHeads * model.headDim;
    if (pcpEff > 1) {
      const perLayer = abatch * kvElemPerToken * kb * seq * (pcpEff - 1) / pcpEff;
      const count = layersPerStage;
      const bytes = perLayer * count;
      const xfer = transferTime(bytes, Math.min(pcpEff, superSize), pcpEff);
      const fixed = count * commFixed(pcpEff, pcpEff > superSize);
      comms.push({
        name: "PCP KV AllGather", bytes, kind: "comm",
        time: xfer + fixed, rawTime: xfer + fixed, overlapped: false,
        calls: count, perCallBytes: perLayer,
        transferTime: xfer, fixedTime: fixed,
        groupSize: pcpEff, ranks: pcpEff,
        payloadShape: { rows: Math.round(seq * (pcpEff - 1) / pcpEff), cols: kvElemPerToken, bytesPerElem: kb },
        payloadText: `${fmtInt(seq * (pcpEff - 1) / pcpEff)} × ${fmtInt(kvElemPerToken)}`,
        position: "attention 前 → [PCP AllGather KV] → 本地 Q 与完整 KV 计算"
      });
    }
    if (dcpEff > 1) {
      const perLayer = tokens * model.hidden * actBytes * (dcpEff - 1) / dcpEff;
      const count = layersPerStage;
      const bytes = perLayer * count;
      const xfer = transferTime(bytes, Math.min(dcpEff, superSize), dcpEff);
      const fixed = count * commFixed(dcpEff, dcpEff > superSize);
      comms.push({
        name: "DCP Partial Merge", bytes, kind: "comm",
        time: xfer + fixed, rawTime: xfer + fixed, overlapped: false,
        calls: count, perCallBytes: perLayer,
        transferTime: xfer, fixedTime: fixed,
        groupSize: dcpEff, ranks: dcpEff,
        payloadShape: { rows: tokens, cols: model.hidden, bytesPerElem: actBytes },
        payloadText: `${fmtInt(tokens)} × ${fmtInt(model.hidden)}`,
        position: "attention 后 → [DCP 合并 partial output/LSE] → o_proj"
      });
    }

    if (model.isMoE && ep > 1 && model.moeLayers > 0) {
      /* ---- MoE Dispatch / Combine ----
       * 基线（朴素 AllToAll）：每 rank 发送本地全部 token 的 top-k 份隐状态（全精度、无去重）。
       * DeepEP 类优化：
       *  1. 低精度传输（BF16→FP8 等），通信量按字节比缩减
       *  2. 节点内合并（NVLink/UB 域内先聚合再跨节点发送），降低跨节点流量
       *  3. 分组去重：同一 token 的多个专家目标合并为一次发送
       *  4. 共享专家本地计算，不参与 dispatch
       */
      /* 本 stage 内实际执行的 MoE 层数：直接用 groupReps（已按 PP 切分并取整），
       * 保证与专家算子的循环次数完全一致。不能用 stageGroupCounts/pp，
       * 否则 PP=4 时会出现 58/4→15 与 groupReps=14 的不一致。 */
      const moeLayersInStage = groups.reduce((s, g, i) =>
        s + (g.ffn === "moe" ? groupReps[i] : 0), 0);
      const mLayers = moeLayersInStage;
      const opt = commOpts;
      const commBytesPerElem = dispatchBytesPerElem;
      const combineElemBytes = combineBytesPerElem;
      const intraSize = Math.min(ep, superSize);
      const interRanks = Math.max(1, ep - intraSize);

      /* 单卡每层需要发送的数据量：
       *     BS × (MTP+1) × top-k × hidden × bytesPerElem
       *
       * BS 是**单个 DP 组的平均 Batch**（vLLM 每个 DP 副本的 max_num_seqs），
       * MTP+1 是投机解码每步产出的 token 数（tokensPerStep）。
       *
       * localTokens = 总 tokens / attnDp，其中总 tokens = 总 Batch × (MTP+1)、
       * attnDp = min(DP, 总 Batch)，因此 localTokens 恒等于 BS × (MTP+1)，
       * **与 DP 组数、EP 规模都无关**：增加 DP 组只是把请求分摊到更多副本，
       * 单卡承担的 token 数不变。
       *
       * 这里不乘 (EP-1)/EP：AllToAll 中每张卡都要把本地 token 的 top-k 份
       * 隐状态发给对应专家所在卡，发送总量由本地 token 数决定，不随 EP 增大而缩小。 */
      const localTokens = tokens / attnDp;
      /* EP 负载均衡：AllToAll 的关键路径由**最热 rank** 决定。
       * 开启时按峰均比放大该 rank 的发送/接收 token 数，因此 Dispatch/Combine
       * 的 payload 与传输时间同步放大；固定开销（建链/barrier）不随 token 数变化。 */
      const epBal = epBalance ? epPar : 1;
      const dispatchTokens = localTokens * epBal;

      const payloadElems = dispatchTokens * model.effectiveTopk * moeExpertHidden;
      const dispatchBytes = payloadElems * commBytesPerElem * mLayers;

      // 基线：朴素 AllToAll，全精度、无合并、无去重
      const baselineDispatch = payloadElems * actBytes * mLayers;

      /* Combine：专家结果 → 原 rank。数据**形状**与 Dispatch 对称，
       * 但精度高一档（见 combineBytesPerElem），因此字节数不一定相等。 */
      const combineBytes = payloadElems * combineElemBytes * mLayers;

      /* 通信精度转换：Dispatch 把激活量化到传输精度，Combine 把结果反量化回激活精度。
       * 两者都是逐元素转换，消耗 Vector 算力；融合开启时随通信 kernel 完成，不额外读写 HBM。 */
      /* MegaMoE 在融合 kernel 内完成 per-token 量化/反量化，不再单独读写 HBM。 */
      const quantFused = fuseOps || megaMoe;
      if (commBytesPerElem !== ab) {
        add("dispatch_quant", "elementwise", payloadElems,
          quantFused ? 0 : payloadElems * (ab + commBytesPerElem),
          { groupLabel: "MoE", shape: { elems: payloadElems } }, mLayers);
      }
      if (combineElemBytes !== ab) {
        add("combine_dequant", "elementwise", payloadElems,
          quantFused ? 0 : payloadElems * (combineElemBytes + ab),
          { groupLabel: "MoE", shape: { elems: payloadElems } }, mLayers);
      }

      /* 分组去重：同一 token 的 top-k 个专家若落在**同一个 rank** 上，
       * 该 token 的隐状态只需往那个 rank 发一次，而不是 topk 次。
       *
       * 物理推导（去重后的实际载荷）：
       *   一个 token 命中 topk 个专家，这 topk 个专家随机落在 ep 个 rank 上。
       *   「至少被命中一次」的不同 rank 数的期望 = ep · (1 - (1-1/ep)^topk)。
       *   因此每个 token 真正需要发送的份数 = ep·(1-(1-1/ep)^topk)，而不是 topk。
       *
       * 两个必须成立的极限：
       *   ep = 1        → 1 份（全部专家都在本地，完全去重）
       *   ep ≫ topk     → 趋近 topk 份（专家几乎必然分散到不同 rank，去重无效）
       * 也就是说：**去重收益随 EP 增大而单调减弱**，这是物理方向。
       *
       * 旧实现的 `1-(topk-1)/(nRouted/ep)*0.5` 方向反了：EP 增大时
       * nRouted/ep 变小 → 该式变大 → dedupFactor 被压到 0.35 地板，
       * 结论变成「EP 越大去重越猛」，使 AllToAll 随 EP 坍缩 130×
       * （V4.1 batch=64：149MB@EP8 → 1.15MB@EP384），
       * 并让所有 EP/Pareto 结论偏向「大 EP 免费」。
       *
       * 另外，即使完全不去重，每卡发送量也只是「本地 token 数 × topk」，
       * 不乘 (EP-1)/EP —— 发送总量由本地 token 数决定，与 EP 规模无关
       * （见上方 localTokens 的说明）。 */
      const epRanks = Math.max(1, Math.round(ep));
      const distinctTargets = epRanks * (1 - Math.pow(1 - 1 / epRanks, Math.max(1, model.effectiveTopk)));
      // 归一到「朴素按 topk 份发送」的倍数；ep=1 时为 1/topk
      const dedupFactor = opt.groupDedup === false
        ? 1
        : clamp(distinctTargets / Math.max(1, model.effectiveTopk), 1 / Math.max(1, model.effectiveTopk), 1);

      // 去重作用于整体；节点内合并只压缩跨节点部分
      const effDispatch = dispatchBytes * dedupFactor;
      const effCombine = combineBytes * dedupFactor;
      /* 域内聚合只减少「跨节点消息数」，不减少字节数：每个 token 的隐状态
       * 仍需送达目标专家所在节点。跨节点字节占比已由 transferTime 的
       * intraFrac 表达；若再乘 1/组数，超节点越大组数越少、压缩比反而越弱，
       * 会得出「超节点越大越慢」的非单调结论。 */
      const interScale = 1;

      /* Dispatch / Combine 是**逐层**发生的（每个 MoE 层各一次 AllToAll），
       * 因此基础开销按「MoE 层数 × 每次通信的固定成本」计，而不是整个 stage 一次。
       *
       * 跨超节点时是**分层 AllToAll**：先组内（Scale-Up 域）聚合，再组间（Scale-Out）
       * 交换，因此每次通信有两次集合通信的固定成本 —— 组内一次 + 组间一次，
       * 而不是把 ep 的 log 修正再乘一个经验系数（那会重复计入层级）。 */
      const moeCalls = Math.max(1, Math.round(mLayers));
      /* 跨节点固定开销按「消息数」计：域内聚合后每个远端超节点一条消息
       * （groupCount 条）；未开启聚合时每个远端 rank 一条（ep 条）。 */
      const crossFixedRanks = opt.intraNodeMerge ? groupCount : ep;
      const perCallFixed = commFixed(intraSize, false)
        + (groupCount > 1 ? commFixed(crossFixedRanks, true) : 0);
      const dispFixed = moeCalls * perCallFixed;
      const combFixed = moeCalls * perCallFixed;
      const dispXfer = transferTime(effDispatch, intraSize, ep, interScale);
      const combXfer = transferTime(effCombine, intraSize, ep, interScale);

      const dispatchRaw = dispXfer + dispFixed;
      const combineRaw = combXfer + combFixed;
      /* 计算通信并行：vLLM 的 Dispatch 与门控/共享专家重叠、Combine 与下一层
       * Attention 重叠，暴露时间按 0.55 折算（粗粒度、层间重叠）。
       *
       * MegaMoE 是**层内**融合：Dispatch、专家 GEMM（SwiGLU 进 epilogue）、
       * Combine 在同一个 kernel 里按专家波次流水，稳态下通信与张量核计算
       * 完全并发。因此一层 MoE 的耗时 = max(专家计算, 通信传输) + 融合 kernel
       * 头尾，而不是「计算 + 通信」。opTime 已包含专家计算，所以这里只把
       * 超出计算的那部分通信作为暴露时间计入 commTime。 */
      let dispatchTime, combineTime;
      let dispXferExposed = dispXfer, combXferExposed = combXfer;
      let dispFixedExposed = dispFixed, combFixedExposed = combFixed;
      let megaDebug = null;
      if (megaMoe) {
        /* 每层专家计算 = gate_up + SwiGLU + down（按该算子的循环次数摊到单层）。
         * 这些算子在 scaled 中已带 EP 负载均衡系数，与通信共用同一关键路径口径。 */
        let moeComputePerLayer = 0;
        ["moe_expert_gate_up_proj", "moe_silu_and_mul", "moe_expert_down_proj"].forEach(n => {
          scaled.forEach(o => {
            if (o.name === n) moeComputePerLayer += o.time / Math.max(1, o.repeat);
          });
        });
        const commXferPerLayer = (dispXfer + combXfer) / moeCalls;
        // 融合后每层只剩一次 kernel 的算子头尾开销（不再有两次集合通信固定成本）
        const fusedFixedPerLayer = vs.kernelFloorUs * 1e-6;
        const fusedLayerTime = Math.max(moeComputePerLayer, commXferPerLayer) + fusedFixedPerLayer;
        /* 融合内核的暴露通信 = max(0, 通信 - 计算) + kernel 头尾。
         * 再与「层间粗粒度重叠」的暴露时间取较小值：粗粒度模型用固定 0.55
         * 折算，在通信远大于计算时会把暴露压得比物理下界还低；融合模型不应
         * 比它更差，否则开启更先进的执行方式反而变慢。 */
        const coarseExposedPerLayer = (overlapComm
          ? (dispatchRaw + combineRaw) * OVERLAP_MOE
          : (dispatchRaw + combineRaw)) / moeCalls;
        const exposedPerLayer = Math.min(coarseExposedPerLayer,
          Math.max(0, fusedLayerTime - moeComputePerLayer));
        const exposedTotal = exposedPerLayer * moeCalls;
        /* 暴露时间按 Dispatch / Combine 的传输量比例分摊，便于 UI 分项展示。 */
        const xferTotal = dispXfer + combXfer;
        const dShare = xferTotal > 0 ? dispXfer / xferTotal : 0.5;
        dispatchTime = exposedTotal * dShare;
        combineTime = exposedTotal * (1 - dShare);
        dispXferExposed = dispatchTime;
        combXferExposed = combineTime;
        dispFixedExposed = 0;
        combFixedExposed = 0;
        megaDebug = {
          enabled: true, fusedKernel: true,
          computePerLayer: moeComputePerLayer,
          commPerLayer: commXferPerLayer,
          fusedLayerTime,
          exposedPerLayer,
          coarseExposedPerLayer,
          hiddenPerLayer: Math.max(0, commXferPerLayer - moeComputePerLayer),
          fixedPerLayer: fusedFixedPerLayer,
          layers: moeCalls
        };
      } else {
        dispatchTime = overlapComm ? dispatchRaw * OVERLAP_MOE : dispatchRaw;
        combineTime = overlapComm ? combineRaw * OVERLAP_MOE : combineRaw;
        dispXferExposed = overlapComm ? dispXfer * OVERLAP_MOE : dispXfer;
        combXferExposed = overlapComm ? combXfer * OVERLAP_MOE : combXfer;
        dispFixedExposed = overlapComm ? dispFixed * OVERLAP_MOE : dispFixed;
        combFixedExposed = overlapComm ? combFixed * OVERLAP_MOE : combFixed;
      }

      /* 单次通信的 payload 形状（每层一次）：
       *   Dispatch: (本地 token × top-k) 行 × hidden 维 → 发往目标专家所在 rank
       *   Combine : 专家输出 (本地 token × top-k) 行 × hidden 维 → 回传原 rank
       * 两者**形状**对称、方向相反，但 Combine 精度高一档，字节数不同。
       * Combine 在 forward 中位于专家 down_proj 之后。 */
      const payloadRows = dispatchTokens * model.effectiveTopk;
      const payloadShape = { rows: payloadRows, cols: moeExpertHidden, bytesPerElem: commBytesPerElem };
      const combinePayloadShape = { rows: payloadRows, cols: moeExpertHidden, bytesPerElem: combineElemBytes };
      const payloadText = `${fmtInt(payloadRows)} × ${fmtInt(moeExpertHidden)}`;

      comms.push({
        name: "MoE Dispatch", bytes: effDispatch, kind: "comm",
        time: dispatchTime, rawTime: dispatchRaw, overlapped: overlapComm || megaMoe,
        megaMoe: megaMoe,
        baselineBytes: dispatchBytes,
        calls: moeCalls, perCallBytes: effDispatch / moeCalls,
        transferTime: dispXferExposed,
        fixedTime: dispFixedExposed,
        groupSize: intraSize, ranks: ep, groups: groupCount,
        // 在 MoE 前向中的位置：gate_topk 之后、专家计算之前
        position: "gate_topk → [Dispatch] → experts",
        payloadShape,
        payloadText,
        expertsPerCall: Math.min(model.nRouted, ep),
        dedupFactor
      });
      comms.push({
        name: "MoE Combine", bytes: effCombine, kind: "comm",
        time: combineTime, rawTime: combineRaw, overlapped: overlapComm || megaMoe,
        megaMoe: megaMoe,
        baselineBytes: combineBytes,
        calls: moeCalls, perCallBytes: effCombine / moeCalls,
        transferTime: combXferExposed,
        fixedTime: combFixedExposed,
        groupSize: intraSize, ranks: ep, groups: groupCount,
        // 在 MoE 前向中的位置：专家 down_proj 之后、共享专家/残差之前
        position: "experts → [Combine] → shared_expert / residual",
        payloadShape: combinePayloadShape,
        payloadText,
        expertsPerCall: Math.min(model.nRouted, ep),
        dedupFactor
      });

      // 记录优化收益供 UI 展示
      commDebug = {
        baselineBytes: baselineDispatch * 2,
        optimizedBytes: effDispatch + effCombine,
        precisionScale: opt.precisionScale,
        dispatchBytesPerElem: commBytesPerElem,
        combineBytesPerElem: combineElemBytes,
        dedupFactor,
        intraNodeMerge: opt.intraNodeMerge,
        intraSize,
        interRanks,
        groupCount,
        interScale,
        dedupFactor,
        megaMoe: megaDebug
      };
    }
    if (pp > 1) {
      // PP 每层边界一次 P2P（send + recv），基础开销按边界数计
      const perSend = tokens * model.hidden * actBytes;
      const bytes = perSend * 2 * (pp - 1) / pp;
      const calls = Math.max(1, (pp - 1));
      const xfer = bytes / scaleUp;
      const fixed = calls * commFixed(2, rp.cards > superSize);
      const raw = xfer + fixed;
      comms.push({
        name: "PP P2P", bytes, kind: "comm",
        time: raw, rawTime: raw,
        calls, transferTime: xfer, fixedTime: fixed,
        groupSize: 2, ranks: 2,
        payloadShape: { rows: tokens, cols: model.hidden, bytesPerElem: actBytes },
        payloadText: `${fmtInt(tokens)} × ${fmtInt(model.hidden)}`,
        position: "stage 边界 → [P2P send/recv] → 下一 stage"
      });
    }

    const commTime = comms.reduce((s, c) => s + c.time, 0);
    const commTransferTime = comms.reduce((s, c) => s + (c.transferTime || 0), 0);
    const commFixedTime = comms.reduce((s, c) => s + (c.fixedTime || 0), 0);

    // 图模式：CUDA Graph / ACL Graph 将整图 replay，消除 host 侧逐 kernel launch
    // （逐 kernel 的 device 侧驻留已在算子级计入，这里只保留 step 级调度/同步）
    const stepOverhead = graphMode ? 0.00002 : 0.00005;

    /* ---- Engram 条件记忆（Host DDR offload） ----
     * Engram 是 n-gram 查表，不是矩阵乘：每个 token 在每层做 lookups 次查表，
     * 每次返回 heads×dim 的向量。表常驻 Host DDR，查表数据经 PCIe/H2D 搬到设备。
     * 耗时 = max(DDR 读, PCIe 传输) × 暴露比例 + 每次查表的固定延迟。
     * 作为合成算子插入 embedding 之后，使算子明细/流图/时间线与端到端口径一致。 */
    let engramTime = 0;
    if (model.engram) {
      const e = model.engram;
      /* 只统计本阶段实际执行的 Engram 模块：
       *   - Prefill 按 prefill_layers 截断（如 V4.1 的 L1/L14 都在 encoder 20 层内）；
       *   - 模块按 PP stage 平均分摊，buildOps 只建一个 stage，端到端再乘 pp。 */
      const engramLayers = e.layerList && e.layerList.length
        ? e.layerList.filter(x => x <= effectiveLayers).length
        : e.layers;
      const engramLayersPerStage = engramLayers / Math.max(1, pp);
      /* 每层内部把所有 token 的 lookups 融合成 1 个 kernel：
       *   - 循环次数 = 本 stage 的 Engram 层数（与其它逐层算子一致）；
       *   - 每层只产生 1 次 launch，固定开销按「层」而不是按「token×lookup」累计。 */
      const lookupsPerLayer = at * e.lookups;
      const lookups = lookupsPerLayer * engramLayersPerStage;
      if (lookups > 0) {
        const vecBytes = e.heads * e.dim * e.bytes;
        const perLayerBytes = lookupsPerLayer * vecBytes;
        const eBytes = perLayerBytes * engramLayersPerStage;
        const ddrBw = hostDdrBw * 1e9;
        const h2dBw = Math.max(1, num(chip.h2d, 32)) * 1e9;
        const tDdr = eBytes / ddrBw;
        const tPcie = eBytes / h2dBw;
        const raw = Math.max(tDdr, tPcie);
        // 层内融合后每层 1 个 kernel，固定开销按芯片算子头尾开销
        const perLayerFixed = Math.max(vs.kernelFloorUs, vs.launchUs) * 1e-6;
        const eFixed = perLayerFixed * engramLayersPerStage;
        engramTime = raw * engramOverlap + eFixed;
        const eOp = {
          name: "engram_lookup", kind: "memory", engine: "hbm", meta: { engram: true },
          repeat: engramLayersPerStage, groupLabel: "",
          fused: true, fusedFrom: ["engram_lookup"],
          launches: 1,
          flops: 0, bytes: eBytes,
          tCompute: 0, tVector: 0, tMem: raw,
          time: engramTime,
          bottleneck: eFixed > raw * engramOverlap ? "overhead" : "memory",
          tBody: raw * engramOverlap, tFixed: eFixed, tLaunch: eFixed,
          shapeEff: 1, memShape: 1, opPeak: peak, opBw: eBytes / Math.max(1e-12, raw),
          l2Fit: 0, l2Bytes: 0, tileCount: 0, tMemHbm: raw, tMemL2: 0,
          shape: { m: at, n: e.dim, rowBytes: e.dim * e.bytes },
          shapeText: `${engramLayers} 层 × ${e.lookups} lookup（层内融合）× ${e.heads}×${e.dim}`,
          shapeRows: [
            ["Engram 层", e.layerList && e.layerList.length
              ? e.layerList.filter(x => x <= effectiveLayers).map(x => "L" + x).join(", ")
              : `${engramLayers} 层`],
            ["循环次数", `${engramLayersPerStage} 层（每层 1 个融合 kernel）`],
            ["每层查表", `${e.lookups} 次 lookup × ${fmtInt(at)} token（层内融合为 1 个 kernel）`],
            ["单次向量", `${e.heads} 头 × ${e.dim} 维 × ${e.bytes}B = ${fmtInt(vecBytes)} B`],
            ["查表总量", `${fmtInt(lookups)} 次 · ${(eBytes / 1e6).toFixed(2)} MB`],
            ["PP 分摊", `本 stage ${engramLayersPerStage.toFixed(2)} 个模块（共 ${pp} stage）`],
            ["Host DDR", `${hostDdrBw} GB/s → ${(tDdr * 1000).toFixed(3)} ms`],
            ["PCIe/H2D", `${num(chip.h2d, 32)} GB/s → ${(tPcie * 1000).toFixed(3)} ms`],
            ["暴露比例", `${(engramOverlap * 100).toFixed(0)}%（与前面层计算重叠）`],
            ["固定延迟", `${(eFixed * 1000).toFixed(3)} ms（${engramLayersPerStage} 层 × ${(perLayerFixed * 1e6).toFixed(1)}us）`],
            ["表大小", e.tableGB > 0 ? `${e.tableGB} GB（Host DDR 常驻）` : "—"]
          ],
          perRepeatFlops: 0, perRepeatBytes: perLayerBytes,
          utilCompute: 0,
          utilMem: engramTime > 0 ? eBytes / engramTime / Math.max(1, rawBw) : 0,
          ai: 0, achieved: 0
        };
        const embIdx = scaled.findIndex(o => o.name === "embedding");
        if (embIdx >= 0) scaled.splice(embIdx + 1, 0, eOp);
        else scaled.unshift(eOp);
      }
    }

    /* ---- 目标模型基准耗时（合成草稿模型 / 采样的基准） ---- */
    const targetOpTime = scaled.reduce((s, o) => s + o.time, 0);
    const targetFlops = scaled.reduce((s, o) => s + o.flops, 0);
    const targetBytes = scaled.reduce((s, o) => s + o.bytes, 0);
    const targetTime = targetOpTime + commTime + stepOverhead;

    /* ---- 草稿模型 & 采样（仅 decode） ----
     * 这两段不属于目标模型的逐层算子，但真实占用每个 decode 步的时间。
     * 作为合成算子加入 stage.ops，使算子明细、算子流图与时间线都能看到，
     * 且 stage.time 与端到端 decode 步时延保持同一口径。 */
    let draftTime = 0, sampleTime = 0, schedTime = 0, tokenizerTime = 0;
    if (!isPrefill) {
      const localBatch = Math.max(1, batch / Math.max(1, attnDp));

      /* 草稿模型：k 步自回归草稿（MTP / EAGLE 每步一次前向）。
       * 草稿模型算力占比 draftRatio，FLOPs / Bytes / 耗时按同一比例折算。 */
      if (specK > 0) {
        const treeWidth = Math.max(1, Math.round(num(so.specTreeWidth, 1)));
        draftTime = specK * treeWidth * draftRatio * targetTime;
        const dFlops = specK * treeWidth * draftRatio * targetFlops;
        const dBytes = specK * treeWidth * draftRatio * targetBytes;
        // 按目标模型的实际达成率拆分算力/访存时间，瓶颈判定与利用率一致
        const dComp = dFlops / Math.max(1, rawPeak);
        const dMem = dBytes / Math.max(1, rawBw);
        const dDom = Math.max(dComp, dMem, 1e-12);
        // 草稿模型先于目标模型校验前向执行，放在算子序列最前
        scaled.unshift({
          name: "draft_model", kind: "linear", engine: "cube", meta: {},
          repeat: 1, groupLabel: "", fused: false, fusedFrom: null,
          launches: specK,
          flops: dFlops, bytes: dBytes,
          tCompute: draftTime * dComp / dDom,
          tVector: 0,
          tMem: draftTime * dMem / dDom,
          time: draftTime,
          bottleneck: dMem > dComp * 1.15 ? "memory" : "compute",
          tBody: draftTime, tFixed: 0, tLaunch: 0,
          shapeEff: 1, memShape: 1, opPeak: peak, opBw: bw, l2Fit: 0,
          l2Bytes: 0, tileCount: 0, tMemHbm: draftTime, tMemL2: 0,
          shape: null,
          shapeText: `k=${specK}${treeWidth > 1 ? ` × 树宽 ${treeWidth}` : ""} × 目标模型 ${(draftRatio * 100).toFixed(1)}%`,
          shapeRows: [
            ["草稿步数", `${specK} 步（每步一次前向）`],
            ["树宽", `${treeWidth}（每深度并行候选数）`],
            ["算力占比", `${(draftRatio * 100).toFixed(2)}% × 目标模型 decode 前向`],
            ["折算 FLOPs", fmt(dFlops, 1)],
            ["折算访存", `${(dBytes / 1e6).toFixed(1)} MB`],
            ["说明", "草稿模型（MTP / EAGLE head / 小模型）按目标模型规模比例折算"]
          ],
          perRepeatFlops: dFlops, perRepeatBytes: dBytes,
          utilCompute: draftTime > 0 ? dFlops / draftTime / Math.max(1, rawPeak) : 0,
          utilMem: draftTime > 0 ? dBytes / draftTime / Math.max(1, rawBw) : 0,
          ai: dBytes > 0 ? dFlops / dBytes : 0,
          achieved: draftTime > 0 ? dFlops / draftTime : 0
        });
      }

      /* 采样：对齐 vLLM V1 Sampler 的完整流水线。
       * 每个 decode 步对 vocab 维 logits 依次执行：
       *   Repetition Penalty → Temperature → Softmax → Top-K → Top-P → 多项式采样。
       * 投机下采样次数 = k 次草稿 + (k+1) 个校验位置 = 2k+1；无投机 = 1 次。
       * Top-K / Top-P 采用 vLLM 的 pivot-based 选择（O(V)，不是全排序）。 */
      const samplePasses = specK > 0 ? 2 * specK + 1 : 1;
      const sampleElems = localBatch * model.vocab * samplePasses;
      const sampleBytes = sampleElems * ab * 2;   // logits 读 + 写（Top-K/P 原地过滤）
      /* 每元素 FLOPs：temperature 1 + softmax 3 + top-k 选择 2 + top-p 前缀 2 + 多项式 2 */
      const perElemFlops = 10;
      const elemFlops = sampleElems * perElemFlops;
      /* Repetition Penalty 只遍历已生成 token（vLLM output_token_ids），
       * 不扫全词表；按平均已生成长度 outputLen/2 计。 */
      const repHist = Math.max(1, wl.outputLen / 2);
      const repFlops = localBatch * repHist * samplePasses * 2;
      const sampleFlops = elemFlops + repFlops;
      const sVec = sampleFlops / Math.max(1, vpeak);
      const sMem = sampleBytes / Math.max(1, bw);
      const sBody = Math.max(sVec, sMem);
      const sFixed = samplePasses * Math.max(vs.kernelFloorUs, vs.launchUs) * 1e-6;
      sampleTime = sBody + sFixed;
      scaled.push({
        name: "sampling", kind: "elementwise", engine: "vector", meta: {},
        repeat: 1, groupLabel: "", fused: false, fusedFrom: null,
        launches: samplePasses,
        flops: sampleFlops, bytes: sampleBytes,
        tCompute: 0, tVector: sVec, tMem: sMem,
        time: sampleTime,
        bottleneck: sFixed > sBody ? "overhead" : (sVec > sMem * 1.15 ? "compute" : "memory"),
        tBody: sBody, tFixed: sFixed, tLaunch: sFixed,
        shapeEff: 1, memShape: 1, opPeak: peak, opVecPeak: vpeak, opRawVecPeak: rawVecPeak,
        opBw: bw, l2Fit: 0,
        l2Bytes: 0, tileCount: 0, tMemHbm: sBody, tMemL2: 0,
        shape: { elems: sampleElems },
        shapeText: `${samplePasses} × ${fmtInt(localBatch)}×${fmtInt(model.vocab)} logits`,
        shapeRows: [
          ["采样次数", `${samplePasses} 次（草稿 ${specK} + 校验 ${specK + 1} 位置）`],
          ["单次规模", `${fmtInt(localBatch)} 请求 × ${fmtInt(model.vocab)} vocab`],
          ["总元素数", fmtInt(sampleElems)],
          ["Temperature", `${fmtInt(sampleElems)} FLOP（1/元素）`],
          ["Softmax", `${fmtInt(sampleElems * 3)} FLOP（3/元素）`],
          ["Top-K", `${fmtInt(sampleElems * 2)} FLOP（pivot 选择，2/元素）`],
          ["Top-P", `${fmtInt(sampleElems * 2)} FLOP（前缀和 + 截断，2/元素）`],
          ["多项式采样", `${fmtInt(sampleElems * 2)} FLOP（2/元素）`],
          ["Repetition Penalty", `${fmtInt(repFlops)} FLOP（${fmtInt(localBatch)} 请求 × 平均 ${fmtInt(repHist)} 已生成 token）`],
          ["Vector 时间", (sVec * 1e6).toFixed(2) + " us（合计 10 FLOP/元素 + penalty）"],
          ["logits 访存", `${(sampleBytes / 1e6).toFixed(2)} MB（读 + 写）`],
          ["基础开销", (sFixed * 1e6).toFixed(2) + " us（每次采样 ≥1us）"]
        ],
        perRepeatFlops: sampleFlops, perRepeatBytes: sampleBytes,
        utilCompute: sampleTime > 0 ? sampleFlops / sampleTime / Math.max(1, rawVecPeak) : 0,
        utilMem: sampleTime > 0 ? sampleBytes / sampleTime / Math.max(1, rawBw) : 0,
        ai: sampleBytes > 0 ? sampleFlops / sampleBytes : 0,
        achieved: sampleTime > 0 ? sampleFlops / sampleTime : 0
      });

      /* ---- Host CPU Batch Scheduler（vLLM / vLLM-Ascend） ----
       * 每个 ITL 在 Host CPU 上执行：请求状态更新、停止条件检查、KV block 分配、
       * 输入准备（block table / slot mapping / 采样元数据）。每个 DP 副本独立调度，
       * 按单副本 batch 计；PP 不重复调度（只在 step 级发生一次）。
       * 作为合成算子放在 decode 序列最前，使算子明细/流图/时间线可见，
       * 并计入 stage.time。 */
      const schedBatch = Math.max(1, batch / Math.max(1, attnDp));
      const schedTokens = specK > 0 ? specK + 1 : 1;
      const vsSched = VENDOR_SPEC[chip.vendor] || VENDOR_SPEC.NVIDIA;
      const schedBaseUs = num(chip.schedBaseUs, vsSched.schedBaseUs);
      const schedPerReqUs = num(chip.schedPerReqUs, vsSched.schedPerReqUs);
      const schedPerTokenUs = num(chip.schedPerTokenUs, vsSched.schedPerTokenUs);
      const schedUs = schedBaseUs
        + schedPerReqUs * schedBatch
        + schedPerTokenUs * schedBatch * schedTokens;
      /* SGLang zero-overhead scheduler / vLLM V1 async scheduling：
       * Host 调度可与上一 step 的 GPU 执行重叠，只有暴露部分计入步时延。 */
      const schedOverlap = clamp(num(so.schedOverlap, 0.8), 0, 1);
      schedTime = schedUs * 1e-6 * (1 - schedOverlap);
      scaled.unshift({
        name: "host_scheduler", kind: "cpu", engine: "cpu", meta: { scheduler: true },
        repeat: 1, groupLabel: "", fused: false, fusedFrom: null, launches: 1,
        flops: 0, bytes: 0, tCompute: 0, tVector: 0, tMem: 0,
        time: schedTime,
        bottleneck: "overhead",
        tBody: 0, tFixed: schedTime, tLaunch: schedTime,
        shapeEff: 1, memShape: 1, opPeak: peak, opBw: 0,
        l2Fit: 0, l2Bytes: 0, tileCount: 0, tMemHbm: 0, tMemL2: 0,
        shape: null, shapeText: "Host CPU 调度",
        shapeRows: [
          ["调度粒度", "每个 ITL 一次（不随 PP 重复）"],
          ["单副本 Batch", `${schedBatch} 请求`],
          ["每步 token", `${schedTokens}（投机 k+1）`],
          ["基础开销", `${schedBaseUs} us`],
          ["每请求", `${schedPerReqUs} us × ${schedBatch} = ${(schedPerReqUs * schedBatch).toFixed(1)} us`],
          ["每 token", `${schedPerTokenUs} us × ${schedBatch} × ${schedTokens} = ${(schedPerTokenUs * schedBatch * schedTokens).toFixed(1)} us`],
          ["原始耗时", `${(schedUs * 1e-3).toFixed(4)} ms`],
          ["重叠比例", `${(schedOverlap * 100).toFixed(0)}%（与上一 step GPU 执行重叠）`],
          ["暴露耗时", `${(schedTime * 1000).toFixed(4)} ms`],
          ["说明", "vLLM V1 / vLLM-Ascend / SGLang：请求调度 + KV block 分配 + 输入准备"]
        ],
        perRepeatFlops: 0, perRepeatBytes: 0,
        utilCompute: 0, utilMem: 0, ai: 0, achieved: 0,
        schedBatch, schedTokens, schedBaseUs, schedPerReqUs, schedPerTokenUs, schedOverlap
      });
    }

    /* ---- Host CPU Tokenizer（Fastokens 基线） ----
     * 请求进入调度器前，在 CPU 上把原始文本编码成 token。该阶段位于 Prefill 之前，
     * 串行计入 Prefill 与 TTFT；Prefix Cache 命中率再高也无法消除这部分开销，
     * 因此高命中率场景下 tokenizer 可能成为 TTFT 的主导项。
     * 吞吐按聚合带宽计（默认 120 MB/s ≈ 4 核 × 30 MB/s），batch 内请求按总字节串行折算。 */
    let tokenizerDebug = null;
    if (isPrefill && so.tokenizerOn) {
      const tokBw = Math.max(1, num(so.tokenizerBw, 120));      // MB/s（聚合）
      /* 图片 token 由视觉塔产生，不经过文本 tokenizer。 */
      const textTokens = Math.max(1, num(wl.textPromptLen, wl.promptLen));
      const reqBytes = textTokens * TOKENIZER_BYTES_PER_TOKEN;
      const reqTime = reqBytes / (tokBw * 1e6) + TOKENIZER_FIXED_US * 1e-6;
      tokenizerTime = reqTime * batch;
      tokenizerDebug = {
        batch, promptLen: textTokens, bwMBps: tokBw,
        reqBytes, reqTime, bytesPerToken: TOKENIZER_BYTES_PER_TOKEN
      };
      scaled.unshift({
        name: "host_tokenizer", kind: "cpu", engine: "cpu", meta: { tokenizer: true },
        repeat: 1, groupLabel: "", fused: false, fusedFrom: null, launches: 1,
        flops: 0, bytes: reqBytes * batch, tCompute: 0, tVector: 0, tMem: 0,
        time: tokenizerTime,
        bottleneck: "overhead",
        tBody: 0, tFixed: tokenizerTime, tLaunch: tokenizerTime,
        shapeEff: 1, memShape: 1, opPeak: peak, opBw: 0,
        l2Fit: 0, l2Bytes: 0, tileCount: 0, tMemHbm: 0, tMemL2: 0,
        shape: null,
        shapeText: `Host CPU Tokenizer · ${fmtInt(batch)} × ${fmtInt(textTokens)} token`,
        shapeRows: [
          ["执行单元", "Host CPU（Fastokens / Rust BPE）"],
          ["请求数", `${fmtInt(batch)}`],
          ["每请求 token", fmtInt(textTokens)],
          ["字节折算", `${TOKENIZER_BYTES_PER_TOKEN} B/token → ${(reqBytes / 1e6).toFixed(2)} MB/请求`],
          ["聚合吞吐", `${tokBw} MB/s（约 ${Math.max(1, Math.round(tokBw / 30))} 核 × 30 MB/s）`],
          ["每请求耗时", `${(reqTime * 1000).toFixed(3)} ms（含 ${TOKENIZER_FIXED_US} us 固定开销）`],
          ["Batch 总耗时", `${(tokenizerTime * 1000).toFixed(3)} ms`],
          ["重叠口径", "TTFT 串行计入；Prefill 吞吐按 CPU/GPU 异构并行，不计入 tokenizer 时间"]
        ],
        perRepeatFlops: 0, perRepeatBytes: reqBytes * batch,
        utilCompute: 0, utilMem: 0, ai: 0, achieved: 0,
        tokenizerBatch: batch, tokenizerBw: tokBw, tokenizerReqMs: reqTime * 1000
      });
    }

    const opTime = scaled.reduce((s, o) => s + o.time, 0);
    const totalFlops = scaled.reduce((s, o) => s + o.flops, 0);
    const totalBytes = scaled.reduce((s, o) => s + o.bytes, 0);

    /* ---- 全模型 MFU / MBU 与物理合理性检查 ----
     * 逐算子的 utilCompute 恒等于 shapeEff×computeEff（time = max(tCompute,tMem)
     * 的推论），是模型的**输入**而非独立校验。真正独立的检查是把整步的
     * ΣFLOPs / ΣBytes 除以步时，再与业界可达区间对照。
     *
     * 关键：阈值必须相对**模型自己烘焙进去的效率上限**（computeEff / memEff），
     * 而不是绝对常数。否则一个全部 memory-bound 的 decode 步必然落在
     * MBU ≈ memEff（因为每条访存腿的带宽已被 memEff 打折），用 0.72 这种
     * 低于 memEff(0.85) 的绝对阈值去告警，会对「行为与模型完全一致」的
     * 正常结果误报（实测 41/42 模型全部误报）。 */
    const stageTimeNow = opTime + commTime + stepOverhead;
    const mfuRaw = stageTimeNow > 0 ? totalFlops / stageTimeNow / Math.max(1, rawPeak) : 0;
    const mbuRaw = stageTimeNow > 0 ? totalBytes / stageTimeNow / Math.max(1, rawBw) : 0;
    /* 模型自认的效率上限（含全局 efficiency 折减后的「有效峰值」占比） */
    const mfuCeil = rooflineMode === "theoretical"
      ? ROOFLINE_THEORY.issueCube : num(chip.computeEff, 0.7);
    const mbuCeil = rooflineMode === "theoretical"
      ? ROOFLINE_THEORY.protocolRead : num(chip.memEff, 0.8);
    /* GPU-only 口径：剔除 Host CPU 算子（Tokenizer / Scheduler）。它们与 GPU
     * 计算可重叠，混入分母会压低 Prefill MFU；CPU 字节也不属于 HBM 流量。 */
    let gpuTime = 0, gpuFlops = 0, gpuBytes = 0;
    scaled.forEach(o => {
      if (o.engine === "cpu") return;
      gpuTime += o.time; gpuFlops += o.flops; gpuBytes += o.bytes;
    });
    gpuTime += commTime + stepOverhead;
    const gpuMfu = gpuTime > 0 ? gpuFlops / gpuTime / Math.max(1, rawPeak) : 0;
    const gpuMbu = gpuTime > 0 ? gpuBytes / gpuTime / Math.max(1, rawBw) : 0;
    const mfuMbu = {
      mfu: mfuRaw, mbu: mbuRaw,
      gpuMfu, gpuMbu, gpuTime,
      mfuCeil, mbuCeil,
      /* 越界判据：超过「模型自认上限」说明总账对不上（例如固定开销被漏计、
       * 通信被过度折扣）。低于业界下限只作提示，不算账目错误。 */
      mfuHigh: mfuRaw > mfuCeil * 1.02,
      mbuHigh: mbuRaw > mbuCeil * 1.02,
      mfuLow: isPrefill && mfuRaw > 0 && mfuRaw < 0.40,
      bands: isPrefill
        ? { mfu: [0.40, mfuCeil], mbu: [0, 1] }
        : { mfu: [0.01, mfuCeil], mbu: [0.30, mbuCeil] }
    };
    /* warn 只表示「账目自相矛盾」，低利用率属于模型输入，不告警。 */
    mfuMbu.warn = mfuMbu.mfuHigh || mfuMbu.mbuHigh;

    const engineTime = { cube: 0, vector: 0, hbm: 0, cpu: 0 };
    scaled.forEach(o => { engineTime[o.engine] = (engineTime[o.engine] || 0) + o.time; });

    const overheadTime = scaled.reduce((s, o) => s + o.tFixed, 0);
    /* 视觉编码器在首个 stage 执行一次，不随 PP stage 重复。 */
    const visionTime = scaled.filter(o => o.meta && o.meta.vision)
      .reduce((s, o) => s + o.time, 0);
    /* Embedding（首 stage）与 LM Head（尾 stage）是 PP 的「边界算子」：
     * 单请求串行穿过全部 stage 时各计一次，吞吐口径也只加一次。
     * buildOps 把它们并入单 stage 时间，estimate 需在 ×pp 之前剥离、之后加回。 */
    const edgeTime = scaled.filter(o => o.name === "embedding" || o.name === "lm_head")
      .reduce((s, o) => s + o.time, 0);

    return {
      phase, tokens, seq, seqRaw, ops: scaled, comms, commDebug,
      edgeTime,
      opTime, commTime, commTransferTime, commFixedTime,
      time: opTime + commTime + stepOverhead,
      graphMode, fuseOps, overlapComm, megaMoe,
      // 用于时间线按层展开：该 stage 的层数与其中 MoE 层数
      layerCount: stageLayers,
      moeLayerCount: Math.max(0, Math.round(stageLayers * (model.moeLayers / Math.max(1, model.layers)))),
      fusedCount: scaled.filter(o => o.fused).length,
      launchCount: scaled.reduce((s, o) => s + (o.launches || 0) * (o.repeat || 1), 0),
      totalFlops, totalBytes, mfuMbu,
      draftTime, sampleTime, engramTime, schedTime, tokenizerTime, tokenizerDebug,
      visionTime, overheadTime,
      computeBoundTime: scaled.filter(o => o.bottleneck === "compute").reduce((s, o) => s + o.time, 0),
      memBoundTime: scaled.filter(o => o.bottleneck === "memory").reduce((s, o) => s + o.time, 0),
      overheadBoundTime: scaled.filter(o => o.bottleneck === "overhead").reduce((s, o) => s + o.time, 0),
      balancedTime: scaled.filter(o => o.bottleneck === "balanced").reduce((s, o) => s + o.time, 0),
      engineTime,
      /* 理论模式的「有效算力/有效带宽」用协议/ISA 上限，而不是标定值。 */
      peak: rooflineMode === "theoretical"
        ? chipPeak(chip, precKey) * 1e12 * ROOFLINE_THEORY.issueCube : peak,
      vpeak: rooflineMode === "theoretical"
        ? num(chip.vector, num(chip.bf16) / 16) * 1e12 * ROOFLINE_THEORY.issueVector : vpeak,
      bw: rooflineMode === "theoretical"
        ? num(chip.bw) * 1e9 * ROOFLINE_THEORY.protocolRead : bw
    };
  }

  /* ---------------- Profiling 时间线 ----------------
   * 按 vLLM modeling 文件的 forward 顺序生成多轨时间线：
   *
   *   DecoderLayer.forward（每层）：
   *     input_layernorm → self_attn(qkv_proj → attention → o_proj)
   *     → post_attention_layernorm → mlp / moe → (residual)
   *
   * 轨道：
   *   CPU        调度 / kernel launch（图模式下压缩为整图 replay）
   *   NPU-Cube   矩阵算子
   *   NPU-Vector 向量算子（norm / silu_and_mul）
   *   NPU-HBM    纯访存（embedding / lm_head 权重读）
   *   Comm       集合通信（TP AllReduce / MoE Dispatch / Combine / PP P2P）
   *
   * 优化项体现：
   *   - 融合算子：名称带 `fusedFrom`，并在 tooltip 标注
   *   - 计算通信并行：重叠部分绘制在 Comm 轨，标 `overlap`，同时 CPU/NPU 轨不阻塞
   *   - 图模式：CPU 轨只保留一次 graph replay
   */
  function buildTimeline(stage, opts) {
    const o = opts || {};
    const launchOverhead = num(o.launchOverheadMs, 0.006) / 1000; // 每次 kernel launch 6us
    const graphMode = stage.graphMode !== false;
    /* 时间线口径：
     *   serial（默认）—— 通信只画暴露时间，总长恒等于 KPI；
     *   event —— 通信画完整原始耗时（可延伸进后续计算），但时间轴仍按暴露时间
     *            推进，因此总长不变，仅用于观察「通信实际覆盖了哪些计算」。 */
    const timelineMode = o.timelineMode === "event" ? "event" : "serial";
    const events = [];
    let npuT = 0;
    let cpuT = 0;

    const trackOf = eng => eng === "vector" ? "NPU-Vector" : eng === "hbm" ? "NPU-HBM" : "NPU-Cube";

    // CPU 轨：图模式一次 replay，否则逐算子 launch
    if (graphMode) {
      events.push({
        track: "CPU", name: "graph_replay", start: 0,
        dur: Math.max(launchOverhead, 0.00005), kind: "launch", graph: true
      });
      cpuT = Math.max(launchOverhead, 0.00005);
    }

    /* ---- 通信按层摊分 ----
     * vLLM 中集合通信是逐层发生的，而不是整模型末尾一次：
     *   MoE Dispatch/Combine  → 每个 MoE 层各一次
     *   TP AllReduce          → 每层 2 次（attn 后、mlp 后）
     */
    const layerCount = Math.max(1, stage.layerCount || 1);
    const moeLayerCount = Math.max(0, stage.moeLayerCount || 0);
    const commByName = {};
    stage.comms.forEach(c => { commByName[c.name] = c; });

    const dispComm = commByName["MoE Dispatch"];
    const combComm = commByName["MoE Combine"];
    const arComm = commByName["TP AllReduce"];
    const pcpComm = commByName["PCP KV AllGather"];
    const dcpComm = commByName["DCP Partial Merge"];
    const ppComm = commByName["PP P2P"];

    const dispPerLayer = dispComm && moeLayerCount > 0 ? dispComm.time / moeLayerCount : 0;
    const combPerLayer = combComm && moeLayerCount > 0 ? combComm.time / moeLayerCount : 0;
    const arPerCall = arComm ? arComm.time / Math.max(1, arComm.calls || 1) : 0;
    const pcpPerLayer = pcpComm ? pcpComm.time / layerCount : 0;
    const dcpPerLayer = dcpComm ? dcpComm.time / layerCount : 0;

    /* 通信段绘制规则：
     * 引擎中的 commTime 已按 overlap 系数折算为「暴露时间」，因此时间线
     * 仍按串行推进，保证 时间线总长 == stage.time == KPI。
     * 重叠的通信以虚线 + 低透明度标注，tooltip 给出原始耗时。 */
    const pushComm = (c, name, dur, overlap) => {
      if (!c || dur <= 0) return;
      const scale = dur / Math.max(1e-12, c.time);
      const rawDur = c.rawTime != null ? c.rawTime * scale : null;
      /* event 模式下，已标注可重叠的通信按完整耗时绘制，视觉上覆盖后续计算；
       * 时间轴仍只推进暴露时间，保证总长 == stage.time。 */
      const drawDur = (timelineMode === "event" && overlap && rawDur != null)
        ? Math.max(dur, rawDur) : dur;
      events.push({
        track: "Comm", name, start: npuT, dur: drawDur,
        exposedDur: dur,
        kind: "comm", bytes: c.bytes * scale,
        overlap: !!overlap || drawDur > dur,
        rawDur: rawDur != null ? rawDur : undefined,
        transferDur: c.transferTime != null ? c.transferTime * scale : undefined,
        fixedDur: c.fixedTime != null ? c.fixedTime * scale : undefined,
        // 该段是「逐层一次」的通信：标注单次耗时，便于按层理解
        perCall: c.calls ? dur / c.calls : undefined,
        calls: c.calls,
        commRef: c
      });
      npuT += dur;
    };

    /* ---- 按层展开算子 ----
     * 算子按层类型分组聚合成单条（repeat = 该组层数），时间线需要还原成
     * 逐层交错序列：LN → attn → LN → gate_topk → Dispatch → experts → Combine。
     */
    const ops = stage.ops;
    let i = 0;
    while (i < ops.length) {
      // 按「层分组标签 + 循环次数」切分连续算子段（同一层分组内的算子）
      const key = (ops[i].groupLabel || "") + "|" + (ops[i].repeat || 1);
      let j = i;
      while (j < ops.length
             && ((ops[j].groupLabel || "") + "|" + (ops[j].repeat || 1)) === key) j++;
      const run = ops.slice(i, j);
      const rep = ops[i].repeat || 1;

      // 该 run 是否为 MoE 层（含 moe_ 前缀算子）
      const isMoeRun = run.some(x => /^moe_/.test(x.name));
      /* 共享专家是 TP 切分的 dense MLP，只有它才需要在 MoE 后做 TP AllReduce；
       * 纯路由专家按 EP 切分、输出完整 hidden，不需要。 */
      const hasSharedRun = run.some(x => /^shared_expert_/.test(x.name));
      const needMlpAR = !isMoeRun || hasSharedRun;
      /* LatentMoE：Dispatch 在 hidden→latent 下投影之后，而不是 gate_topk 之后。 */
      const hasLatentDown = run.some(x => /^routed_expert_down_proj/.test(x.name));
      /* 本层最后一个 down_proj：Combine / TP AllReduce(mlp) 都插在它之后。
       * 有共享专家时是 shared_expert_down_proj；否则是路由专家或 dense mlp。 */
      const lastDownIdx = run.reduce((acc, x, xi) =>
        /down_proj$/.test(x.name) ? xi : acc, -1);

      for (let layer = 0; layer < rep; layer++) {
        run.forEach((op, opIdx) => {
          const perLayerTime = op.time / rep;

          /* PCP：Attention 前对 KV 做 AllGather（结构图放在 Q/K/V 侧输入阶段）。 */
          if (op.kind === "attention" && pcpPerLayer > 0) {
            pushComm(pcpComm, "PCP KV AllGather", pcpPerLayer, pcpComm.overlapped);
          }

          /* Host CPU 调度：只占 CPU 轨，NPU 等待（串行 bubble）。
           * 不生成 NPU 事件，但推进 npuT，使时间线总长与阶段耗时一致。 */
          if (op.engine === "cpu") {
            events.push({
              track: "CPU", name: op.name, start: cpuT, dur: perLayerTime,
              kind: "cpu", group: op.groupLabel || ""
            });
            cpuT += perLayerTime;
            npuT += perLayerTime;
            return;
          }

          if (!graphMode) {
            events.push({
              track: "CPU", name: op.name, start: cpuT,
              dur: (op.launches || 1) * launchOverhead, kind: "launch",
              group: op.groupLabel || ""
            });
            cpuT += (op.launches || 1) * launchOverhead;
          }

          events.push({
            track: trackOf(op.engine), name: op.name, start: npuT, dur: perLayerTime,
            kind: op.engine, group: op.groupLabel || "",
            flops: op.flops / rep, bytes: op.bytes / rep,
            fused: op.fused, fusedFrom: op.fusedFrom
          });
          npuT += perLayerTime;

          /* ---- 按结构图的 forward 位置插入通信 ---- */
          // DCP：Attention 后、o_proj 前合并各 rank 的 partial output/LSE
          if (op.kind === "attention" && dcpPerLayer > 0) {
            pushComm(dcpComm, "DCP Partial Merge", dcpPerLayer, dcpComm.overlapped);
          }
          // Dispatch：Latent 下投影（若有）或 gate_topk 之后、专家计算之前
          if (isMoeRun && dispPerLayer > 0
              && (hasLatentDown
                ? /^routed_expert_down_proj/.test(op.name)
                : /^moe_gate_topk/.test(op.name))) {
            pushComm(dispComm, "MoE Dispatch", dispPerLayer, dispComm.overlapped);
          }
          // Combine → TP AllReduce（mlp）：本层最后一个 down_proj 之后
          if (opIdx === lastDownIdx) {
            if (isMoeRun && combPerLayer > 0) {
              pushComm(combComm, "MoE Combine", combPerLayer, combComm.overlapped);
            }
            if (arPerCall > 0 && needMlpAR) {
              pushComm(arComm, "TP AllReduce (mlp)", arPerCall, arComm.overlapped);
            }
          }
          // TP AllReduce（attn）：o_proj 之后
          if (/^o_proj$/.test(op.name) && arPerCall > 0) {
            pushComm(arComm, "TP AllReduce (attn)", arPerCall, arComm.overlapped);
          }
        });
      }
      i = j;
    }

    // PP P2P：跨 stage 边界发送，放在末尾
    if (ppComm) {
      events.push({
        track: "Comm", name: "PP P2P", start: npuT, dur: ppComm.time,
        kind: "comm", bytes: ppComm.bytes, commRef: ppComm
      });
      npuT += ppComm.time;
    }

    const total = Math.max(npuT, cpuT);
    /* 占比按「暴露时间」计算：event 模式下通信条画得更长，但占 KPI 的仍是暴露部分。 */
    events.forEach(e => {
      const d = e.exposedDur != null ? e.exposedDur : e.dur;
      e.pct = total > 0 ? d / total : 0;
    });

    /* ---- 聚合流图序列 ----
     * 与时间线同一套顺序逻辑，但不按层展开：每个算子一行（含循环次数），
     * 通信插在其在 forward 中首次出现的位置，而不是堆到末尾。
     *
     * Dispatch / Combine 是逐 MoE 层发生的（每层各一次），因此与专家算子一样
     * 标注循环次数 = MoE 层数；条宽仍是该 stage 的总耗时，tooltip 给出单次耗时。
     */
    const flow = [];
    /* 流图按 run（层分组）展开，每个 run 只出现一次；通信按该 run 的层数
     * 分摊总耗时，使每个 run 内部的顺序与结构图完全一致，且总和守恒。 */
    const pushFlowComm = (c, name, time, repeat) => {
      if (!c || !(time > 0)) return;
      const r = Math.max(1, repeat);
      flow.push({
        name, kind: "comm", time, groupLabel: "",
        repeat: r, perCallTime: time / r,
        transferTime: c.transferTime, fixedTime: c.fixedTime,
        bytes: c.bytes, ranks: c.ranks, commRef: c
      });
    };
    let k = 0;
    while (k < ops.length) {
      const key = (ops[k].groupLabel || "") + "|" + (ops[k].repeat || 1);
      let m2 = k;
      while (m2 < ops.length
             && ((ops[m2].groupLabel || "") + "|" + (ops[m2].repeat || 1)) === key) m2++;
      const run = ops.slice(k, m2);
      const rep = Math.max(1, run[0].repeat || 1);
      const isMoeRun = run.some(x => /^moe_/.test(x.name));
      const hasSharedRun = run.some(x => /^shared_expert_/.test(x.name));
      const needMlpAR = !isMoeRun || hasSharedRun;
      const hasLatentDown = run.some(x => /^routed_expert_down_proj/.test(x.name));
      const lastDownIdx = run.reduce((acc, x, xi) =>
        /down_proj$/.test(x.name) ? xi : acc, -1);
      /* 该 run 分摊到的通信耗时：按 TP AllReduce 的总调用次数摊分；
       * 纯路由专家 MoE 没有 mlp AllReduce。 */
      const tpAttnTime = arComm ? arComm.time * rep / Math.max(1, arComm.calls || 1) : 0;
      const tpMlpTime = needMlpAR ? tpAttnTime : 0;
      const dispTime = dispComm && moeLayerCount > 0
        ? dispComm.time * rep / moeLayerCount : 0;
      const combTime = combComm && moeLayerCount > 0
        ? combComm.time * rep / moeLayerCount : 0;
      const pcpTime = pcpComm ? pcpComm.time * rep / layerCount : 0;
      const dcpTime = dcpComm ? dcpComm.time * rep / layerCount : 0;
      run.forEach((op, opIdx) => {
        // PCP：Attention 前（结构图 Q/K/V 侧输入阶段）
        if (op.kind === "attention" && pcpTime > 0) {
          pushFlowComm(pcpComm, "PCP KV AllGather", pcpTime, rep);
        }
        flow.push({
          name: op.name, kind: op.engine, time: op.time,
          groupLabel: op.groupLabel || "", repeat: op.repeat || 1,
          fused: op.fused, fusedFrom: op.fusedFrom
        });
        // DCP：Attention 后、o_proj 前
        if (op.kind === "attention" && dcpTime > 0) {
          pushFlowComm(dcpComm, "DCP Partial Merge", dcpTime, rep);
        }
        // Dispatch：Latent 下投影（若有）或 gate_topk 之后
        if (isMoeRun && dispTime > 0 && (hasLatentDown
              ? /^routed_expert_down_proj/.test(op.name)
              : /^moe_gate_topk/.test(op.name))) {
          pushFlowComm(dispComm, "MoE Dispatch", dispTime, rep);
        }
        // Combine → TP AllReduce（mlp）：本层最后一个 down_proj 之后
        if (opIdx === lastDownIdx) {
          if (isMoeRun && combTime > 0) {
            pushFlowComm(combComm, "MoE Combine", combTime, rep);
          }
          if (tpMlpTime > 0) {
            pushFlowComm(arComm, "TP AllReduce (mlp)", tpMlpTime, rep);
          }
        }
        // TP AllReduce（attn）：o_proj 之后
        if (/^o_proj$/.test(op.name) && tpAttnTime > 0) {
          pushFlowComm(arComm, "TP AllReduce (attn)", tpAttnTime, rep);
        }
      });
      k = m2;
    }
    if (ppComm) pushFlowComm(ppComm, "PP P2P", ppComm.time, 1);

    return {
      events, total, flow,
      tracks: ["CPU", "NPU-Cube", "NPU-Vector", "NPU-HBM", "Comm"],
      timelineMode, graphMode, fusedCount: stage.fusedCount || 0,
      launchCount: stage.launchCount || 0
    };
  }

  /* ---------------- 显存容量 ---------------- */
  function capacityUsage(model, chip, precKey, par, wl, opt) {
    const so = opt || {};
    const prec = precisionSpec(precKey);
    const wb = prec.weightBytes;
    const kb = prec.kvBytes;
    const rp = resolveParallel(model, par);
    const tp = rp.tp;
    const pp = rp.pp;
    const ep = rp.ep;
    const dp = rp.dp;
    const layersPerStage = model.layers / pp;
    // Attention 按 DP 副本切请求：每 rank 只持有 1/attnDp 的 KV Cache
    // DP 度不能超过实际请求数（否则单请求被错误拆分）
    const attnDp = dp > 1 ? Math.min(dp, Math.max(1, wl.batch)) : 1;

    const attnPerCard = model.attnParams * layersPerStage / tp;
    let mlpPerCard;
    if (model.isMoE) {
      const densePart = model.denseLayers * model.denseMlp;
      const moePart = model.moeLayers * model.moeMlpTotal;
      // 专家权重按 EP 切分（EP 已覆盖 TP×DP 的 rank 空间，不再额外除 tp）
      mlpPerCard = (densePart * layersPerStage / model.layers / tp)
        + (moePart * layersPerStage / model.layers / ep);
    } else {
      mlpPerCard = model.denseMlp * layersPerStage / tp;
    }
    const embedPerCard = (model.embedParams + model.lmHeadParams) / tp;
    const weightBytes = (attnPerCard + mlpPerCard + embedPerCard) * wb;

    /* ---- KV Cache / 线性注意力状态：按模型结构分别计数 ----
     * 不同架构的「历史信息存储」形态不同，不能统一按层数 × 每 token 字节累加：
     *   1) 全注意力 / MLA / 稀疏注意力：token 级 KV，随上下文线性增长；
     *   2) 线性注意力（KDA / GDN 等）：固定大小循环状态，不随序列增长，
     *      但每层每请求固定占用 heads × d × d × bytes；
     *   3) 跨层 KV 共享（如 DeepSeek-V4.1）：只有前 prefillLayers 层产出 KV，
     *      后续层复用，不再单独存储。
     * 因此分别统计「token 级 KV 层数」与「循环状态层数」，再相加为总占用。 */
    const kvLimit = Math.min(model.prefillLayers || model.layers, model.layers);
    const seqTotal = wl.promptLen + wl.outputLen;
    let kvTokenLayers = 0;
    /* 压缩 KV 的「等价全序列层数」与原始窗口的「等价全序列层数」分开累计：
     * 压缩部分按 kvCompressRatio 折算，窗口部分是原始 token、不参与压缩。 */
    let kvTokenLayerEquiv = 0;
    let kvWindowLayerEquiv = 0;
    let kvStateLayers = 0;
    const groupsForKv = model.layerGroups && model.layerGroups.length
      ? model.layerGroups
      : [{ attn: model.isMLA ? "mla" : "full", count: model.layers, ranges: [[0, model.layers - 1]] }];
    groupsForKv.forEach(g => {
      (g.ranges || []).forEach(r => {
        const lo = Math.max(0, r[0]);
        const hi = Math.min(kvLimit - 1, r[1]);
        if (hi < lo) return;
        const n = hi - lo + 1;
        if (g.attn === "linear") { kvStateLayers += n; return; }
        kvTokenLayers += n;
        if (g.attn === "sliding") {
          /* SWA-only 层：只保留窗口内的原始 KV。 */
          const w = Math.max(1, num(g.window, model.slidingWindow || seqTotal));
          kvWindowLayerEquiv += n * Math.min(seqTotal, w) / Math.max(1, seqTotal);
        } else {
          /* 全注意力 / MLA / 稀疏压缩层：压缩部分按 ratio 折算。 */
          kvTokenLayerEquiv += n;
          /* 稀疏混合层：压缩历史之外还有原始窗口分支（V4.1）。 */
          if (g.attn === "sparse" && model.sparseWindow > 0) {
            kvWindowLayerEquiv += n * Math.min(seqTotal, model.sparseWindow)
              / Math.max(1, seqTotal);
          }
        }
      });
    });
    // 没有任何分组命中时（异常配置）退化为全部层存 token 级 KV
    if (kvTokenLayers + kvStateLayers === 0) {
      kvTokenLayers = kvLimit;
      kvTokenLayerEquiv = kvLimit;
    }

    /* KV 在 TP 上的切分口径（与 decode 逐层读取量保持一致）：
     *   - GQA/MHA：KV 头按 TP 切分，每 rank 持有 ceil(kvHeads/tp) 个 KV 头；
     *     当 kvHeads < tp 时无法继续切分，剩余副本是冗余的（靠 DCP 消除）。
     *   - MLA：KV 是单一 latent，所有 query 头共享，跨 TP rank **复制**而非切分，
     *     每 rank 持有完整 latent（decode 读取也是整份）。
     * 之前统一除以 tp，在 kvHeads<tp 或 MLA 时把每卡 KV 低估 tp 倍，
     * 与 decode 阶段按整份读取的口径矛盾。 */
    const kvHeadsPerRank = model.isMLA ? 1 : Math.max(1, Math.ceil(model.kvHeads / tp));
    const kvPerTokenLayer = model.isMLA
      ? (model.kvLoraRank + model.qkRope) * kb
      : 2 * kvHeadsPerRank * model.headDim * kb;
    /* PCP/DCP 沿序列切分 KV：每卡只持有 1/(PCP×DCP) 的 KV 序列 */
    /* CSA 序列压缩：每 R 个 token 合并为 1 个 KV 条目，单 token 的 KV 占用
     * 相应降为 1/R。容量、Prefix Cache 与 PD 交接量都按压缩后口径计。 */
    const kvCompressRatio = Math.max(1, Math.round(num(model.kvCompressRatio, 1)));
    const kvPerToken = kvPerTokenLayer
      * ((kvTokenLayerEquiv / kvCompressRatio + kvWindowLayerEquiv) / model.layers)
      * layersPerStage / attnDp / Math.max(1, rp.kvShard);

    /* 线性注意力状态：每层 heads × d_k × d_v，与序列长度无关。
     * 头按 TP 切分、请求按 attnDp 切分，与 KV 的口径保持一致。 */
    const stateDim = model.isMLA ? (model.vHeadDim || model.headDim) : model.headDim;
    const statePerLayer = model.heads * stateDim * stateDim * model.linearStateBytes;
    const statePerSeq = statePerLayer * (kvStateLayers / model.layers) * layersPerStage / tp / attnDp;

    const kvBytes = kvPerToken * wl.batch * seqTotal;
    const stateBytes = statePerSeq * wl.batch;

    /* 运行时内存构成（对齐 vLLM / SGLang 的实际占用）：
     *   CUDA/ACL Graph capture pool、NCCL/HCCL 通信 buffer、激活 workspace，
     *   以及 block 分配碎片。全部可配置，替代原先固定的 2GB 预留。 */
    const graphPoolGB = Math.max(0, num(so.graphPoolGB, 1.0));
    const commBufferGB = Math.max(0, num(so.commBufferGB, 0.5));
    const workspaceGB = Math.max(0, num(so.workspaceGB, 0.5));
    const fragmentationPct = clamp(num(so.fragmentationPct, 3), 0, 30) / 100;
    const activationBytes = (graphPoolGB + commBufferGB + workspaceGB + 0.5) * GIB;
    /* Prefix Cache（RadixAttention）常驻块：共享前缀树只存一份，
     * 因此按「单份前缀 KV」而非 batch 倍预留。独立前缀场景需按 batch 放大。 */
    /* Prefix Cache 只复用文本前缀：图片 token 不参与前缀命中，
     * 容量与命中率都按纯文本长度计算，避免多模态场景高估缓存收益。 */
    const prefixTextLen = Math.max(0, wl.promptLen - num(wl.imageTokens, 0));
    const prefixHitEff = effectivePrefixHit(wl.prefixHit, prefixTextLen, wl.blockSize);
    const prefixCacheBytes = prefixHitEff > 0
      ? kvPerToken * prefixTextLen * prefixHitEff
      : 0;
    /* ---- 瞬态峰值（诊断） ----
     * 静态构成把激活当成固定预留；实际峰值出现在「最大的单算子激活 + MoE
     * Dispatch buffer + logits」同时驻留时。这里只报告峰值，不参与可行性判定，
     * 避免改变既有容量结论。 */
    let transientBytes = 0;
    let peakAtOp = "";
    let maxActBytes = 0;
    let maxActOp = "";
    let dispatchBytes = 0;
    const actOps = [];
    const stage = so.peakStage;
    if (stage && stage.ops) {
      for (const o of stage.ops) {
        if (o.engine === "cpu" || o.kind === "comm") continue;
        const w = ((o.meta && o.meta.wBytes) || 0) * Math.max(1, o.repeat || 1);
        const act = Math.max(0, (o.bytes || 0) - w);
        if (act > 0) actOps.push({ name: o.name, gb: act / GIB, repeat: Math.max(1, o.repeat || 1) });
        if (act > maxActBytes) { maxActBytes = act; maxActOp = o.name; }
        if (act > transientBytes) { transientBytes = act; peakAtOp = o.name; }
      }
      const disp = (stage.comms || []).find(c => c.name === "MoE Dispatch");
      if (disp) {
        dispatchBytes = disp.bytes;
        transientBytes += disp.bytes;
      }
    }
    const logitsBytes = wl.batch * num(model.vocab, 0) * prec.actBytes;
    let transientKind = "act+dispatch";
    if (logitsBytes > transientBytes) {
      transientBytes = logitsBytes;
      peakAtOp = "lm_head/logits";
      transientKind = "logits";
    }
    const runtimeFixedBytes = (graphPoolGB + commBufferGB + workspaceGB) * GIB;
    const peakActivationBytes = Math.max(activationBytes, runtimeFixedBytes + transientBytes);
    const peakBytes = weightBytes + kvBytes + stateBytes + prefixCacheBytes + peakActivationBytes;

    const baseUsedBytes = weightBytes + kvBytes + stateBytes + prefixCacheBytes + activationBytes;
    const fragmentationBytes = baseUsedBytes * fragmentationPct;
    const usedBytes = baseUsedBytes + fragmentationBytes;
    const capacityBytes = num(chip.capacity) * GIB;
    /* 权重按模块拆分（供算子分析页展示显存构成）：
     * attention / dense MLP / 专家（EP 切分）/ embedding + lm_head。 */
    const attnWeightBytes = attnPerCard * wb;
    const denseMlpWeightBytes = model.isMoE
      ? model.denseLayers * model.denseMlp * layersPerStage / model.layers / tp * wb
      : model.denseMlp * layersPerStage / tp * wb;
    const expertWeightBytes = model.isMoE
      ? model.moeLayers * model.moeMlpTotal * layersPerStage / model.layers / ep * wb
      : 0;
    const embedWeightBytes = embedPerCard * wb;

    /* 容量硬约束使用的最长序列长度：不低于当前负载，允许用户用 maxSeqLen 放大。 */
    const kvMaxSeqLen = Math.max(1, seqTotal,
      num(wl.maxSeqLen, num(model.maxPos, seqTotal)));

    return {
      weightGB: weightBytes / GIB,
      kvGB: kvBytes / GIB,
      kvStateGB: stateBytes / GIB,
      prefixCacheGB: prefixCacheBytes / GIB,
      prefixCacheHit: prefixHitEff,
      activationGB: activationBytes / GIB,
      graphPoolGB, commBufferGB, workspaceGB,
      fragmentationGB: fragmentationBytes / GIB,
      fragmentationPct,
      usedGB: usedBytes / GIB,
      /* 瞬态峰值（诊断）：不参与 feasible 判定 */
      peakGB: peakBytes / GIB,
      transientGB: transientBytes / GIB,
      peakAtOp,
      /* 峰值组成明细：静态构成 + 运行时固定 + 瞬态组合，供 UI 展开。
       * peakActivation = max(静态激活预留, runtimeFixed + transient)。 */
      peakDetail: {
        staticGB: (weightBytes + kvBytes + stateBytes + prefixCacheBytes) / GIB,
        weightsGB: weightBytes / GIB,
        kvGB: kvBytes / GIB,
        stateGB: stateBytes / GIB,
        prefixCacheGB: prefixCacheBytes / GIB,
        runtimeFixedGB: runtimeFixedBytes / GIB,
        graphPoolGB,
        commBufferGB,
        workspaceGB,
        baseActivationGB: activationBytes / GIB,
        maxActGB: maxActBytes / GIB,
        maxActOp: maxActOp || "—",
        dispatchGB: dispatchBytes / GIB,
        logitsGB: logitsBytes / GIB,
        transientGB: transientBytes / GIB,
        transientKind,
        peakActivationGB: peakActivationBytes / GIB,
        peakGB: peakBytes / GIB,
        dominant: peakActivationBytes === activationBytes ? "static" : "transient",
        topActOps: actOps.sort((a, b) => b.gb - a.gb).slice(0, 5)
      },
      capacityGB: capacityBytes / GIB,
      // 可用上限按 92% 计（预留碎片与运行时开销）
      limitGB: capacityBytes * 0.92 / GIB,
      feasible: usedBytes <= capacityBytes * 0.92,
      overGB: Math.max(0, (usedBytes - capacityBytes * 0.92) / GIB),
      util: usedBytes / capacityBytes,
      kvPerTokenKB: kvPerToken / 1024,
      /* 单请求单卡 KV（不含 attnDp 的请求分摊）：PD 交接按「一个请求的 KV」
       * 由一张卡发送，不能用已按 attnDp 摊薄的 kvPerToken。 */
      kvPerTokenReqKB: kvPerToken * attnDp / 1024,
      kvCompressRatio,
      attnDp,
      // 权重构成
      attnWeightGB: attnWeightBytes / GIB,
      denseMlpWeightGB: denseMlpWeightBytes / GIB,
      expertWeightGB: expertWeightBytes / GIB,
      embedWeightGB: embedWeightBytes / GIB,
      // KV / 状态构成
      kvLayers: kvTokenLayers,
      kvStateLayers,
      kvTotalLayers: model.layers,
      kvSharedLayers: Math.max(0, model.layers - kvTokenLayers - kvStateLayers),
      kvPerTokenLayerKB: kvPerTokenLayer / 1024,
      kvStatePerSeqMB: statePerSeq / (1024 * 1024),
      kvStateBytesPerElem: model.linearStateBytes,
      kvSeqTokens: wl.batch * seqTotal,
      /* 单份真源：Prefix Cache 常驻块同样占用显存，必须从可用 KV 预算中扣除。
       * estimate 直接复用该值（再做 offload/token-budget 后处理），避免两处漂移。 */
      maxBatchByKv: Math.max(0, Math.floor(
        (capacityBytes * 0.92 - weightBytes - activationBytes - prefixCacheBytes)
        / Math.max(1, kvPerToken * Math.max(1, seqTotal) + statePerSeq))),
      /* 按「最长序列」反解的可容纳总 batch：并行寻优要求它 ≥ DP，
       * 即每个 DP 组至少能完整放下一整条最长序列（与当前负载 batch 无关）。
       * 这里取 max(当前负载序列, maxSeqLen)，避免输入值小于负载时约束失效。 */
      maxBatchByMaxSeq: Math.max(0, Math.floor(
        (capacityBytes * 0.92 - weightBytes - activationBytes - prefixCacheBytes)
        / Math.max(1, kvPerToken * kvMaxSeqLen + statePerSeq))),
      kvMaxSeqLen
    };
  }

  /* ---------------- 投机解码期望收益 ---------------- */
  function specGain(k, alpha) {
    if (k <= 0) return { tokensPerStep: 1, expected: 1, speedup: 1 };
    const a = clamp(alpha, 0, 1);
    const expected = a >= 1 ? k + 1 : (1 - Math.pow(a, k + 1)) / (1 - a);
    return { tokensPerStep: k + 1, expected, speedup: expected };
  }

  /* ---------------- 主评估 ---------------- */
  function estimate(model, chip, precKey, par, wl, options) {
    const opt = options || {};
    /* "theoretical" = 无标定理论 Roofline（下界/牵引）；默认 calibrated。 */
    const rooflineMode = opt.rooflineMode === "theoretical" ? "theoretical" : "calibrated";
    const mode = opt.mode || "mixed";
    /* 分阶段并行策略：par.prefill / par.decode 可独立覆盖 TP/PP/DP/PCP/DCP；
     * 未设置时两侧都回退到共用 par，保持原行为。 */
    const parPrefill = (par && par.prefill) || par;
    const parDecode = (par && par.decode) || par;
    const rpPrefill = resolveParallel(model, parPrefill);
    const rpDecode = resolveParallel(model, parDecode);
    /* 单实例规模 / 容量口径跟随该模式实际使用的阶段：纯 Prefill 用 P 侧策略，
     * 其余（decode / mixed / pd）用 D 侧策略。 */
    const parInstance = mode === "prefill" ? parPrefill : parDecode;
    const rp = mode === "prefill" ? rpPrefill : rpDecode;
    const tp = rp.tp;
    const pp = rp.pp;
    const ep = rp.ep;
    const dp = rp.dp;
    // vLLM 语义：世界规模 = TP × PP × DP，EP 只是专家在 TP×DP 上的切分
    const cards = rp.cards;
    const superSize = Math.max(1, num(chip.supernodeSize, 8));
    const supernodes = Math.ceil(cards / superSize);
    // Attention 请求切分度 = Prefill 侧 DP；不超过实际请求数
    const attnDp = rpPrefill.dp > 1
      ? Math.min(rpPrefill.dp, Math.max(1, wl.batch)) : 1;

    const specK = Math.max(0, Math.round(num(opt.specK, 0)));
    /* 树形草稿（EAGLE-3 / Medusa）：每个深度并行 w 个候选，
     * 该深度的接受概率变为 1-(1-α)^w；草稿计算量按树节点数（k×w）折算。 */
    const specTreeWidth = Math.max(1, Math.round(num(opt.specTreeWidth, 1)));
    const specAlphaRaw = clamp(num(opt.specAlpha, 0.8), 0, 1);
    const specAlphaEff = 1 - Math.pow(1 - specAlphaRaw, specTreeWidth);
    const spec = specGain(specK, specAlphaEff);
    /* 连续批处理 / Chunked Prefill（vLLM V1、SGLang）：
     * 每个调度 step 最多处理 max_num_batched_tokens 个 token，长 prompt 被切块。 */
    const continuous = opt.continuousBatching !== false;
    const tokenBudget = Math.max(1, Math.round(num(opt.maxNumBatchedTokens, 8192)));
    const chunkSize = clamp(Math.round(num(opt.prefillChunkSize, tokenBudget)), 1, tokenBudget);
    /* 草稿模型算力占比：草稿模型（MTP head / EAGLE head / 小模型）单次前向
     * 相对目标模型单步 decode 的耗时比例。默认 2%（约等于 1 层 / 50 层）。 */
    const draftRatio = clamp(num(opt.draftRatio, 0.02), 0, 1);
    const offloadFrac = clamp(num(opt.offloadFrac, 0), 0, 1);
    /* 多模态：图片经视觉塔编码后变成文本侧 token，计入 Prefill 序列与 KV；
     * 输入长度仍按文本 token 计，图片 token 在内部追加。 */
    const imageCount = Math.max(0, Math.round(num(wl.imageCount, 0)));
    const imgTokensPerReq = model.vision && imageCount > 0
      ? imageCount * visionTokens(model.vision, wl.imageSize).tokens : 0;
    if (imgTokensPerReq > 0) {
      wl = Object.assign({}, wl, {
        textPromptLen: wl.promptLen,
        imageTokens: imgTokensPerReq,
        promptLen: wl.promptLen + imgTokensPerReq
      });
    }
    const prefixHitRaw = clamp(num(wl.prefixHit, 0), 0, 1);
    const prefixHit = effectivePrefixHit(
      prefixHitRaw, wl.promptLen - (wl.imageTokens || 0), wl.blockSize);

    // 通信优化与 kernel 优化参数透传给算子构建
    const wlComm = Object.assign({}, wl, {
      /* 有效命中率只算一次：图片 token 不参与 Prefix Cache，buildOps 内若再用
       * 含图片的 promptLen 重算会得到不同分母。 */
      prefixHitEff: prefixHit,
      commPrecisionScale: opt.commPrecisionScale,
      intraNodeMerge: opt.intraNodeMerge,
      groupDedup: opt.groupDedup,
      fuseOps: opt.fuseOps,
      overlapComm: opt.overlapComm,
      megaMoe: opt.megaMoe,
      graphMode: opt.graphMode
    });

    const specOpts = {
      specK, draftRatio,
      hostDdrBw: num(opt.hostDdrBw, 200),
      engramOverlap: num(opt.engramOverlap, 0.5),
      epBalance: !!opt.epBalance,
      epPar: num(opt.epPar, 1.1),
      tokenizerOn: opt.tokenizerOn !== false,
      tokenizerBw: num(opt.tokenizerBw, 120),
      schedOverlap: clamp(num(opt.schedOverlap, 0.8), 0, 1),
      specTreeWidth: Math.max(1, Math.round(num(opt.specTreeWidth, 1))),
      collectiveAlgo: opt.collectiveAlgo === "tree" ? "tree" : "ring",
      railOptimized: opt.railOptimized !== false,
      indexerPrec: opt.indexerPrec || model.indexerPrec || "mxfp4",
      /* Prefill 的 LM Head 默认只算每条序列最后一个 token；需要 prompt
       * logprobs 时才恢复「全部 prompt token 都取 logits」的旧口径。 */
      promptLogprobs: !!opt.promptLogprobs,
      rooflineMode,
      fast: !!opt.fast
    };
    const prefill = buildOps(model, chip, precKey, parPrefill, wlComm, "prefill", 1, specOpts);
    const decode = buildOps(model, chip, precKey, parDecode, wlComm, "decode", spec.tokensPerStep, specOpts);

    // Profiling 时间线（CPU launch / NPU Cube / Vector / HBM / 通信 多轨）
    // 帕累托/寻优的 fast 模式不需要时间线，跳过以降低单次 estimate 开销。
    if (!opt.fast) {
      prefill.timeline = buildTimeline(prefill, opt);
      decode.timeline = buildTimeline(decode, opt);
    }

    /* PP 的两种口径必须分开：
     *   - **吞吐**：microbatch 在 stage 间重叠，batch 总时长可按 ppEff 折减；
     *   - **单请求时延（TTFT / TPOT）**：一个 token 必须**串行穿过全部 pp 个
     *     stage**，时延是 pp × 单 stage 时间，PP 不会降低单请求时延。
     * buildOps 已按 layers/pp 计算单 stage 时间，因此这里要乘回 pp。 */
    const ppStagesP = Math.max(1, rpPrefill.pp);
    const ppStagesD = Math.max(1, rpDecode.pp);
    /* ---- Chunked Prefill：按真实 chunk 步重估计算主体 ----
     * 旧实现把整批 Prefill 一次算完，chunk 只用于 p99 启发式（prefillTime/steps），
     * 隐含「每 chunk 的每 token 成本与整批相同」，会低估小 chunk 的权重重载、
     * 小 M 形状损失与上下文增长。这里按 chunk 采样 buildOps 重估：
     *   - 每步处理 chunkSize 个新 token（全局 token budget 口径）；
     *   - 每请求新增 chunkSize/batch 个 token，上下文从 0 增长到 promptLen；
     *   - prefixHit = ctx/promptLen，使 attention 覆盖完整上下文、计算只含新 token；
     *   - tokenizer / 视觉只在整批发生一次，采样时关闭；
     *   - edge（embedding/lm_head）按整批加回一次：embedding 与新 token 数成正比，
     *     逐 chunk 之和等于整批；lm_head 修正后只对末 token 生效。
     * 采样点取首/中/尾（fast 模式只取中点）：对线性增长的上下文，三点均值
     * 恰好等于区间均值，额外开销可控。 */
    /* 变长批按 token 总和计；缺省退化为 batch × promptLen。
     * 图片 token 不参与 Prefix Cache，始终计入工作量。 */
    const prefillWorkTokens = (() => {
      const imgAll = wl.batch * (wl.imageTokens || 0);
      const promptAll = Math.max(0, num(wl.promptLenSum, 0))
        || wl.batch * wl.promptLen;
      return Math.max(1,
        Math.max(0, promptAll - imgAll) * (1 - prefixHit) + imgAll);
    })();
    const prefillSteps = continuous ? Math.max(1, Math.ceil(prefillWorkTokens / chunkSize)) : 1;
    /* PP 气泡：microbatch 数 = chunk 步数（chunked）或 batch（整批）。 */
    const ppMicro = continuous ? Math.max(wl.batch, prefillSteps) : wl.batch;
    const ppEff = ppStagesP > 1 ? ppMicro / (ppMicro + ppStagesP - 1) : 1;
    let prefillStageBodyTotal = 0;
    let prefillChunkStepBody = 0;
    {
      const fullBody = prefill.time - (prefill.tokenizerTime || 0)
        - (prefill.visionTime || 0) - (prefill.edgeTime || 0);
      prefillStageBodyTotal = fullBody;
      prefillChunkStepBody = fullBody;
    }
    if (continuous && prefillSteps > 1) {
      const chunkPerReq = prefillWorkTokens / prefillSteps / Math.max(1, wl.batch);
      const idxs = opt.fast
        ? [Math.floor((prefillSteps - 1) / 2)]
        : [0, Math.floor((prefillSteps - 1) / 2), prefillSteps - 1];
      let bodySum = 0, n = 0;
      const seen = new Set();
      for (const j of idxs) {
        if (seen.has(j)) continue;
        seen.add(j);
        const ctx = Math.min(wl.promptLen, j * chunkPerReq);
        const promptLen = Math.max(1, Math.min(wl.promptLen, ctx + chunkPerReq));
        const wlChunk = Object.assign({}, wl, {
          promptLen,
          prefixHit: ctx > 0 ? ctx / promptLen : 0,
          imageCount: 0,
          imageTokens: 0,
          /* 必须清除整批的 promptLenSum：chunk 的计算量是 batch×本步新增 token，
           * 由 promptLen×(1-prefixHit) 推导；保留原总和会把整批 token 计到
           * 每个 chunk，再乘 steps 后放大数倍。 */
          promptLenSum: 0
        });
        let st = null;
        try {
          st = buildOps(model, chip, precKey, parPrefill, wlChunk, "prefill", 1,
            Object.assign({}, specOpts, { tokenizerOn: false }));
        } catch (e) { st = null; }
        if (!st) continue;
        bodySum += st.time - (st.tokenizerTime || 0)
          - (st.visionTime || 0) - (st.edgeTime || 0);
        n++;
      }
      if (n > 0) {
        prefillChunkStepBody = bodySum / n;
        prefillStageBodyTotal = prefillChunkStepBody * prefillSteps;
      }
    }
    /* Tokenizer 在 Host CPU 上执行，与 GPU Prefill 是异构并行关系：
     *   - 单请求 TTFT：tokenizer 在其 Prefill 之前，必须串行计入；
     *   - Prefill 吞吐：CPU tokenizer 与 GPU 模型计算可重叠，吞吐只由 GPU 侧决定。
     * 因此从 prefill.time 中剥离 tokenizer，且不随 PP stage 重复。 */
    const tokenizerTime = prefill.tokenizerTime || 0;
    const tokenizerPerReq = prefill.tokenizerDebug ? prefill.tokenizerDebug.reqTime : 0;
    /* 视觉编码器在首个 stage 执行一次，不随 PP stage 重复：
     * 吞吐口径把它加回一次；单请求 TTFT 按 batch 内图片均摊。 */
    const visionBatch = prefill.visionTime || 0;
    /* buildOps 按 DP 副本分摊图片：每个 rank 处理 batch/attnDp 个请求，
     * 因此单请求视觉耗时 = 该 rank 的视觉时间 ÷ 每 rank 请求数。 */
    const visionPerReq = visionBatch / Math.max(1, wl.batch / attnDp);
    /* PP 边界算子（embedding 在首 stage、lm_head 在尾 stage）：
     * 它们只执行一次，不能随 pp 重复。先从单 stage 时间里剥离，PP 展开后再加回。 */
    const prefillEdge = prefill.edgeTime || 0;
    // prefillTime 为一次调度内整个 batch 的 GPU prefill 时长（用于吞吐计算）
    const prefillTime = prefillStageBodyTotal / ppEff
      + prefillEdge + visionBatch;
    /* 单请求 prefill 时延（TTFT 的核心项）：
     *
     * prefill.time 是**单个 stage**的时间（buildOps 已按 layers/pp 切分）。
     * 两种并行度的作用机制完全不同，必须分开乘：
     *   - DP/attnDp：把 B 个请求分到 batch/attnDp 个 rank 上并发处理，
     *     单请求只分摊 1/(batch/attnDp) 的**计算量** → 除以 reqPerRank；
     *   - PP：一个 token 必须串行穿过 pp 个 stage，PP 不消除这条串行链，
     *     但每个 stage 的层数只有 1/pp（故 stage 时间约为 1/pp），
     *     两者恰好抵消 → 单请求时延对 PP **基本不敏感**（只剩气泡与
     *     edge 算子的一次性开销）。实测 pp=1→8：41.42→42.89ms（+3.5%），
     *     这个 +3.5% 正来自 edge/气泡，是合理的。
     *
     * 注意：不要「为了让 PP 显得更慢」而省掉 ppStages 因子——那样会重复
     * 计入已经由 layers/pp 折减过的 stage 时间。 */
    const reqPerRank = Math.max(1, wl.batch / attnDp);
    /* 每 stage 的「计算主体」时间：剥离 tokenizer / 视觉 / PP 边界算子。
     * chunked 下为整批所有 chunk 步的 stage 时间之和。 */
    const prefillBodyPerStage = prefillStageBodyTotal;
    const prefillPerReq = prefillBodyPerStage * ppStagesP / reqPerRank
      + prefillEdge / reqPerRank + visionPerReq + tokenizerPerReq;
    /* Decode 单步时延同理：每个 token 串行穿过 pp 个 stage，
     * 不能像吞吐那样除以 ppEff，否则 PP 会错误地“降低 TPOT”。 */
    /* Host CPU Scheduler 每个 ITL 只执行一次，不随 PP stage 重复；
     * 其余 decode 算子仍按 stage 串行，故先把 schedTime 从 stage 时间里剥离。 */
    const schedTime = decode.schedTime || 0;
    /* 与 prefill 同理：embedding/lm_head 是 PP 边界算子，只计一次。 */
    const decodeEdge = decode.edgeTime || 0;
    /* 投机草稿与采样是「每步一次」的全局阶段，不随 PP stage 重复；
     * 它们已作为合成算子并入 decode.time，必须与 schedTime 一样先剥离、再各加回一次。 */
    const draftStep = decode.draftTime || 0;
    const sampleStep = decode.sampleTime || 0;
    const decodeTimeBase = (decode.time - schedTime - decodeEdge - draftStep - sampleStep) * ppStagesD
      + schedTime + decodeEdge + draftStep + sampleStep;

    // KV 卸载：按 H2D 串行搬运
    // 线性注意力层不产生 KV Cache，仅统计全注意力/MLA/稀疏注意力层
    // 注意：算子名有 attention / sparse_attention / linear_attention 三种，
    // 必须按 kind === "attention" 且非 linear 过滤，只匹配 "attention" 会漏掉稀疏模型。
    /* KV 卸载（offload）：attention 需要的 KV 有 offloadFrac 比例存在 Host 内存，
     * 必须经 PCIe/NVLink H2D 搬回显存才能参与计算。
     *
     * 关键：这是**替换**关系，不是**叠加**关系。
     *   - 被卸载的那部分 KV 不再从 HBM 读 → attention 的 HBM 时间要按 (1-frac) 缩放；
     *   - 它改走 H2D → 额外一条 H2D 搬运时间。
     * 两者是同一份数据的两条可能路径，只能走其中一条。
     *
     * 旧实现把 h2dTime **直接加到** decodeTime 上，而 attention 仍按完整 KV
     * 从 HBM 读、时间一点不减 —— 等于同一份 KV 既算了 HBM 又算了 H2D，
     * 使卸载**只增不减、纯有害**：llama-3.1-8B offload 0→1 时
     * decodeTime 1.446→10.367ms（7.2×），而 attention 时间恒定 0.233ms。
     * 更巧的是两侧 0.85 的效率因子恰好抵消，掩盖了重复计数。
     *
     * 正确口径：每层的 attention 耗时取两条路径的**较大者**（显存内读取 vs
     * 从 Host 搬回），因为它们争用同一个 kernel 的执行窗口，且 H2D 通常更慢；
     * 总步时 = 未卸载部分的原 decode 时间 + 卸载部分的 max(HBM, H2D) 替换量。
     * 于是 offload 在 H2D 远慢于 HBM 时单调变慢（符合直觉），
     * 在两者相当时收益趋零，绝不会出现「卸载反而加速」的假象。 */
    const kvReadBytes = decode.ops
      .filter(o => o.engine === "cube" && o.kind === "attention"
        && !(o.meta && o.meta.linear))
      .reduce((s, o) => s + o.bytes, 0) * 0.85;
    const h2dBw = num(chip.h2d, 32) * 1e9 * 0.85;
    /* 卸载部分若仍走 HBM 会花多久（用同一 0.85 因子，保证可比） */
    const hbmBw = num(chip.bw) * 1e9 * 0.85;
    const offloadHbmEquiv = offloadFrac > 0 ? (kvReadBytes * offloadFrac) / hbmBw : 0;
    const offloadH2D = offloadFrac > 0 ? (kvReadBytes * offloadFrac) / h2dBw : 0;
    /* 卸载的代价 = 走 H2D 相对走 HBM 的**额外**时间（可为负，但 H2D 慢时为正） */
    const h2dTime = Math.max(0, offloadH2D - offloadHbmEquiv);

    /* 草稿模型与采样已作为合成算子并入 decode 阶段（见 buildOps），
     * 因此 decode.time 本身已包含这两段，这里只再叠加 KV 卸载的 H2D 搬运。 */
    const draftTime = decode.draftTime || 0;
    const sampleTime = decode.sampleTime || 0;
    const schedOp = decode.ops.find(o => o.meta && o.meta.scheduler);
    const schedDebug = schedOp ? {
      batch: schedOp.schedBatch,
      tokens: schedOp.schedTokens,
      baseUs: schedOp.schedBaseUs,
      perReqUs: schedOp.schedPerReqUs,
      perTokenUs: schedOp.schedPerTokenUs,
      overlap: schedOp.schedOverlap
    } : null;
    const samplePasses = specK > 0 ? 2 * specK + 1 : 1;
    const decodeTime = decodeTimeBase + h2dTime;

    /* prefill 的激活最大，用它估算瞬态峰值显存（仅诊断，不改变可行性判定）。 */
    const cap = capacityUsage(model, chip, precKey, parInstance, wl,
      Object.assign({}, opt, { peakStage: prefill }));
    // 卸载释放显存（容量单位统一为 GB）
    const usedGB = cap.usedGB - cap.kvGB * offloadFrac;
    const capEff = Object.assign({}, cap, {
      kvGB: cap.kvGB * (1 - offloadFrac),
      usedGB,
      util: usedGB / Math.max(1e-9, cap.capacityGB),
      feasible: usedGB <= cap.capacityGB * 0.92
    });
    /* maxBatchByKv 的分子/分母必须同口径：
     *   kvFreeGB   —— 可用于放 KV 的显存预算（不含 offload 折算）
     *   kvPerSeqGB —— 每个序列**驻留显存**的 KV（含 offload 折算）
     * 旧实现分子用完整预算、分母乘了 (1-offloadFrac)，等价于把「搬走的 KV」
     * 同时算成「腾出来的空间又装一份」，使 offload 0→0.9 把 maxBatchByKv
     * 抬高 10×（105→1056）。这没有物理依据：被 offload 的 KV 仍需走 H2D
     * 逐步换回，不能当成显存翻倍。
     * 注意 usedGB 已在上面扣减 kvGB·offloadFrac，此处保持一致。
     * 上限本身由 capacityUsage 单点计算（含 Prefix Cache 扣除），这里只复用，
     * 不再重复实现，避免两处公式漂移。 */
    const maxBatchByKv = Math.max(0, Math.floor(cap.maxBatchByKv));
    /* token budget 同时约束 decode 并发：每步每个请求至少消耗 1 个 token。 */
    const maxBatchByTokens = Math.floor(tokenBudget / Math.max(1, spec.expected));
    capEff.maxBatchByKv = continuous
      ? Math.min(maxBatchByKv, maxBatchByTokens)
      : maxBatchByKv;
    capEff.maxBatchByKvRaw = maxBatchByKv;
    capEff.maxBatchByTokens = maxBatchByTokens;

    const outTokens = Math.max(1, wl.outputLen);
    const effTokensPerStep = spec.expected;

    // 纯 P：系统吞吐按整个 batch 的 prefill 时长；单用户速度按单请求 prefill 时延。
    // 变长批按 token 总和计「已服务 prompt token」（含 Prefix 命中部分）。
    const promptTokensServed = Math.max(0, num(wl.promptLenSum, 0))
      || wl.batch * wl.promptLen;
    const pPromptThroughput = promptTokensServed / Math.max(1e-9, prefillTime);
    const pReqRate = wl.batch / Math.max(1e-9, prefillTime);
    const pUser = wl.promptLen / Math.max(1e-9, prefillPerReq);
    const pThroughput = pReqRate * outTokens;

    // 纯 D
    const dUser = effTokensPerStep / Math.max(1e-9, decodeTime);
    const dThroughput = wl.batch * effTokensPerStep / Math.max(1e-9, decodeTime);
    const dReqRate = dThroughput / outTokens;

    /* 混合：单请求时延用单请求 prefill；系统吞吐用 batch 总 prefill。
     * 投机解码下每个 decode 步产出 expected 个 token，因此生成 outTokens 个
     * 输出 token 需要 outTokens / expected 个 decode 步，而不是 outTokens 步。
     * 漏掉这个除法会把投机收益完全抹掉（decode 步数被高估 expected 倍）。 */
    const decodeSteps = outTokens / Math.max(1e-9, effTokensPerStep);
    const reqTimePerUser = prefillPerReq + decodeSteps * decodeTime;
    const reqTimeBatch = prefillTime + decodeSteps * decodeTime;
    const mixedUser = outTokens / Math.max(1e-9, reqTimePerUser);
    const mixedThroughput = wl.batch * outTokens / Math.max(1e-9, reqTimeBatch);

    /* PD 分离的 KV 交接（Dynamo / Mooncake / vLLM KV Connector）：
     * P 侧把该请求的 prompt KV 通过 NIXL/RDMA 传给 D 侧，D 侧必须等 KV 到达才能开始 decode。
     * 单请求传输量 = 单卡每 token KV × promptLen；传输时间 = 字节 / 连接带宽 + 固定开销。 */
    const kvConnectorBw = Math.max(1, num(opt.kvConnectorBw, 50));          // GB/s
    const kvConnectorFixedUs = Math.max(0, num(opt.kvConnectorFixedUs, 100));
    /* 单请求交接量：一个请求的 KV 由一张卡发送，不能用按 attnDp 摊薄后的
     * kvPerTokenKB（那会把交接量低估 attnDp 倍，连接器能力虚高 attnDp 倍）。 */
    const pdKvBytesGB = cap.kvPerTokenReqKB * wl.promptLen / 1024 / 1024;
    const pdKvTransferTime = pdKvBytesGB / kvConnectorBw + kvConnectorFixedUs * 1e-6;
    /* KV 连接器是独立带宽资源：传输可与 P 的下一批 Prefill、D 的其他请求 Decode
     * 重叠，因此吞吐侧按「带宽可支撑的请求率」与计算侧取 min，而不是把传输时间
     * 串行加到每个请求的服务时间上（后者只在单请求 TTFT 口径成立）。 */
    const pdTransferReqCap = pdKvTransferTime > 0 ? 1 / pdKvTransferTime : Infinity;
    /* PD 的 TTFT：P 侧 Prefill → KV 传输 → D 侧首 token Decode。 */
    const pdTtft = prefillPerReq + pdKvTransferTime + decodeTime;

    let userTps, throughput, pdCaps = null;
    /* 系统卡数：PD 模式下是 P 卡数 + D 卡数；非 PD 模式按总卡数预算部署
     * 整数个实例（instances = floor(totalCards / 单实例卡数)）。
     * 系统吞吐 = 单实例吞吐 × 实例数，每卡吞吐再除以实际部署卡数，
     * 这样 overview / e2e / PD 三处的「系统吞吐」才是同一口径。 */
    /* 单实例卡数按阶段取：纯 Prefill 用 P 侧策略，其余用 D 侧策略。 */
    const instCards = mode === "prefill" ? rpPrefill.cards : rpDecode.cards;
    const totalBudget = Math.max(1, Math.round(num(opt.totalCards, instCards)));
    const instances = Math.max(1, Math.floor(totalBudget / instCards));
    let systemCards = instCards;
    if (mode === "prefill") {
      userTps = pUser;
      throughput = pThroughput * instances;
      systemCards = instances * instCards;
    } else if (mode === "decode") {
      userTps = dUser;
      throughput = dThroughput * instances;
      systemCards = instances * instCards;
    }
    else if (mode === "pd") {
      /* 口径：总卡数 N = P 卡数 + D 卡数，P/D 两侧各自部署整数个实例。
       * 单实例卡数 = cards（由 TP/PP/DP/PCP 决定），
       * 实例数 = floor(分到的卡数 / 单实例卡数)。
       * KV 连接器按「单卡连接带宽」建模：每张 P/D 卡各有一条连接通道，
       * 单卡可支撑 1/传输时间 请求/秒，因此该侧连接能力 = 卡数 × 单卡连接率。
       * 系统 QPS = min(P 计算 QPS, D 计算 QPS, P 连接 QPS, D 连接 QPS)。 */
      const ratio = parseRatio(opt.pdRatio, 1, 1);
      const totalCards = Math.max(2, Math.round(num(opt.totalCards, cards)));
      const pCards = Math.min(totalCards - 1, Math.max(1,
        Math.round(totalCards * ratio.p / (ratio.p + ratio.d))));
      const dCards = Math.max(1, totalCards - pCards);
      const pInstances = Math.floor(pCards / rpPrefill.cards);
      const dInstances = Math.floor(dCards / rpDecode.cards);
      const pComputeQps = pInstances * (wl.batch / Math.max(1e-9, prefillTime));
      const dComputeQps = dInstances * (wl.batch / Math.max(1e-9, decodeSteps * decodeTime));
      /* 只有实际部署的实例在传输，余数闲置卡不计入连接能力。 */
      const pConnQps = pInstances * rpPrefill.cards * pdTransferReqCap;
      const dConnQps = dInstances * rpDecode.cards * pdTransferReqCap;
      const connectorReqCap = Math.min(pConnQps, dConnQps);
      const reqRate = Math.min(pComputeQps, dComputeQps, connectorReqCap);
      throughput = reqRate * outTokens;              // output tok/s（系统级）
      systemCards = totalCards;
      userTps = dUser;
      pdCaps = {
        totalCards, pCards, dCards, pInstances, dInstances,
        pReqCap: pComputeQps,                        // P 侧计算能力（请求/秒）
        dReqCap: dComputeQps,                        // D 侧计算能力（请求/秒）
        connectorReqCap,                             // P/D 连接能力较小的一侧（请求/秒）
        pConnQps, dConnQps,
        pOut: pComputeQps * outTokens,               // P 侧可支撑的 output tok/s
        dOut: dComputeQps * outTokens,               // D 侧可支撑的 output tok/s
        transferReqCap: pdTransferReqCap             // 单卡连接率（请求/秒/卡）
      };
    } else {
      userTps = mixedUser;
      throughput = mixedThroughput * instances;
      systemCards = instances * cards;
    }

    const tokensPerCard = throughput / Math.max(1, systemCards);
    // TTFT：单请求首 token 时延 = 该请求的 prefill 时长 + 一次 decode 步
    // batch 内请求并发 prefill，单请求分摊 1/batch 的 prefill 计算量
    const ttft = prefillPerReq + decodeTime;
    const tpot = decodeTime / Math.max(1e-9, effTokensPerStep);
    /* Chunked Prefill 的尾延迟：
     *   - 最后一个请求要等前面所有 prefill chunk 处理完，TTFT p99 ≈ 整批 GPU Prefill；
     *   - decode 请求的 ITL 会被插入的 prefill chunk 拉长，p99 ≈ decode 步 + 一个 chunk 步。 */
    /* 一个 chunk 步的暴露时间：chunked 精算用采样得到的平均 step 主体；
     * 单步时沿用 prefillTime/steps，保持旧口径。 */
    const chunkStepTime = continuous
      ? (prefillSteps > 1
        ? prefillChunkStepBody / ppEff + (prefillEdge + visionBatch) / prefillSteps
        : prefillTime / prefillSteps)
      : 0;
    const ttftP99 = continuous
      ? prefillTime + decodeTime + chunkStepTime + tokenizerPerReq
      : ttft;
    const itlP99 = continuous ? decodeTime + chunkStepTime : decodeTime;
    const tpotP99 = itlP99 / Math.max(1e-9, effTokensPerStep);
    /* 排队尾延迟（M/M/1 近似）：
     *   λ = 到达率（请求/秒），μ = 单实例服务率 = throughput / outputLen。
     *   用于回答「给定 QPS 下 p99 TTFT 是否达标」，而不是只看单请求均值。 */
    const arrivalQps = Math.max(0, num(opt.arrivalQps, 0));
    const serviceReqRate = throughput / Math.max(1e-9, outTokens);
    const queueRho = arrivalQps > 0 && serviceReqRate > 0 ? arrivalQps / serviceReqRate : 0;
    const queueStable = queueRho < 0.999;
    const queueWaitMean = queueRho > 0 && queueStable
      ? queueRho / (serviceReqRate * (1 - queueRho)) : (queueRho > 0 ? Infinity : 0);
    /* M/M/1 等待时间 p99 = -ln(1-0.99) / (μ(1-ρ)) */
    const queueWaitP99 = queueRho > 0 && queueStable
      ? 4.605170186 / (serviceReqRate * (1 - queueRho)) : (queueRho > 0 ? Infinity : 0);
    const ttftQueueP99 = ttftP99 + (Number.isFinite(queueWaitP99) ? queueWaitP99 : 0);
    const queueDebug = {
      arrivalQps, serviceReqRate, rho: queueRho, stable: queueStable,
      waitMeanMs: Number.isFinite(queueWaitMean) ? queueWaitMean * 1000 : Infinity,
      waitP99Ms: Number.isFinite(queueWaitP99) ? queueWaitP99 * 1000 : Infinity,
      ttftP99Ms: Number.isFinite(ttftQueueP99) ? ttftQueueP99 * 1000 : Infinity
    };

    /* 瓶颈归因
     * 分子是各阶段按 bottleneck 分类的**全部算子时间**（含 tokenizer / 视觉 /
     * 边界算子），因此分母必须同口径 —— 用两个 stage 的原始时间之和，
     * 而不是 prefillTime/decodeTime（后者已剥离 tokenizer/vision/edge，
     * 会把各占比之和推到 1.0 以上，实测最高 1.036）。
     * 通信时间单独计入 comm，且在 stage.time 内已是「暴露后」口径。 */
    const totalBoundBody = (prefill.computeBoundTime + prefill.memBoundTime
      + prefill.overheadBoundTime + prefill.balancedTime)
      + (decode.computeBoundTime + decode.memBoundTime
        + decode.overheadBoundTime + decode.balancedTime);
    const totalTime = Math.max(1e-9, totalBoundBody + prefill.commTime + decode.commTime);
    const commTime = prefill.commTime + decode.commTime;
    const bottleneck = {
      compute: (prefill.computeBoundTime + decode.computeBoundTime) / Math.max(1e-9, totalTime),
      memory: (prefill.memBoundTime + decode.memBoundTime) / Math.max(1e-9, totalTime),
      comm: commTime / Math.max(1e-9, totalTime),
      overhead: (prefill.overheadBoundTime + decode.overheadBoundTime) / Math.max(1e-9, totalTime),
      balanced: (prefill.balancedTime + decode.balancedTime) / Math.max(1e-9, totalTime)
    };
    let dominant = "compute";
    Object.keys(bottleneck).forEach(k => {
      if (k !== "balanced" && bottleneck[k] > bottleneck[dominant]) dominant = k;
    });

    /* Top 算子（prefill+decode 合并）。
     * fast 模式只服务帕累托/寻优的聚合结果，算子明细没有消费方；
     * 跳过这次全量遍历与临时对象分配。 */
    let allOps = [];
    if (!opt.fast) {
      const opMap = new Map();
      [prefill, decode].forEach(st => {
        st.ops.forEach(o => {
          // 混合层结构下同一算子在不同层分组的耗时需分开统计
          const key = o.groupLabel ? `${o.name} [${o.groupLabel}]` : o.name;
          const cur = opMap.get(key) || {
            name: o.name, groupLabel: o.groupLabel || "", kind: o.kind, engine: o.engine,
            flops: 0, bytes: 0, time: 0,
            tCompute: 0, tVector: 0, tMem: 0, tFixed: 0,
            bottleneck: o.bottleneck, ai: o.ai, achieved: o.achieved,
            utilCompute: o.utilCompute, utilMem: o.utilMem,
            shapeText: o.shapeText, shapeRows: o.shapeRows, shape: o.shape
          };
          cur.flops += o.flops;
          cur.bytes += o.bytes;
          cur.time += o.time;
          cur.tCompute += o.tCompute;
          cur.tVector += o.tVector;
          cur.tMem += o.tMem;
          cur.tFixed += o.tFixed;
          cur.ai = cur.bytes > 0 ? cur.flops / cur.bytes : 0;
          cur.achieved = cur.time > 0 ? cur.flops / cur.time : 0;
          /* Vector 算子用 Vector 峰值作分母，与逐算子口径保持一致。 */
          const mergedPeak = o.engine === "vector"
            ? num(chip.vector, num(chip.bf16) / 16) * 1e12
            : chipPeak(chip, precKey) * 1e12;
          cur.utilCompute = cur.time > 0 ? cur.flops / cur.time / Math.max(1, mergedPeak) : 0;
          cur.utilMem = cur.time > 0 ? cur.bytes / cur.time / Math.max(1, num(chip.bw) * 1e9) : 0;
          opMap.set(key, cur);
        });
      });
      allOps = Array.from(opMap.values()).sort((a, b) => b.time - a.time);
    }

    const slo = {
      ttftMs: num(opt.sloTtft, 2000),
      tpotMs: num(opt.sloTpot, 50),
      ttftOk: ttft * 1000 <= num(opt.sloTtft, 2000),
      tpotOk: tpot * 1000 <= num(opt.sloTpot, 50),
      ttftP99Ok: ttftP99 * 1000 <= num(opt.sloTtft, 2000),
      tpotP99Ok: tpotP99 * 1000 <= num(opt.sloTpot, 50),
      /* ITL p99 必须用自己的 SLO 判定：tpotP99 = itlP99/expected，
       * 投机解码下会比 itlP99 小 expected 倍。旧代码把 ITL 徽标接到
       * tpotP99Ok 上，specK=5 时显示 94.82ms（超 50ms SLO）却判绿，
       * 凭空多出 6× 余量。 */
      itlP99Ok: itlP99 * 1000 <= num(opt.sloTpot, 50)
    };
    slo.ok = slo.ttftOk && slo.tpotOk;
    slo.okP99 = slo.ttftP99Ok && slo.tpotP99Ok;

    /* MoE expert capacity（vLLM expert capacity factor）：
     * 容量不足时超出部分 token 被丢弃/重路由，作为质量风险提示，不当作性能收益。 */
    const expertCapacityFactor = clamp(num(opt.expertCapacityFactor, 1), 0.1, 4);
    const epBalanceOn = !!opt.epBalance;
    const epParOpt = clamp(num(opt.epPar, 1.1), 1, 64);
    const moeDropRate = epBalanceOn
      ? clamp(1 - expertCapacityFactor / Math.max(1, epParOpt), 0, 0.9)
      : 0;
    const moeDebug = {
      epBalance: epBalanceOn, epPar: epParOpt, expertCapacityFactor,
      dropRate: moeDropRate
    };

    return {
      model, chip, precKey,
      par: { tp, pp, ep, dp, pcp: rp.pcp, dcp: rp.dcp, kvShard: rp.kvShard,
        cards, world: rp.world, epEnabled: rp.epEnabled },
      /* 分阶段实际使用的并行策略（未分阶段时与 par 相同），
       * 供算子分析 / 结构页 / 导出按阶段展示与核对。 */
      prefillPar: { tp: rpPrefill.tp, pp: rpPrefill.pp, dp: rpPrefill.dp,
        ep: rpPrefill.ep, pcp: rpPrefill.pcp, dcp: rpPrefill.dcp,
        kvShard: rpPrefill.kvShard, cards: rpPrefill.cards, world: rpPrefill.world },
      decodePar: { tp: rpDecode.tp, pp: rpDecode.pp, dp: rpDecode.dp,
        ep: rpDecode.ep, pcp: rpDecode.pcp, dcp: rpDecode.dcp,
        kvShard: rpDecode.kvShard, cards: rpDecode.cards, world: rpDecode.world }, wl,
      mode, spec, offloadFrac, h2dTime, prefixHit, prefixHitRaw,
      specK, specTreeWidth, specAlphaEff, draftRatio, draftTime, sampleTime, samplePasses,
      schedTime, schedDebug,
      tokenizerTime, tokenizerPerReq, tokenizerDebug: prefill.tokenizerDebug,
      /* Prefill 组成拆解所需的中间量（TTFT 拆解/扫描使用）。 */
      visionTime: visionBatch, visionPerReq, prefillEdge,
      prefillBodyPerStage, prefillChunkStepBody, prefillWorkTokens,
      /* Engram 按 stage 建模，单请求要串行穿过 pp 个 stage，故乘回 pp。 */
      engramTime: {
        prefill: (prefill.engramTime || 0) * ppStagesP,
        decode: (decode.engramTime || 0) * ppStagesD
      },
      supernode: { size: superSize, count: supernodes, attnDp, epActive: ep > 1 },
      commOpt: {
        precisionScale: clamp(num(opt.commPrecisionScale, 1), 0.25, 1),
        intraNodeMerge: opt.intraNodeMerge !== false,
        groupDedup: opt.groupDedup !== false,
        prefill: prefill.commDebug,
        decode: decode.commDebug
      },
      kernelOpt: {
        fuseOps: prefill.fuseOps,
        overlapComm: prefill.overlapComm,
        graphMode: prefill.graphMode,
        fusedCount: prefill.fusedCount,
        launchCount: prefill.launchCount
      },
      prefill, decode,
      /* 全模型 MFU / MBU（独立于逐算子 utilCompute 的口径校验）。 */
      mfuMbu: {
        prefill: (prefill && prefill.mfuMbu) || null,
        decode: (decode && decode.mfuMbu) || null
      },
      prefillTime, prefillPerReq, reqPerRank, decodeTime, ttft, tpot,
      ttftP99, itlP99, tpotP99, continuous, tokenBudget, chunkSize, prefillSteps, chunkStepTime,
      pdKv: {
        bytesGB: pdKvBytesGB,
        transferMs: pdKvTransferTime * 1000,
        bwGBps: kvConnectorBw,
        fixedUs: kvConnectorFixedUs,
        transferReqCap: pdTransferReqCap,
        ttftMs: pdTtft * 1000
      },
      pdTtft, pdCaps,
      queueDebug, moeDebug,
      userTps, throughput, tokensPerCard, cards, systemCards, instances,
      pure: {
        pUser, pThroughput, pPromptThroughput, pReqRate,
        dUser, dThroughput, dReqRate,
        mixedUser, mixedThroughput
      },
      capacity: capEff, capacityRaw: cap,
      bottleneck, dominant,
      ops: allOps,
      engineTime: {
        cube: prefill.engineTime.cube + decode.engineTime.cube,
        vector: prefill.engineTime.vector + decode.engineTime.vector,
        hbm: prefill.engineTime.hbm + decode.engineTime.hbm,
        cpu: (prefill.engineTime.cpu || 0) + (decode.engineTime.cpu || 0)
      },
      slo,
      feasible: capEff.feasible
    };
  }

  function parseRatio(str, defP, defD) {
    const m = String(str || "").match(/(\d+(?:\.\d+)?)\s*[:：]\s*(\d+(?:\.\d+)?)/);
    if (!m) return { p: defP, d: defD };
    const p = Math.max(0.01, Number(m[1]));
    const d = Math.max(0.01, Number(m[2]));
    return { p, d };
  }

  /* ---------------- 帕累托前沿 ---------------- */
  /* 帕累托前沿：在 (x, y) 上取非支配集，x、y 都是「越大越好」。
   * 两侧轴口径不同：
   *   Decode  ：x = 单用户输出速度、y = 每卡 output 吞吐 —— 真实权衡
   *   Prefill ：单用户 prompt 速度 / 每卡 prompt 吞吐 恒等于 TP×PP，
   *             两轴线性相关，前沿会退化为单点。因此 P 侧改用
   *             x = -TTFT（时延越小越好，取负号统一为越大越好）、y = 每卡 prompt 吞吐。
   * 这正是业界 P 实例选型的标准权衡：时延 vs 吞吐。 */
  /* 固定工作量下的 GPU-hours：总卡数 × 墙钟时间。
   * 系统吞吐 = 每卡吞吐 × 卡数，因此 cards × (tokens / 系统吞吐) / 3600
   * 可约简为 tokens / 每卡吞吐 / 3600，与卡数无关。 */
  function gpuHoursFor(workloadTokens, tokensPerCard) {
    const tpc = num(tokensPerCard, 0);
    const tokens = num(workloadTokens, 0);
    if (!(tpc > 0) || !(tokens > 0)) return null;
    return tokens / tpc / 3600;
  }

  function paretoFront(points, xOf, yOf) {
    const gx = xOf || (p => p.userTps);
    const gy = yOf || (p => p.tokensPerCard);
    const sorted = points.slice().sort((a, b) => gx(b) - gx(a));
    const front = [];
    let bestY = -Infinity;
    sorted.forEach(p => {
      const y = gy(p);
      // x 递减时，只保留 y 创新高的点（同 x 保留 y 更大的）
      if (y > bestY + 1e-9) {
        front.push(p);
        bestY = y;
      }
    });
    return front;
  }

  /**
   * 生成跨硬件候选部署组合并求帕累托前沿
   */
  /* 并行候选空间：
   *   MoE  → EP 寻优，TP 固定 1（专家并行优先，Attention 走 DP）
   *   Dense → TP 切分寻优，EP 固定 1
   */
  /**
   * 并行候选空间
   *   allowTpForMoE=false（帕累托默认）：MoE 固定 TP=1 只扫 EP，稠密固定 EP=1 只扫 TP
   *   allowTpForMoE=true（并行寻优）：MoE 允许 TP>1，用于长 prompt 下分摊注意力算力
   */
  /* 候选 Batch（单 DP 组）：1,2,4,8 之后按 +4 递增（最大步长 4）。
   * 大 Batch 段需要更细的粒度，否则吞吐/时延曲线的拐点会被跳过。
   * 实际扫描会按 HBM/Token Budget 容量上限截断，这里只是防止
   * 高 EP + PCP/DCP 组合把单组 Batch 推到无实际意义的量级。 */
  const BATCH_MAX_PER_DP = 512;

  function batchPerDpCandidates(maxPerDp) {
    const cap = Math.max(1, Math.min(BATCH_MAX_PER_DP,
      Math.round(num(maxPerDp, BATCH_MAX_PER_DP))));
    const out = [];
    [1, 2, 4, 8].forEach(b => { if (b <= cap) out.push(b); });
    for (let b = 12; b <= cap; b += 4) out.push(b);
    return out;
  }

  /* 寻优与 PD 枚举只需找到最优档位，不需要帕累托曲线那样的细粒度，
   * 继续使用粗候选以控制调用次数（这些函数每次渲染会被多次调用）。 */
  const BATCH_COARSE_CANDIDATES = [1, 2, 4, 8, 16, 32, 64, 128];
  function coarseBatchCandidates(maxPerDp) {
    const cap = Math.max(1, Math.round(num(maxPerDp, 128)));
    return BATCH_COARSE_CANDIDATES.filter(b => b <= cap);
  }

  /* EP 规模扫描的 Batch 候选：以「平均单卡 Batch」为牵引变量。
   * 先按 1/2/4/8/16/32 快速跨数量级，再以小步长向上试探到 HBM 上限，
   * 并显式补上容量上限本身（例如上限 34 时保留 34，而不是只到 32）。
   * 系统 Batch = 单卡 Batch × 总卡数（DP×PCP），因此大 EP 下可远超 2048。 */
  function scanBatchCandidates(maxPerDp) {
    const cap = Math.max(1, Math.min(BATCH_MAX_PER_DP, Math.round(num(maxPerDp, BATCH_MAX_PER_DP))));
    const out = [];
    [1, 2, 4, 8, 16, 32].forEach(b => { if (b <= cap) out.push(b); });
    for (let b = 40; b <= Math.min(cap, 128); b += 8) out.push(b);
    for (let b = 144; b <= cap; b += 16) out.push(b);
    if (out.length && out[out.length - 1] !== cap) out.push(cap);
    return out;
  }

  /* 帕累托细粒度扫描的实际上限：长上下文下前沿拐点通常出现在更小的
   * 单组 Batch（KV 容量先耗尽），继续扫到 512 只会放大候选空间而不改变
   * 前沿。短上下文才需要覆盖到更大的 Batch。 */
  function paretoBatchMax(wl) {
    const seq = num((wl || {}).promptLen, 0) + num((wl || {}).outputLen, 0);
    if (seq >= 131072) return 128;
    if (seq >= 65536) return 256;
    return BATCH_MAX_PER_DP;
  }

  /* EP 档位：EP 规模分析与总览帕累托共用同一组搜索范围。
   * 标准 DP 候选只有 2 的幂，48/96/144/160/192 这类档位需要显式补进候选空间。 */
  const EP_SIZES = [1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 144, 160, 192, 256];

  /* 并行寻优使用的「设计序列长度」：至少覆盖当前负载的上下文长度，
   * 同时不低于模型支持的最大序列长度（max_position_embeddings）。
   * 长上下文模型即使当前负载较短，也应把可服务全长序列的 CP 方案纳入候选，
   * 否则寻优只会给出当前短序列下的局部最优。 */
  function designSeqLen(model, wl) {
    const cur = Math.max(1, num((wl || {}).promptLen, 0) + num((wl || {}).outputLen, 0) / 2);
    /* 负载中显式配置了最大序列长度时优先使用（用户可覆盖模型默认值）。 */
    const maxPos = Math.max(0, num((wl || {}).maxSeqLen,
      num((model || {}).maxPos, 0)));
    return Math.max(cur, maxPos);
  }

  function parallelCandidates(model, chip, allowTpForMoE, wl, maxCards, useModelMaxSeq) {
    /* 卡数上限：总览帕累托默认 256（单实例候选空间剪枝），
     * 总卡数分析会传入 2048 以覆盖大集群。 */
    const cardCap = Math.max(1, Math.round(num(maxCards, 256)));
    // PP 受层数约束：每 stage 至少 2 层，且能整除总层数
    const ppCandidates = [1, 2, 4, 8].filter(pp =>
      pp <= 8 && model.layers % pp === 0 && model.layers / pp >= 2);
    const tpAll = [1, 2, 4, 8, 16, 32, 64]
      .filter(tp => tp <= Math.max(1, model.heads) && tp <= Math.max(1, model.kvHeads) * 8);
    /* Context Parallel 候选：PCP 增加卡数、DCP 复用 TP 组。
     * DCP 必须整除 TP（vLLM 约束），因此候选在循环内按 tp 过滤。
     * CP 只在长序列下有收益：按上下文长度限制候选规模，避免短序列
     * 把帕累托空间放大 16 倍。 */
    /* CP 候选按「设计序列长度」放开，而不是只看当前负载：
     * 并行寻优/PD 侧枚举传入 useModelMaxSeq=true 时把模型最大序列长度
     * 纳入（见 designSeqLen）；帕累托扫描仍按当前负载，避免候选空间膨胀。 */
    const ctxLen = useModelMaxSeq ? designSeqLen(model, wl)
      : Math.max(1, num((wl || {}).promptLen, 0) + num((wl || {}).outputLen, 0) / 2);
    const cpMax = ctxLen >= 32768 ? 8 : ctxLen >= 16384 ? 4 : ctxLen >= 8192 ? 2 : 1;
    const pcpCandidates = [1, 2, 4, 8].filter(x => x <= cpMax);
    const dcpCandidates = [1, 2, 4].filter(x => x <= cpMax);
    /* vLLM 语义下 EP 由 TP×DP 决定，因此候选空间扫的是 DP（而非 EP）。
     * 世界规模 = TP × PP × DP，EP = min(TP×DP, nRouted)。 */
    if (model.isMoE) {
      /* DP 上限由「专家数」与「卡数预算」共同决定，不再额外乘超节点规模：
       * DP > nRouted 时 EP 饱和（EP = min(TP×DP, nRouted)），多出的 DP 组
       * 只是复制专家权重、各处理自己的请求，物理上完全可行。
       * 卡数上限由调用方的 tp×pp×dp ≤ cardCap 约束负责。 */
      const dpCandidates = [1, 2, 4, 8, 16, 32, 64, 128, 256]
        .filter(d => d <= Math.max(1, model.nRouted) && d <= cardCap);
      /* 长 prompt 下 attention 是算力瓶颈，需 TP 分摊注意力头，
       * 因此寻优允许 TP>1；帕累托默认 TP=1（纯 DP/EP 扩展）。 */
      /* DCP 需要 TP 组承载 KV 序列分片，因此 Pareto 也保留小规模 TP 候选；
       * 纯 EP 扩展仍由 DP 承担。 */
      const tpCandidates = allowTpForMoE ? tpAll : [1, 2, 4].filter(tp => tpAll.includes(tp));
      return { tpCandidates, dpCandidates, ppCandidates, pcpCandidates, dcpCandidates };
    }
    return { tpCandidates: tpAll, dpCandidates: [1], ppCandidates, pcpCandidates, dcpCandidates };
  }

  /**
   * 并行寻优：在候选空间内挑选推荐部署
   *   phase = "mixed"（默认）：满足 TTFT/TPOT 双 SLO 下系统吞吐最大
   *   phase = "prefill"（P 侧）：满足 TTFT SLO 下 prompt 吞吐最大
   *   phase = "decode"（D 侧）：满足 TPOT SLO 下 output 吞吐最大
   * MoE 允许 TP>1 与 EP 混合；稠密模型 EP 固定 1。
   */
  function recommendParallel(model, chip, precKey, wl, options, phase) {
    const ph = phase || "mixed";
    const maxCards = Math.max(1, Math.round(num(options && options.maxCards, 256)));
    const { tpCandidates, dpCandidates, ppCandidates, pcpCandidates, dcpCandidates }
      = parallelCandidates(model, chip, true, wl, maxCards, true);
    let best = null;
    tpCandidates.forEach(tp => {
      ppCandidates.forEach(pp => {
        if (tp * pp > 64) return;
        dpCandidates.forEach(dp => {
          pcpCandidates.forEach(pcp => {
          dcpCandidates.forEach(dcp => {
          if (tp % dcp !== 0) return;             // DCP 必须整除 TP
          /* PCP/DCP 分别针对 prefill/decode，通常单独启用；
           * 仅保留 pcp==dcp 的对称组合，避免无效的 4×4 交叉遍历。 */
          if (pcp > 1 && dcp > 1 && pcp !== dcp) return;
          if (tp * pp * dp * pcp > maxCards) return;   // PCP 增加卡数
          /* 种子估算：batch=dp（每组 1 个请求）时的 HBM/Token Budget 容量上限。
           * 用它把「单 DP 组 Batch」截断到真正可行的范围，避免对高 DP 组合
           * 枚举到无意义的大 Batch。 */
          let seed;
          try {
            seed = estimate(model, chip, precKey, { tp, pp, dp, pcp, dcp },
              Object.assign({}, wl, { batchPerDp: 1, batch: dp }),
              Object.assign({}, options, { mode: "mixed", fast: true }));
          } catch (e) { return; }
          if (!seed || !seed.feasible) return;
          const hbmCapPerDp = Math.floor(
            num(seed.capacity.maxBatchByKv, BATCH_MAX_PER_DP) / Math.max(1, dp));
          if (hbmCapPerDp < 1) return;
          /* 容量硬约束：单个 DP 组必须至少放得下一整条最长序列。
           * maxBatchByMaxSeq 按 max(当前负载, maxSeqLen) 反解总 batch，
           * 每个 DP 组一条 → 要求 ≥ DP。 */
          if (num(seed.capacity.maxBatchByMaxSeq, 0) < dp) return;
          const batchCandidates = coarseBatchCandidates(hbmCapPerDp);
          /* 候选是「单 DP 组 Batch」，总 Batch = 单组 × DP 组数。
           * Batch 单调增大，一旦 HBM 不足，后续更大的 Batch 也必然不可行，
           * 因此遇到不可行即停止该并行组合的 Batch 扫描。 */
          let stopBatch = false;
          batchCandidates.forEach(batchPerDp => {
            if (stopBatch) return;
            const par = { tp, pp, dp, pcp, dcp };
            const batch = batchPerDp * dp;
            const w = Object.assign({}, wl, { batchPerDp, batch });
            let r;
            try {
              r = estimate(model, chip, precKey, par, w,
                Object.assign({}, options, { mode: "mixed", fast: true }));
            } catch (e) { stopBatch = true; return; }
            if (!r.feasible) { stopBatch = true; return; }
            if (!Number.isFinite(r.tokensPerCard) || r.tokensPerCard <= 0) return;
            /* SLO 按阶段分别判定：
             *   P 侧看首 token 时延（TTFT 含一次 decode 步），D 侧看每 token 时延 */
            if (ph === "prefill" && !r.slo.ttftOk) return;
            if (ph === "decode" && !r.slo.tpotOk) return;
            if (ph === "mixed" && !r.slo.ok) return;
            const cards = r.par.cards;
            const pTpc = r.pure.pPromptThroughput / cards;
            const dTpc = r.pure.dThroughput / cards;
            /* 目标函数：在满足 SLO 的前提下最大化**每卡吞吐**（tokens/s/卡）。
             *
             * 为什么不是最大化系统吞吐：系统吞吐随卡数近似线性增长，纯吞吐目标
             * 会无脑选最大卡数（永远 256 卡），这不是容量规划想要的答案。
             * 容量规划关心的是「单位算力的产出」，即每卡吞吐；它会在
             * 「并行收益」与「通信/开销增长」之间形成真实的极值点。
             * 系统吞吐作为并列时的次级键（同每卡效率下取更大的绝对产能）。 */
            const tpc = ph === "prefill" ? pTpc : ph === "decode" ? dTpc : r.tokensPerCard;
            const sysThr = ph === "prefill" ? r.pure.pPromptThroughput
              : ph === "decode" ? r.pure.dThroughput : r.throughput;
            const better = !best
              || tpc > best.score * (1 + 1e-6)
              || (Math.abs(tpc - best.score) <= best.score * 1e-6 && sysThr > best.throughput);
            if (better) {
              best = {
                score: tpc, tp, pp, dp, pcp, dcp, ep: r.par.ep, batch, batchPerDp, cards, phase: ph,
                tokensPerCard: tpc,
                userTps: ph === "prefill" ? r.pure.pUser : ph === "decode" ? r.pure.dUser : r.userTps,
                throughput: sysThr,
                ttft: r.ttft,
                tpot: r.tpot
              };
            }
          });
          });
          });
        });
      });
    });
    return best;
  }

  /* ================= PD 配比寻优 =================
   * 在总卡数内枚举 P:D，每一侧在分到的卡数内独立寻优「并行策略 × 实例数」，
   * 再按请求/秒（QPS）对齐两侧能力。 */
  const sideConfigCache = new Map();

  /* 芯片规格指纹：缓存 key 必须包含规格，否则编辑同 id 芯片后会复用旧候选。 */
  function chipSpecKey(c) {
    if (!c) return "";
    return [
      c.bf16, c.fp8, c.fp4, c.vector, c.bw, c.capacity, c.l2Capacity, c.l2Bw,
      c.l2Eff, c.memEffStream, c.vendor, c.cores, c.launchUs,
      c.scaleUp, c.scaleOut, c.supernodeSize, c.h2d,
      c.computeEff, c.memEff, c.commEff, c.collUs, c.soExtraUs,
      c.attnKernelEff, c.mlaKernelEff,
      JSON.stringify(c.kindFloorUs || null), c.mmaFloorUs,
      chipKernelFloorUs(c),
      c.commBidirectional === false ? 0 : 1
    ].join(",");
  }

  /* 枚举某一侧所有可行「单实例」配置，并记录每实例 QPS。
   * 与卡数预算解耦：同一份配置列表可复用于所有 P:D 档位，
   * 预算只影响「能放几个实例」，避免每个配比重复枚举。 */
  function enumerateSideConfigs(model, chip, precKey, wl, options, phase) {
    const maxBudget = Math.max(1, Math.round(num(
      options && options.totalCards,
      resolveParallel(model, (options && options.par) || {}).cards
    )));
    const precKeyStr = typeof precKey === "string" ? precKey : JSON.stringify(precKey || {});
    const key = [
      model.name, chip.id, chipSpecKey(chip), precKeyStr, phase, maxBudget,
      wl.promptLen, wl.outputLen, wl.prefixHit, wl.blockSize, model.maxPos, wl.maxSeqLen,
      JSON.stringify(options || {})
    ].join("|");
    if (sideConfigCache.has(key)) return sideConfigCache.get(key);

    const { tpCandidates, dpCandidates, ppCandidates, pcpCandidates, dcpCandidates }
      = parallelCandidates(model, chip, true, wl, maxBudget, true);
    /* 短序列不遍历 CP，避免候选空间爆炸；设计序列长度（含模型 maxPos）
     * 达到长上下文档位才启用 PCP/DCP。 */
    const useCp = designSeqLen(model, wl) >= 32768;
    const pcps = useCp ? pcpCandidates : [1];
    const dcps = useCp ? dcpCandidates : [1];
    const mode = phase === "prefill" ? "prefill" : "decode";
    const configs = [];

    tpCandidates.forEach(tp => {
      ppCandidates.forEach(pp => {
        if (tp * pp > maxBudget) return;
        dpCandidates.forEach(dp => {
          pcps.forEach(pcp => {
            dcps.forEach(dcp => {
              if (tp % dcp !== 0) return;
              if (pcp > 1 && dcp > 1 && pcp !== dcp) return;
              const instCards = tp * pp * dp * pcp;
              if (instCards > maxBudget) return;
              /* 种子估算该并行组合的容量上限（总 Batch，含 HBM 与 Token Budget），
             * 换算成单组 Batch。 */
              let seed;
              try {
                seed = estimate(model, chip, precKey, { tp, pp, dp, pcp, dcp },
                  Object.assign({}, wl, { batchPerDp: 1, batch: dp }),
                  Object.assign({}, options, { mode, fast: true }));
              } catch (e) { return; }
              if (!seed || !seed.feasible) return;
              const hbmCapPerDp = Math.floor(
                num(seed.capacity.maxBatchByKv, BATCH_MAX_PER_DP) / Math.max(1, dp));
              if (hbmCapPerDp < 1) return;
              /* 单个 DP 组至少要能放下一整条最长序列（与寻优同一容量约束）。 */
              if (num(seed.capacity.maxBatchByMaxSeq, 0) < dp) return;
              const batches = coarseBatchCandidates(hbmCapPerDp);
              let stopBatch = false;
              batches.forEach(batchPerDp => {
                if (stopBatch) return;
                const batch = batchPerDp * dp;
                const w = Object.assign({}, wl, { batchPerDp, batch });
                let r;
                try {
                  r = estimate(model, chip, precKey, { tp, pp, dp, pcp, dcp }, w,
                    Object.assign({}, options, { mode, fast: true }));
                } catch (e) { stopBatch = true; return; }
                if (!r.feasible) { stopBatch = true; return; }
                if (phase === "prefill" && !r.slo.ttftOk) return;
                if (phase === "decode" && !r.slo.tpotOk) return;
                const perQps = phase === "prefill" ? r.pure.pReqRate : r.pure.dReqRate;
                if (!Number.isFinite(perQps) || perQps <= 0) return;
                configs.push({
                  phase, perQps, instCards,
                  tp, pp, dp, pcp, dcp, batch, batchPerDp,
                  userTps: phase === "prefill" ? r.pure.pUser : r.pure.dUser,
                  ttft: r.ttft, tpot: r.tpot, decodeTime: r.decodeTime,
                  prefillPerReq: r.prefillPerReq,
                  pdKv: r.pdKv || null
                });
              });
            });
          });
        });
      });
    });

    /* 缓存无上限会随参数调整持续增长，超过阈值直接清空。 */
    if (sideConfigCache.size > 64) sideConfigCache.clear();
    sideConfigCache.set(key, configs);
    return configs;
  }

  /* 给定总卡数与 P:D 比例，选择两侧最优部署并计算系统能力。
   * 主评估、PD 配比页、总卡数页共用此函数，保证三处口径一致：
   *   系统 QPS = min(P 计算 QPS, D 计算 QPS, KV 连接器 QPS)
   *   系统 TTFT = P 单请求 Prefill + KV 传输 + D 首 token Decode
   */
  function evaluatePdRatio(pConfigs, dConfigs, total, ratio, outTokens, sloTtft) {
    const pCards = Math.min(total - 1, Math.max(1, Math.round(total * ratio.p / (ratio.p + ratio.d))));
    const dCards = Math.max(1, total - pCards);
    const pOpt = bestSideFromConfigs(pConfigs, pCards);
    const dOpt = bestSideFromConfigs(dConfigs, dCards);
    return assemblePdResult(pOpt, dOpt, total, ratio, pCards, dCards, outTokens, sloTtft);
  }

  /* 由两侧部署拼出系统级 PD 结果（QPS / TTFT / 瓶颈）。
   * 自动寻优与手动指定共用，避免两处口径漂移。 */
  function assemblePdResult(pOpt, dOpt, total, ratio, pCards, dCards, outTokens, sloTtft) {
    const pQps = pOpt ? pOpt.qps : 0;
    const dQps = dOpt ? dOpt.qps : 0;
    const transferMs = pOpt && pOpt.pdKv ? pOpt.pdKv.transferMs : 0;
    /* 连接器按单卡连接率建模：该侧能力 = 分到卡数 × 单卡连接率。
     * 两侧配置的 KV 分片可能不同，分别计算后取较小的一侧作为系统连接上限。 */
    const pConnRate = pOpt && pOpt.pdKv ? pOpt.pdKv.transferReqCap : Infinity;
    const dConnRate = dOpt && dOpt.pdKv ? dOpt.pdKv.transferReqCap : Infinity;
    const pConnQps = pOpt ? pOpt.effCards * pConnRate : 0;
    const dConnQps = dOpt ? dOpt.effCards * dConnRate : 0;
    const connCap = Math.min(pConnQps, dConnQps);
    const qps = Math.min(pQps, dQps, connCap);
    const prefillPerReq = pOpt && pOpt.prefillPerReq != null ? pOpt.prefillPerReq : 0;
    /* 首 token 必须取完整的一步 decodeTime，而不是摊薄后的 tpot
     * （tpot = decodeTime / expected；投机解码下会少算 expected 倍）。 */
    const pdTtft = prefillPerReq + transferMs / 1000
      + (dOpt ? num(dOpt.decodeTime, dOpt.tpot) : 0);
    const ttftOk = pdTtft * 1000 <= sloTtft;
    const bottleneck = qps <= 0 ? "—"
      : Math.abs(connCap - qps) <= Math.max(1e-9, Math.abs(qps) * 1e-9) ? "KV 连接器"
        : Math.abs(pQps - dQps) <= Math.max(1e-9, Math.max(pQps, dQps) * 1e-9) ? "均衡"
          : pQps < dQps ? "Prefill" : "Decode";
    return {
      p: ratio.p, d: ratio.d, total, pCards, dCards, pOpt, dOpt, pQps, dQps,
      qps, connCap, pConnQps, dConnQps, transferMs, pdTtft, ttftOk,
      throughput: qps * outTokens,
      perCard: total > 0 ? qps * outTokens / total : 0,
      feasible: !!(pOpt && dOpt && qps > 0 && ttftOk),
      bottleneck
    };
  }

  /**
   * 手动指定 P / D 各自的并行策略与卡数（PD 分离）。
   * pPar / dPar：各自的 { tp, pp, dp, pcp, dcp }；
   * pCardBudget / dCardBudget：各自分到的卡数。
   * 两侧各自按「单实例卡数」部署整数个实例，再按 QPS 对齐，
   * 口径与 evaluatePdRatio 完全一致。用于 P、D 策略不同的 PD 方案。
   */
  function evaluatePdDeployment(model, chipP, chipD, precKey, wl, options, pPar, dPar,
    pCardBudget, dCardBudget) {
    const opts = options || {};
    const outTokens = Math.max(1, num(wl.outputLen, 1));
    const sloTtft = num(opts.sloTtft, 2000);
    const build = (chip, par, cardBudget, phase) => {
      const rp = resolveParallel(model, par || {});
      const instCards = rp.cards;
      const instances = Math.floor(Math.max(1, Math.round(num(cardBudget, instCards))) / instCards);
      if (instances < 1) return null;
      /* 两侧 DP 可能不同：总 Batch = 单 DP 组 Batch × 该侧 DP。
       * 输入框给的是「单 DP 组 Batch」，手动策略换 DP 后必须按该侧 DP 重算，
       * 否则 D 侧 DP 改小仍沿用全局 Batch，会高估单实例负载。 */
      const batchPerDp = Math.max(1, num(wl && wl.batchPerDp,
        Math.max(1, Math.round(num(wl && wl.batch, 1) / Math.max(1, rp.dp)))));
      const wlSide = Object.assign({}, wl, { batchPerDp, batch: batchPerDp * Math.max(1, rp.dp) });
      let r;
      try {
        r = estimate(model, chip, precKey, par || {}, wlSide,
          Object.assign({}, opts, { mode: phase === "prefill" ? "prefill" : "decode" }));
      } catch (e) { return null; }
      if (!r || !r.feasible) return null;
      const perQps = phase === "prefill" ? r.pure.pReqRate : r.pure.dReqRate;
      const sloOk = phase === "prefill" ? r.slo.ttftOk : r.slo.tpotOk;
      if (!sloOk || !Number.isFinite(perQps) || perQps <= 0) return null;
      return {
        phase, perQps, instCards, instances,
        effCards: instCards * instances, qps: perQps * instances,
        tp: rp.tp, pp: rp.pp, dp: rp.dp, pcp: rp.pcp, dcp: rp.dcp,
        batch: r.wl.batch, batchPerDp: r.wl.batchPerDp,
        userTps: phase === "prefill" ? r.pure.pUser : r.pure.dUser,
        ttft: r.ttft, tpot: r.tpot, decodeTime: r.decodeTime,
        prefillPerReq: r.prefillPerReq, pdKv: r.pdKv || null
      };
    };
    const pCards = Math.max(1, Math.round(num(pCardBudget, 1)));
    const dCards = Math.max(1, Math.round(num(dCardBudget, 1)));
    const pOpt = build(chipP, pPar, pCards, "prefill");
    const dOpt = build(chipD, dPar, dCards, "decode");
    const total = pCards + dCards;
    return assemblePdResult(pOpt, dOpt, total, { p: pCards, d: dCards },
      pCards, dCards, outTokens, sloTtft);
  }

  /**
   * PD 配比寻优：在总卡数内枚举 P:D，两侧分别寻优并行策略与实例数，
   * 再按 QPS 对齐（系统 QPS = min(P QPS, D QPS, KV 连接器)）。
   * chipP / chipD 可不同，用于异构 PD（P 侧与 D 侧使用不同设备）。
   * ratios: [{p, d}, ...]；options.totalCards 为总卡数预算。
   */
  function sweepPdRatio(model, chipP, chipD, precKey, wl, options, ratios) {
    const basePar = (options && options.par) || {};
    const total = Math.max(2, Math.round(num(
      options && options.totalCards,
      resolveParallel(model, basePar).cards
    )));
    const opts = Object.assign({}, options, { totalCards: total });
    const pConfigs = enumerateSideConfigs(model, chipP, precKey, wl, opts, "prefill");
    const dConfigs = enumerateSideConfigs(model, chipD, precKey, wl, opts, "decode");
    const outTokens = Math.max(1, num(wl.outputLen, 1));
    const sloTtft = num(opts.sloTtft, 2000);
    return (ratios || []).map(r => Object.assign(
      { chipP: chipP.id, chipD: chipD.id },
      evaluatePdRatio(pConfigs, dConfigs, total, r, outTokens, sloTtft)
    ));
  }

  /* 总卡数扫描的 P:D 比例候选：覆盖 1:16 ~ 16:1，
   * 每档按比例换算成 P 卡数 / D 卡数，再在各自卡数内独立寻优。 */
  const PD_RATIO_CANDIDATES = [
    { p: 1, d: 16 }, { p: 1, d: 8 }, { p: 1, d: 4 }, { p: 1, d: 3 },
    { p: 1, d: 2 }, { p: 2, d: 3 }, { p: 1, d: 1 }, { p: 3, d: 2 },
    { p: 2, d: 1 }, { p: 3, d: 1 }, { p: 4, d: 1 }, { p: 8, d: 1 },
    { p: 16, d: 1 }
  ];

  /* 在预枚举的候选集中，为给定卡数预算挑选 QPS 最大的部署。 */
  function bestSideFromConfigs(configs, cardBudget) {
    let best = null;
    for (let i = 0; i < configs.length; i++) {
      const c = configs[i];
      if (c.instCards > cardBudget) continue;
      const instances = Math.floor(cardBudget / c.instCards);
      if (instances < 1) continue;
      const qps = c.perQps * instances;
      const effCards = c.instCards * instances;
      if (!best || qps > best.qps * (1 + 1e-9)
          || (Math.abs(qps - best.qps) <= best.qps * 1e-9 && effCards > best.effCards)) {
        best = Object.assign({}, c, { cardBudget, qps, instances, effCards });
      }
    }
    return best;
  }

  /**
   * 总卡数影响分析：总卡数 N = P 卡数 + D 卡数，P/D 两侧各自寻优
   * （TP/PP/DP/PCP/DCP × Batch × 实例数），系统 QPS = min(P QPS, D QPS)，
   * 平均单卡吞吐 = 系统 output 吞吐 / N。
   * 少量卡放不下时，调用方可把 budgets 扩展到 2048。
   */
  function sweepTotalCards(model, chipP, chipD, precKey, wl, options, budgets) {
    const opts = options || {};
    const list = (budgets && budgets.length ? budgets : [8, 16, 32, 64, 128, 256, 512, 1024])
      .map(x => Math.max(2, Math.round(num(x, 0))))
      .filter((x, i, a) => x > 0 && a.indexOf(x) === i)
      .sort((a, b) => a - b);
    const maxBudget = Math.max.apply(null, list);
    /* 候选集只枚举一次：用最大预算生成，之后按各档卡数过滤，
     * 避免每个 N 都重新跑一遍完整候选空间。
     * chipP / chipD 可不同，用于异构 PD。 */
    const enumOpts = Object.assign({}, opts, { totalCards: maxBudget });
    const pConfigs = enumerateSideConfigs(model, chipP, precKey, wl, enumOpts, "prefill");
    const dConfigs = enumerateSideConfigs(model, chipD, precKey, wl, enumOpts, "decode");
    const ratios = opts.pdRatios || PD_RATIO_CANDIDATES;
    const outTokens = Math.max(1, num(wl.outputLen, 1));
    const sloTtft = num(opts.sloTtft, 2000);

    return list.map(total => {
      let best = null;
      ratios.forEach(r => {
        const cand = evaluatePdRatio(pConfigs, dConfigs, total, r, outTokens, sloTtft);
        /* 先保证 TTFT/容量可行，再在可行档中取 QPS 最大。 */
        if (!best
            || (cand.feasible && !best.feasible)
            || (cand.feasible === best.feasible && cand.qps > best.qps * (1 + 1e-9))) {
          best = cand;
        }
      });
      const feasible = !!(best && best.feasible);
      const throughput = feasible ? best.throughput : 0;
      const perCard = total > 0 ? throughput / total : 0;
      const gpuBudget = num(opts.gpuHoursBudget, 0);
      const gpuHours = gpuHoursFor(num(opts.workloadTokens, 0), perCard);
      return Object.assign({}, best || {}, {
        total, feasible, throughput,
        chipP: chipP.id, chipD: chipD.id,
        perCard,
        gpuHours,
        withinGpuBudget: gpuBudget > 0 && gpuHours != null
          ? gpuHours <= gpuBudget * (1 + 1e-9) : null,
        bottleneck: best ? best.bottleneck : "—"
      });
    });
  }

  /**
   * 生成跨硬件候选部署组合，并按 Prefill / Decode 分别求帕累托前沿。
   *   Prefill 侧：横轴单用户 prompt 速度（prompt tok/s/user），纵轴每卡 prompt 吞吐
   *   Decode  侧：横轴单用户输出速度（output tok/s/user），纵轴每卡 output 吞吐
   * 两侧共用同一组部署组合（TP/PP/EP/Batch），仅指标口径与 SLO 不同，
   * 因此可分别用于 P 侧与 D 侧独立寻优。
   */
  function buildPareto(models, chips, precKey, basePar, wl, options) {
    const buckets = { prefill: [], decode: [] };
    /* 所有帕累托共用同一套「部署」候选空间（TP/PP/DP/PCP/DCP），
     * 但 Batch 粒度分两档：总览用细粒度 batchPerDpCandidates；
     * 规格/序列/EP 等批量扫描传 batchFine:false，用 coarseBatchCandidates
     * 控制调用次数。因此扫描页的基准前沿与总览前沿在 Batch 粒度上可能不同，
     * 不能逐点对齐，只能做趋势/量级对照。
     * 默认 256 卡剪枝；总卡数分析等大集群场景可通过 options.maxCards 放宽。 */
    const maxCards = Math.max(1, Math.round(num(options && options.maxCards, 256)));
    /* GPU-hours 约束：给定固定工作量（token 数）与预算，过滤超预算的部署点。
     * 未提供 workloadTokens 或预算时不过滤，保持向后兼容。 */
    const gpuBudget = num(options && options.gpuHoursBudget, 0);
    const workloadTokens = num(options && options.workloadTokens, 0);
    const applyGpuBudget = gpuBudget > 0 && workloadTokens > 0;

    chips.forEach(chip => {
      /* 序列长度扫描：chip.wlOverride 覆盖该条曲线的负载（如 promptLen），
       * 用于在同一张图上对比不同上下文长度下的帕累托前沿。 */
      const chipWl = chip.wlOverride ? Object.assign({}, wl, chip.wlOverride) : wl;
      /* EP 规模扫描：chip.optOverride 覆盖该条曲线的评估选项，
       * 用于按 EP 档位注入不同的负载峰均比（来自 EPLB 分析结果）。 */
      const chipOpt = chip.optOverride ? Object.assign({}, options, chip.optOverride) : options;
      // 帕累托：MoE 以 DP/EP 扩展为主，同时保留小规模 TP 以承载 DCP；稠密扫 TP
      const { tpCandidates, dpCandidates, ppCandidates, pcpCandidates, dcpCandidates }
        = parallelCandidates(models, chip, false, chipWl, maxCards);
      /* EP 规模扫描：chip.epTarget 固定该条曲线的专家并行度。
       * EP 由 TP×DP 派生，因此只保留 min(TP×DP, nRouted) 等于目标值的候选；
       * 其余维度（PP/PCP/DCP/Batch）仍完整扫描，保证曲线内部可比。
       * 总览帕累托没有 epTarget，则按 EP_SIZES 补全同样的档位，使两条链路的
       * EP 搜索范围一致（否则只能扫到 2 的幂，漏掉 48/96/144/160/192）。 */
      const epTarget = chip.epTarget ? Math.max(1, Math.round(num(chip.epTarget, 0))) : 0;
      if (models.isMoE) {
        const nRouted = Math.max(1, models.nRouted);
        const epTargets = epTarget ? [epTarget] : EP_SIZES.filter(e => e <= nRouted);
        epTargets.forEach(e => {
          tpCandidates.forEach(tp => {
            if (e % tp !== 0) return;
            const dp = e / tp;
            if (dp >= 1 && dp <= nRouted && !dpCandidates.includes(dp)) dpCandidates.push(dp);
          });
        });
        dpCandidates.sort((a, b) => a - b);
      }

      tpCandidates.forEach(tp => {
        ppCandidates.forEach(pp => {
          if (tp * pp > 64) return;
          dpCandidates.forEach(dp => {
            if (epTarget && Math.min(tp * dp, Math.max(1, models.nRouted)) !== epTarget) return;
            pcpCandidates.forEach(pcp => {
            dcpCandidates.forEach(dcp => {
            if (tp % dcp !== 0) return;             // DCP 必须整除 TP
            if (pcp > 1 && dcp > 1 && pcp !== dcp) return;
            if (tp * pp * dp * pcp > maxCards) return;   // PCP 增加卡数
            /* 种子估算该并行组合的容量上限（总 Batch，含 HBM 与 Token Budget），
             * 换算成单组 Batch。
             * 帕累托需要覆盖到容量边界，但不应枚举边界之外的大 Batch。 */
            let seed;
            try {
              seed = estimate(models, chip, precKey, { tp, pp, dp, pcp, dcp },
                Object.assign({}, chipWl, { batchPerDp: 1, batch: dp }),
                Object.assign({}, chipOpt, { mode: "mixed", fast: true }));
            } catch (e) { return; }
            if (!seed || !seed.feasible) return;
            /* maxBatchByKv 是整实例（dp×pcp 张卡）的总 batch 容量，
             * 除以 dp 得到「单 DP 组」容量，除以 dp×pcp 才是「平均单卡」容量。 */
            const hbmCapPerDp = Math.floor(
              num(seed.capacity.maxBatchByKv, BATCH_MAX_PER_DP) / Math.max(1, dp));
            const hbmCapPerCard = Math.floor(
              num(seed.capacity.maxBatchByKv, BATCH_MAX_PER_DP) / Math.max(1, dp * pcp));
            if (hbmCapPerDp < 1 || hbmCapPerCard < 1) return;
            /* 规格/序列/EP 等批量扫描调用方会传 batchFine:false，
             * 用粗候选控制耗时；总览帕累托保持步长 4 的细粒度。
             * EP 规模扫描以「平均单卡 Batch」为牵引变量：先在单卡维度上
             * 生成候选，再换算回单 DP 组（×PCP）。这样系统 Batch =
             * 单卡 Batch × 总卡数，可随 DP/PCP 增加突破 2048。 */
            let batchCandidates;
            if (epTarget) {
              batchCandidates = scanBatchCandidates(hbmCapPerCard).map(b => b * pcp);
            } else if (chipOpt && chipOpt.batchFine === false) {
              batchCandidates = coarseBatchCandidates(hbmCapPerDp);
            } else {
              batchCandidates = batchPerDpCandidates(Math.min(hbmCapPerDp, paretoBatchMax(chipWl)));
            }
            /* 候选是「单 DP 组 Batch」，总 Batch = 单组 × DP 组数。
             * HBM 不足后更大的 Batch 不再可行，直接停止该组合的扫描。 */
            let stopBatch = false;
            batchCandidates.forEach(batchPerDp => {
              if (stopBatch) return;
              const par = { tp, pp, dp, pcp, dcp };
              const batch = batchPerDp * dp;
              const w = Object.assign({}, chipWl, { batchPerDp, batch });
              let r;
              try {
                r = estimate(models, chip, precKey, par, w,
                Object.assign({}, chipOpt, { mode: "mixed", fast: true }));
              } catch (e) { stopBatch = true; return; }
              if (!r.feasible) { stopBatch = true; return; }
              const cards = r.par.cards;
              const base = {
                chipId: chip.id,
                chipName: chip.name,
                color: chip.color || "#4f8cff",
                tp, pp, dp, pcp, dcp, ep: r.par.ep, batch, batchPerDp, cards,
                supernodes: r.supernode.count,
                ttft: r.ttft,
                tpot: r.tpot,
                kvGB: r.capacity.kvGB,
                /* 单请求单卡 KV（不含 attnDp 的请求分摊），与 maxBatch（总 batch）配套。 */
                kvPerSeqGB: r.capacity.kvPerTokenReqKB / 1024 / 1024 * (w.promptLen + w.outputLen),
                maxBatch: r.capacity.maxBatchByKv,
                slo: r.slo
              };
              const pTpc = r.pure.pPromptThroughput / cards;
              const dTpc = r.pure.dThroughput / cards;
              if (Number.isFinite(r.pure.pUser) && r.pure.pUser > 0 && Number.isFinite(pTpc) && pTpc > 0) {
                buckets.prefill.push(Object.assign({}, base, {
                  userTps: r.pure.pUser,
                  tokensPerCard: pTpc,
                  throughput: r.pure.pPromptThroughput,
                  /* P 侧帕累托轴：x = -TTFT（时延越小越好，取负统一为越大越好），
                   * y = 每卡 prompt 吞吐。因为 pUser/pTpc ≡ TP×PP，用速度作轴会退化。 */
                  px: -r.ttft * 1000,
                  py: pTpc,
                  xUnit: "ms",
                  xIsLatency: true
                }));
              }
              if (Number.isFinite(r.pure.dUser) && r.pure.dUser > 0 && Number.isFinite(dTpc) && dTpc > 0) {
                buckets.decode.push(Object.assign({}, base, {
                  userTps: r.pure.dUser,
                  tokensPerCard: dTpc,
                  throughput: r.pure.dThroughput,
                  px: r.pure.dUser,
                  py: dTpc,
                  xUnit: "tok/s/user",
                  xIsLatency: false
                }));
              }
            });
            });
            });
          });
        });
      });
    });

    const buildFronts = points => {
      if (applyGpuBudget) {
        points.forEach(p => {
          p.gpuHours = gpuHoursFor(workloadTokens, p.tokensPerCard);
          p.withinGpuBudget = p.gpuHours != null && p.gpuHours <= gpuBudget * (1 + 1e-9);
        });
        points = points.filter(p => p.withinGpuBudget);
      }
      const byChip = {};
      chips.forEach(c => { byChip[c.id] = []; });
      points.forEach(p => byChip[p.chipId].push(p));
      const xOf = p => (p.px != null ? p.px : p.userTps);
      const yOf = p => (p.py != null ? p.py : p.tokensPerCard);
      const chipFronts = {};
      Object.keys(byChip).forEach(id => { chipFronts[id] = paretoFront(byChip[id], xOf, yOf); });
      return { points, chipFronts, globalFront: paretoFront(points, xOf, yOf) };
    };

    const prefill = buildFronts(buckets.prefill);
    const decode = buildFronts(buckets.decode);
    // 顶层字段保持为 Decode 侧（历史行为：默认按 Decode 口径比较）
    return {
      points: decode.points,
      chipFronts: decode.chipFronts,
      globalFront: decode.globalFront,
      prefill, decode
    };
  }

  /* ---------------- 序列长度 / 并发扫描 ---------------- */
  function sweepSeq(model, chip, precKey, par, wl, options, lengths) {
    return lengths.map(L => {
      const w = Object.assign({}, wl, { promptLen: L });
      let r;
      try { r = estimate(model, chip, precKey, par, w, options); }
      catch (e) { return { x: L, ttft: 0, tpot: 0, userTps: 0, tokensPerCard: 0, feasible: false }; }
      return {
        x: L, ttft: r.ttft * 1000, tpot: r.tpot * 1000,
        userTps: r.userTps, tokensPerCard: r.tokensPerCard,
        feasible: r.feasible
      };
    });
  }

  /* batches 为「单 DP 组 Batch」；总 Batch = 单组 × DP 组数。
   * 记录首个 HBM 不足的点后停止，避免继续枚举必然不可行的大 Batch。 */
  function sweepBatch(model, chip, precKey, par, wl, options, batches) {
    const dpGroups = Math.max(1, num((par || {}).dp, 1));
    const out = [];
    for (const B of batches) {
      const w = Object.assign({}, wl, { batchPerDp: B, batch: B * dpGroups });
      let r;
      try { r = estimate(model, chip, precKey, par, w, options); }
      catch (e) {
        out.push({ x: B, throughput: 0, tokensPerCard: 0, feasible: false });
        break;
      }
      out.push({
        x: B,
        throughput: r.throughput,
        tokensPerCard: r.tokensPerCard,
        userTps: r.userTps,
        pdCaps: r.pdCaps,
        feasible: r.feasible
      });
      if (!r.feasible) break;
    }
    return out;
  }

  /* ---------------- ITL 组成拆分 ----------------
   * ITL = Decode 一步的时延。按算子名归类为 Attention / MoE·FFN / 通信 /
   * Host 调度 / 采样 / 其他，并给出随 Batch 的变化。
   * 归类先看 MoE/FFN（避免 o_proj/down_proj 歧义），再看 Attention。 */
  const ITL_FFN_RE = /(moe|expert|ffn|gate_up|down_proj|up_proj|gate_proj|silu_and_mul)/i;
  const ITL_ATTN_RE = /(attention|indexer|kda|conv1d|l2norm|swish|q_a_proj|q_b_proj|kv_a_proj|kv_b_proj|q_lora|kv_lora|o_a_proj|o_proj|q_proj|k_proj|v_proj|q_a_layernorm|kv_a_layernorm|mhc_attn|rope)/i;
  function classifyItlOp(o) {
    if (o.meta && o.meta.scheduler) return "sched";
    if (o.name === "sampling") return "sample";
    if (ITL_FFN_RE.test(o.name)) return "moe";
    if (ITL_ATTN_RE.test(o.name)) return "attn";
    return "other";
  }

  /* 把一次 decode 估计拆成 ITL 组成（单位：秒）。
   * 逐算子时间之和 = opTime（含 sched/sample），通信单独计；
   * decodeTime 可能因 PP 展开与 h2d 与 stage.time 不同，按非调度部分等比缩放。 */
  function itlBreakdown(r) {
    const st = r.decode;
    const sched = r.schedTime || 0;
    const h2d = r.h2dTime || 0;
    const sample = r.sampleTime || 0;
    let attn = 0, moe = 0, other = 0;
    (st.ops || []).forEach(o => {
      const c = classifyItlOp(o);
      if (c === "sched" || c === "sample") return;
      if (c === "attn") attn += o.time;
      else if (c === "moe") moe += o.time;
      else other += o.time;
    });
    const comm = st.commTime || 0;
    const overhead = Math.max(0, st.time - st.opTime - st.commTime);
    const nonSchedRaw = attn + moe + other + sample + comm + overhead;
    const nonSchedScaled = Math.max(0, r.decodeTime - sched - h2d);
    const k = nonSchedRaw > 0 ? nonSchedScaled / nonSchedRaw : 1;
    return {
      total: r.decodeTime,
      attention: attn * k,
      moe: moe * k,
      comm: comm * k,
      sample: sample * k,
      sched,
      h2d,
      other: other * k + overhead * k
    };
  }

  /* ---------------- Prefill / TTFT 组成拆分 ----------------
   * 与 ITL 对称：把单请求 TTFT 拆成 Tokenizer / 视觉 / Attention / MoE·FFN /
   * 通信 / 边界算子 / 其他 + 首 token Decode。用于解释 Prefill 阶段时间花在哪，
   * 以及 Chunked Prefill / Prefix Cache / PCP 对 TTFT 的影响。 */
  /* edgeTime 只含 embedding / lm_head（见 buildOps 返回处）；mhc_* 属逐 token
   * 计算，仍归入「其他」。 */
  const PF_EDGE_OPS = new Set(["embedding", "lm_head"]);
  function prefillBreakdown(r) {
    const st = r.prefill;
    if (!st) {
      return { total: r.ttft || 0, tokenizer: 0, vision: 0, attention: 0,
        moe: 0, comm: 0, edge: 0, other: 0, decode: r.decodeTime || 0 };
    }
    const ppStages = Math.max(1, num((r.prefillPar || r.par || {}).pp, 1));
    const reqPerRank = Math.max(1, num(r.reqPerRank, 1));
    const tok = r.tokenizerPerReq || 0;
    const vis = r.visionPerReq || 0;
    const tokBatch = st.tokenizerTime || 0;
    const visBatch = st.visionTime || 0;
    const edgeBatch = st.edgeTime || 0;
    /* 计算主体（不含 tokenizer/视觉/边界算子）的整批 stage 时间；
     * chunked 时用修正后的 prefillBodyPerStage，单次时二者相等。 */
    const rawBody = Math.max(1e-12,
      st.time - tokBatch - visBatch - edgeBatch);
    const bodyPerStage = r.prefillBodyPerStage != null
      ? r.prefillBodyPerStage : rawBody;
    const scale = bodyPerStage / rawBody * ppStages / reqPerRank;
    let attn = 0, moe = 0, other = 0;
    (st.ops || []).forEach(o => {
      if (o.meta && (o.meta.tokenizer || o.meta.vision || o.meta.scheduler)) return;
      if (PF_EDGE_OPS.has(o.name)) return;
      const c = classifyItlOp(o);
      if (c === "sched" || c === "sample") return;
      if (c === "attn") attn += o.time;
      else if (c === "moe") moe += o.time;
      else other += o.time;
    });
    const comm = (st.commTime || 0) * scale;
    const overhead = Math.max(0, st.time - st.opTime - st.commTime) * scale;
    const edge = edgeBatch / reqPerRank;
    const body = {
      attention: attn * scale,
      moe: moe * scale,
      comm,
      edge,
      other: other * scale + overhead
    };
    const prefillReq = body.attention + body.moe + body.comm + body.edge
      + body.other + tok + vis;
    return Object.assign({
      total: prefillReq + (r.decodeTime || 0),
      tokenizer: tok,
      vision: vis,
      decode: r.decodeTime || 0
    }, body);
  }

  function sweepPrefill(model, chip, precKey, par, wl, options, batches) {
    const dp = Math.max(1, num((par || {}).dp, 1));
    const out = [];
    const list = batches && batches.length ? batches : batchPerDpCandidates();
    for (const B of list) {
      const w = Object.assign({}, wl, { batchPerDp: B, batch: B * dp });
      let r;
      try {
        r = estimate(model, chip, precKey, par, w, Object.assign({}, options, { mode: "prefill" }));
      } catch (e) { break; }
      if (!r.feasible) break;
      out.push(Object.assign({
        x: B, totalBatch: B * dp,
        throughput: (r.pure && r.pure.pPromptThroughput) || 0,
        userTps: (r.pure && r.pure.pUser) || 0,
        prefillTime: r.prefillTime,
        ttftMs: r.ttft * 1000
      }, prefillBreakdown(r)));
    }
    return out;
  }

  function sweepItl(model, chip, precKey, par, wl, options, batches) {
    const dp = Math.max(1, num((par || {}).dp, 1));
    const out = [];
    const list = batches && batches.length ? batches : batchPerDpCandidates();
    for (const B of list) {
      const w = Object.assign({}, wl, { batchPerDp: B, batch: B * dp });
      let r;
      try { r = estimate(model, chip, precKey, par, w, Object.assign({}, options, { mode: "decode" })); }
      catch (e) { break; }
      if (!r.feasible) break;
      out.push(Object.assign({
        x: B, totalBatch: B * dp,
        throughput: r.throughput, userTps: r.userTps
      }, itlBreakdown(r)));
    }
    return out;
  }

  /* ---------------- 分层并行策略 ----------------
   * 不同层类型可以使用不同的 TP/DP 组合：线性/稠密层偏 TP+DP（切头/切中间维），
   * 稀疏/MoE 层偏纯 DP（避免 EP AllToAll 与 TP AllReduce 叠加）。
   * 这里把每个 layerGroup 当成独立的子模型，用 buildOps 单独估算其 Decode 时间，
   * 再把各组时间相加（层间串行），得到「分层策略」下的 ITL 投影。
   * 注意：这是逐组独立评估，不改变主评估的全局 par；用于比较/搜索分层方案。 */
  const LAYER_GLOBAL_OPS = new Set([
    "embedding", "mhc_embed", "lm_head", "mhc_final", "final_layernorm",
    "engram_lookup", "host_scheduler", "sampling", "host_tokenizer"
  ]);

  function layerSpecOpts(model, opt, specK, draftRatio, rooflineMode) {
    return {
      specK, draftRatio,
      hostDdrBw: num(opt.hostDdrBw, 200),
      engramOverlap: num(opt.engramOverlap, 0.5),
      epBalance: !!opt.epBalance,
      epPar: num(opt.epPar, 1.1),
      tokenizerOn: opt.tokenizerOn !== false,
      tokenizerBw: num(opt.tokenizerBw, 120),
      schedOverlap: clamp(num(opt.schedOverlap, 0.8), 0, 1),
      specTreeWidth: Math.max(1, Math.round(num(opt.specTreeWidth, 1))),
      collectiveAlgo: opt.collectiveAlgo === "tree" ? "tree" : "ring",
      railOptimized: opt.railOptimized !== false,
      indexerPrec: opt.indexerPrec || model.indexerPrec || "mxfp4",
      rooflineMode: rooflineMode || "calibrated",
      fast: true
    };
  }

  function layerCommWl(wl, opt) {
    return Object.assign({}, wl, {
      commPrecisionScale: opt.commPrecisionScale,
      intraNodeMerge: opt.intraNodeMerge,
      groupDedup: opt.groupDedup,
      fuseOps: opt.fuseOps,
      overlapComm: opt.overlapComm,
      megaMoe: opt.megaMoe,
      graphMode: opt.graphMode
    });
  }

  function estimateGroupDecode(model, chip, precKey, g, gp, wl, opt) {
    const specK = Math.max(0, Math.round(num(opt.specK, 0)));
    const spec = specGain(specK, num(opt.specAlpha, 0.8));
    const sub = Object.assign({}, model, {
      layers: Math.max(1, g.count),
      layerGroups: [Object.assign({}, g, { count: Math.max(1, g.count), ranges: [[0, Math.max(0, g.count - 1)]] })],
      moeLayers: g.ffn === "moe" ? Math.max(1, g.count) : 0,
      denseLayers: g.ffn === "moe" ? 0 : Math.max(1, g.count)
    });
    const subPar = { tp: Math.max(1, gp.tp || 1), pp: 1, dp: Math.max(1, gp.dp || 1), pcp: 1, dcp: 1 };
    const st = buildOps(sub, chip, precKey, subPar, layerCommWl(wl, opt), "decode",
      spec.tokensPerStep, layerSpecOpts(sub, opt, specK, num(opt.draftRatio, 0.02), opt.rooflineMode));
    let opTime = 0;
    (st.ops || []).forEach(o => {
      if (LAYER_GLOBAL_OPS.has(o.name)) return;
      if (o.meta && (o.meta.scheduler || o.meta.tokenizer)) return;
      opTime += o.time;
    });
    const commTime = st.commTime || 0;
    const rp = resolveParallel(sub, subPar);
    return {
      time: opTime + commTime, opTime, commTime,
      tp: subPar.tp, dp: subPar.dp, ep: rp.ep, cards: rp.cards
    };
  }

  /* 给定每组 {tp, dp}，估算分层策略下的 Decode 时间（秒）。 */
  function estimateLayeredDecode(model, chip, precKey, plan, wl, opt) {
    const groups = (model.layerGroups && model.layerGroups.length)
      ? model.layerGroups
      : [{ attn: model.isMLA ? "mla" : "full", ffn: model.isMoE ? "moe" : "dense", count: model.layers, ranges: [[0, model.layers - 1]], heads: model.heads, kvHeads: model.kvHeads, label: "" }];
    const basePar = resolveParallel(model, opt.par || {});
    const specK = Math.max(0, Math.round(num(opt.specK, 0)));
    const spec = specGain(specK, num(opt.specAlpha, 0.8));
    const base = buildOps(model, chip, precKey, basePar, layerCommWl(wl, opt), "decode",
      spec.tokensPerStep, layerSpecOpts(model, opt, specK, num(opt.draftRatio, 0.02), opt.rooflineMode));
    let fixed = 0;
    (base.ops || []).forEach(o => {
      if (LAYER_GLOBAL_OPS.has(o.name)) fixed += o.time;
      else if (o.meta && (o.meta.scheduler || o.meta.tokenizer)) fixed += o.time;
    });
    fixed += Math.max(0, base.time - base.opTime - base.commTime);
    let total = fixed;
    const rows = groups.map((g, gi) => {
      const gp = (plan && plan[gi]) || { tp: basePar.tp, dp: basePar.dp };
      const res = estimateGroupDecode(model, chip, precKey, g, gp, wl, opt);
      total += res.time;
      return Object.assign({ gi, group: g }, res);
    });
    return { time: total, fixed, rows, basePar };
  }

  /* 分层并行搜索：每组在总卡数内枚举 TP（DP = 总卡数 / TP），
   * 取该组 Decode 时间最小的组合；再合成整步 ITL。 */
  function searchLayerParallel(model, chip, precKey, wl, opt, totalCards) {
    const groups = (model.layerGroups && model.layerGroups.length)
      ? model.layerGroups
      : [{ attn: model.isMLA ? "mla" : "full", ffn: model.isMoE ? "moe" : "dense", count: model.layers, ranges: [[0, model.layers - 1]], heads: model.heads, kvHeads: model.kvHeads, label: "" }];
    const cards = Math.max(2, Math.round(num(totalCards, 32)));
    const basePar = resolveParallel(model, opt.par || {});
    const uniformPlan = groups.map(() => ({ tp: basePar.tp, dp: basePar.dp }));
    const uniform = estimateLayeredDecode(model, chip, precKey, uniformPlan, wl, opt);
    const rows = groups.map((g, gi) => {
      const heads = Math.max(1, num(g.heads, model.heads));
      const tps = [1, 2, 4, 8, 16].filter(tp =>
        tp <= cards && cards % tp === 0 && (tp === 1 || heads % tp === 0));
      if (!tps.length) tps.push(1);
      const cands = tps.map(tp => {
        const dp = Math.max(1, Math.floor(cards / tp));
        const res = estimateGroupDecode(model, chip, precKey, g, { tp, dp }, wl, opt);
        return { tp, dp, ep: res.ep, time: res.time, commTime: res.commTime };
      });
      const best = cands.reduce((a, b) => (b.time < a.time ? b : a), cands[0]);
      return { gi, group: g, cands, best };
    });
    const plan = rows.map(r => ({ tp: r.best.tp, dp: r.best.dp }));
    const layered = estimateLayeredDecode(model, chip, precKey, plan, wl, opt);
    return { uniform, layered, rows, plan, totalCards: cards, basePar };
  }

  function sweepSpec(model, chip, precKey, par, wl, options, alphas, k) {
    return alphas.map(a => {
      const opt = Object.assign({}, options, { specK: k, specAlpha: a, mode: "decode" });
      const r = estimate(model, chip, precKey, par, wl, opt);
      return { x: a, speedup: r.userTps / Math.max(1e-9, estimate(model, chip, precKey, par, wl, Object.assign({}, options, { specK: 0, mode: "decode" })).userTps), userTps: r.userTps };
    });
  }

  /* 投机步长扫描：x = k（1..15），返回每个 α 曲线下的期望接受 token 与加速比。
   * 只做一次 k=1 的 estimate 取基准时间，其余 k 按模型自身的线性关系解析推导：
   *   draftTime(k) = k × 树宽 × draftRatio × targetTime
   *   sampleTime(k) = (2k+1) × 单次采样时间
   *   decodeTime(k) = targetForward + draftTime(k) + sampleTime(k) + sched + h2d
   * 避免 15×α 次完整 estimate。 */
  function sweepSpecK(model, chip, precKey, par, wl, options, ks, alphas) {
    const opt1 = Object.assign({}, options, { mode: "decode", specK: 1 });
    const r1 = estimate(model, chip, precKey, par, wl, opt1);
    const treeWidth = Math.max(1, Math.round(num(options && options.specTreeWidth, 1)));
    const draftRatio = clamp(num(options && options.draftRatio, 0.02), 0, 1);
    const denom = Math.max(1e-12, treeWidth * draftRatio);
    const targetTime = r1.draftTime / denom;
    const samplePerPass = r1.sampleTime / 3;            // k=1 → 2k+1 = 3
    const fixed = r1.schedTime + r1.h2dTime;
    const targetForward = Math.max(0, r1.decodeTime - r1.draftTime - r1.sampleTime - fixed);
    const decode0 = targetForward + samplePerPass + fixed;

    return (alphas || [0.8]).map(alpha => {
      const alphaEff = 1 - Math.pow(1 - clamp(alpha, 0, 1), treeWidth);
      return {
        alpha,
        points: (ks || []).map(k => {
          const draft = k * treeWidth * draftRatio * targetTime;
          const sample = samplePerPass * (2 * k + 1);
          const dec = targetForward + draft + sample + fixed;
          const expected = specGain(k, alphaEff).expected;
          return {
            x: k,
            expected,
            speedup: expected * decode0 / Math.max(1e-9, dec),
            draftMs: draft * 1000,
            sampleMs: sample * 1000,
            decodeMs: dec * 1000,
            decode0Ms: decode0 * 1000
          };
        })
      };
    });
  }

  function sweepPrefix(model, chip, precKey, par, wl, options, rates) {
    return rates.map(hit => {
      const w = Object.assign({}, wl, { prefixHit: hit });
      const r = estimate(model, chip, precKey, par, w, options);
      /* 命中前缀的 KV 仍需从 HBM 读入 attention：
       * 平均单卡加载带宽 = 单卡缓存 KV 字节 / Prefill 时间。
       * 命中率越高，需要加载的 KV 越多、剩余 Prefill 计算越少，
       * 因此该带宽要求随命中率上升。 */
      const effHit = r.prefixHit;
      const cachedTokens = wl.batch * wl.promptLen * effHit;
      const cachedKVGBPerCard = cachedTokens * r.capacity.kvPerTokenKB / 1024 / 1024;
      /* KV 加载发生在 GPU Prefill 窗口内；prefillTime 已剔除 CPU Tokenizer。 */
      const kvLoadBw = cachedKVGBPerCard / Math.max(1e-9, r.prefillTime);
      return {
        x: hit,
        rawHit: hit,
        effHit,
        ttft: r.ttft * 1000,
        prefillTime: r.prefillTime * 1000,
        tpot: r.tpot * 1000,
        userTps: r.userTps,
        throughput: r.throughput,
        tokensPerCard: r.tokensPerCard,
        cachedKVGBPerCard,
        kvLoadBw,
        kvLoadUtil: kvLoadBw / Math.max(1, num(chip.bw)),
        h2dUtil: kvLoadBw / Math.max(1, num(chip.h2d, 32)),
        feasible: r.capacity.feasible
      };
    });
  }

  function sweepOffload(model, chip, precKey, par, wl, options, fracs) {
    return fracs.map(f => {
      const opt = Object.assign({}, options, { offloadFrac: f, mode: "decode" });
      const r = estimate(model, chip, precKey, par, wl, opt);
      return {
        x: f,
        tpot: r.tpot * 1000,
        capacityGB: r.capacity.usedGB,
        maxBatch: r.capacity.maxBatchByKv,
        userTps: r.userTps
      };
    });
  }

  /* ---------------- 实测对比用的单算子理论模型 ----------------
   * 与引擎的算子链路保持同一套口径（L2 复用、注意力三段、KV 读取方式），
   * 供 bench/gen_measured.js 生成的 js/measured.js 直接调用，避免两套公式分叉。
   * 返回秒；metric 为吞吐（GEMM/Attention 为 TFLOP/s，Vector/Mem 为 GB/s）。 */

  /* 融合注意力 kernel 的**当前实现效率**（相对同形状 dense GEMM roofline）。
   *
   * 这不是硬件上限，也不是精度模式差异：bench_ascend 的 Attention 输入是
   * ACL_BF16，CANN 走 FlashAttentionScoreKernelTrain<bfloat16_t,float,bfloat16_t>，
   * 不存在 A16C8/A16C4 的低精度 cube 路径。实测依据（950DT 487T）：
   *   - 窄维 dense GEMM 本身能跑到 81%（K/N=128）~ 89%（K=192），
   *   - indexer（纯打分 GEMM + 轻量 epilogue）实测已达 dense GEMM 的 ~100%，
   *   - 而融合 attn 只有 47.3% MFU、MLA 41.7%，两者之差就是**实现损失**：
   *     cube/vector 流水、softmax 同步、寄存器/片上缓冲等。
   * 因此把 QK/PV 按 dense GEMM 形状效率建模（gemmNarrowEff），再乘一个显式的
   * kernelEff。kernelEff 可随 CANN 版本/算子调优提升到 1.0，模型不会把它
   * 当成物理天花板；需要时可由 chip.attnKernelEff / c.kernelEff 覆盖。
   *
   * 注意：MLA 的 headDim=192 **不补齐到 256**——dense GEMM 在 K=192 实测已有
   * 88.9%，补齐假设会凭空放大 33% 的计算量。 */
  const ATTN_KERNEL_EFF = 0.61;  /* flash_attention / dense FA（D=128, GQA） */
  const DREF_KERNEL_EFF = 0.50;  /* dense FA 参考（D=512, kUse=512） */
  const MLA_KERNEL_EFF = 0.51;   /* MLA：qk192 + v128，QK/PV 形状更不对称 */
  const ATTN_SOFT_OPS = 5;       /* 每个 score：max/exp/sum/归一化/rescale 等 */
  const ATTN_FIXED_US = 12;      /* 融合 kernel 的固定头尾开销 */
  const IDX_FIXED_US = 10;

  function measuredTheory(chip, c, m) {
    const vsBase = VENDOR_SPEC[chip.vendor] || VENDOR_SPEC.NVIDIA;
    const vs = {
      tileM: vsBase.tileM, tileN: vsBase.tileN,
      cores: Math.max(1, num(chip.cores, vsBase.cores)),
      launchUs: 0.3, floorRatio: vsBase.floorRatio,
      vecWidth: vsBase.vecWidth, memRow: vsBase.memRow,
      kernelFloorUs: chipKernelFloorUs(chip)
    };
    const peak = chipPeak(chip, "bf16") * 1e12 * num(chip.computeEff, 0.7);
    const vpeak = chipVectorPeak(chip);
    const bw = num(chip.bw, 4000) * 1e9 * num(chip.memEff, 0.8);
    const l2Bw = num(chip.l2Bw, 0) * 1e9;
    const l2Cap = num(chip.l2Capacity, 0) * 1e6;
    const tFixed = chipKernelFloorUs(chip) * 1e-6;
    const mShape = row => memEffShape(row, vs);
    const done = (tC, tM, extra) => {
      const fx = (extra && extra.fixedUs != null) ? extra.fixedUs * 1e-6 : tFixed;
      const time = Math.max(tC, tM) + fx;
      return Object.assign({
        time, tCompute: tC, tMem: tM, shapeEff: 1, tFixed: fx,
        metric: (extra && extra.metric != null) ? extra.metric : 0
      }, extra || {});
    };

    if (c.kind === "gemm") {
      const M = m, N = c.n, K = c.k, ab = c.ab || 2;
      const flops = 2 * M * N * K;
      const bytes = (M * K + K * N) * ab + M * N * 2;
      const shapeEff = tileEff(M, N, K, vs.cores, vs, true);
      const p = (c.peakT ? c.peakT * 1e12 : peak) * shapeEff;
      const tC = flops / Math.max(1, p);
      const A = M * K * ab, B = K * N * ab, C = M * N * 2;
      const tileL2 = Math.ceil(M / vs.tileM) * Math.ceil(N / vs.tileN)
        * (vs.tileM * K * ab + K * vs.tileN * ab + vs.tileM * vs.tileN * 2);
      const kPanel = Math.max(1, Math.ceil((A + B) / Math.max(1, l2Cap)));
      const l2Bytes = Math.min(tileL2, A + B + kPanel * C);
      const ms = mShape(N * ab);
      const tHbm = bytes / Math.max(1, bw * ms);
      const tL2 = l2Bw > 0 ? l2Bytes / Math.max(1, l2Bw * ms) : 0;
      const tMem = Math.max(tHbm, tL2);
      const fixedUs = c.fixedUs != null ? c.fixedUs : chipKindFloorUs(chip, "linear");
      return done(tC, tMem, { shapeEff, flops, bytes, fixedUs,
        metric: flops / Math.max(1e-12, Math.max(tC, tMem) + fixedUs * 1e-6) / 1e12 });
    }

    if (c.kind === "attn") {
      const S = m, N = c.heads, B = c.batch || 1, Nkv = c.kvHeads;
      const D = c.headDim || c.qkDim, Vd = c.vDim || D;
      const span = S / 2;                       /* causal 平均跨度 */
      /* 有效 FLOPs：QK 与 PV 各覆盖半个 S²。 */
      const fQK = 2 * B * N * S * span * D;
      const fPV = 2 * B * N * S * span * Vd;
      const flops = fQK + fPV;
      /* QK/PV 按同形状 dense GEMM 的实测效率建模（不补齐 headDim），
       * 再乘当前融合 kernel 的实现效率。MLA 用 qkDim≠vDim 识别。 */
      const qkEff = attnQkEff(S, S, D, N, vs.cores, vs);
      const pvEff = attnPvEff(S, Vd, S, N, vs.cores, vs);
      const isMla = c.variant === "mla" || (c.qkDim != null && c.headDim == null);
      const kernelEff = num(c.kernelEff, isMla
        ? num(chip.mlaKernelEff, MLA_KERNEL_EFF)
        : num(chip.attnKernelEff, ATTN_KERNEL_EFF));
      const tQK = fQK / Math.max(1, peak * qkEff * kernelEff);
      const tPV = fPV / Math.max(1, peak * pvEff * kernelEff);
      const scores = B * N * S * span;
      const tSoft = scores * ATTN_SOFT_OPS / Math.max(1, vpeak);
      const tC = tQK + tPV + tSoft;
      /* 同一形状的 dense GEMM roofline（kernelEff=1）：用于展示实现效率与提升空间。 */
      const tIdeal = fQK / Math.max(1, peak * qkEff) + fPV / Math.max(1, peak * pvEff) + tSoft;
      const denseEff = (fQK * qkEff + fPV * pvEff) / Math.max(1, fQK + fPV);
      /* KV 在 query 之间复用：能装进 L2 时只读一遍；装不下则按 L2 容量
       * 分多遍从 HBM 重新流入（FlashAttention 外层 KV 循环的近似）。 */
      const kvBytes = B * S * Nkv * (D + Vd) * 2;
      const qoBytes = B * S * N * (D + Vd) * 2;
      const kvPasses = kvBytes <= l2Cap ? 1 : Math.ceil(kvBytes / Math.max(1, l2Cap));
      const bytes = qoBytes + kvBytes * kvPasses;
      const tMem = bytes / Math.max(1, bw * mShape(Vd * 2));
      const fixedUs = c.fixedUs != null ? c.fixedUs : chipKindFloorUs(chip, "attention");
      return done(tC, tMem, { shapeEff: denseEff * kernelEff, flops, bytes, fixedUs,
        parts: { qk: tQK, pv: tPV, soft: tSoft, kvPasses,
          denseEff, kernelEff, ideal: tIdeal },
        metric: flops / Math.max(1e-12, Math.max(tC, tMem) + fixedUs * 1e-6) / 1e12 });
    }

    if (c.kind === "indexer") {
      const S = m, H = c.heads, D = c.idxDim, B = c.batch || 1, k = c.topk || 512;
      /* 基准若用 preTokens/nextTokens=INT64_MAX，则实际算的是全 S²；
       * 真实 DSA indexer 是因果的，模型默认按因果半 S²。 */
      const flops = (c.fullSq ? 2 : 1) * B * S * S * H * D;
      /* indexer 是纯打分 GEMM + ReLU/加权归约的轻量 epilogue：
       * cube 直接按同形状 dense GEMM 的实测效率计（实测已达其 ~100%），
       * epilogue 按每个 score 2 次向量操作计。 */
      const cubeEff = attnQkEff(S, S, D, H, vs.cores, vs);
      const tCube = flops / Math.max(1, peak * cubeEff);
      const scoreCount = (c.fullSq ? 1 : 0.5) * B * S * S * H;
      const tEpi = scoreCount * 2 / Math.max(1, vpeak);
      const tC = tCube + tEpi;
      const bytes = B * S * D * 2 + B * S * H * D * 2 + B * S * H * 2 + B * S * k * 4;
      const tMem = bytes / Math.max(1, bw * mShape(D * 2));
      const fixedUs = chipKindFloorUs(chip, "indexer");
      return done(tC, tMem, { shapeEff: cubeEff, flops, bytes, fixedUs,
        parts: { cube: tCube, epi: tEpi, denseEff: cubeEff, kernelEff: 1 },
        metric: flops / Math.max(1e-12, Math.max(tC, tMem) + fixedUs * 1e-6) / 1e12 });
    }

    if (c.kind === "sparse") {
      const S = m, N = c.heads, D = c.headDim, B = c.batch || 1, topk = c.topk || 512;
      const span = c.variant === "csa" ? S / Math.max(1, c.compress || 1) : S;
      const kEff = Math.min(topk, Math.max(1, Math.ceil(span / 64) * 64));
      const kUse = c.variant === "ref" ? Math.min(topk, S) : kEff;
      const flops = 4 * B * S * N * kUse * D;
      let tC, eff, fixedUs, parts;
      if (c.variant === "ref") {
        /* 稠密 FA 参考：与 attn 同一套模型——QK/PV 按同形状 dense GEMM
         * 实测效率，再乘当前融合 kernel 的实现效率；softmax 单独计向量成本。 */
        const fHalf = 2 * B * S * N * kUse * D;
        const tSoft = (B * S * N * kUse) * ATTN_SOFT_OPS / Math.max(1, vpeak);
        const qkEff = attnQkEff(S, kUse, D, N, vs.cores, vs);
        const pvEff = attnPvEff(S, D, kUse, N, vs.cores, vs);
        const kernelEff = num(c.kernelEff, num(chip.attnKernelEff, DREF_KERNEL_EFF));
        tC = fHalf / Math.max(1, peak * qkEff * kernelEff)
          + fHalf / Math.max(1, peak * pvEff * kernelEff) + tSoft;
        const denseEff = (qkEff + pvEff) / 2;
        eff = denseEff * kernelEff;
        const tIdeal = fHalf / Math.max(1, peak * qkEff)
          + fHalf / Math.max(1, peak * pvEff) + tSoft;
        parts = { denseEff, kernelEff, ideal: tIdeal };
        fixedUs = c.fixedUs != null ? c.fixedUs : chipKindFloorUs(chip, "attention");
      } else {
        /* 稀疏 gather 是访存受限，沿用 tile 量化后的 cube 效率。 */
        eff = tileEff(S, N * 2 * D, kUse, vs.cores, vs, true);
        tC = flops / Math.max(1, peak * eff);
        fixedUs = chipKindFloorUs(chip, "sparse");
      }
      let bytes;
      if (c.variant === "ref") {
        /* 稠密参考：KV 在 query 之间复用，按每请求一份计。 */
        bytes = (B * S * N * D + B * S * N * D + kUse * 1 * 2 * D) * 2;
      } else {
        /* 稀疏 gather：top-k 逐 query 不同，按每 query k 行计。 */
        bytes = B * S * kUse * D * 2 * 2 + B * S * N * D * 2 + B * S * N * D * 2;
      }
      /* top-k 每行是 D 个连续元素（1KB 级），gather 的 DRAM 效率高于
       * memEffShape 对窄行的保守折减；按实测 3.09TB/s 反推取 1.15。 */
      const memBw = bw * mShape(D * 2) * (c.variant === "ref" ? 1 : 1.15);
      const tMem = bytes / Math.max(1, memBw);
      return done(tC, tMem, { shapeEff: eff, flops, bytes, fixedUs, parts,
        metric: flops / Math.max(1e-12, Math.max(tC, tMem) + fixedUs * 1e-6) / 1e12 });
    }

    if (c.kind === "linear") {
      const S = m, H = c.heads, D = c.headDim, B = c.batch || 1;
      const chunk = c.chunk || 64;
      const isDecode = S <= (c.decodeMax || 8);
      /* KDA：decode 走 recurrent_kda（逐 token 更新 H·D² 循环状态）；
       * prefill 走 chunk_kda_fwd（chunk 内 QK/PV + 跨 chunk 状态更新 + 门控）。 */
      const flops = isDecode
        ? B * H * (2 * S * D * D + 6 * S * D)
        : B * H * (4 * S * chunk * D + 4 * S * D * D + 6 * S * D);
      const eff = tileEff(S, H * D, D, vs.cores, vs, true);
      const tC = flops / Math.max(1, peak * eff);
      /* prefill 读写 q/k/v/g + 输出；decode 额外每 token 读写一次循环状态。 */
      const stateBytes = isDecode ? 2 * B * S * H * D * D * 4 : 2 * B * H * D * D * 4;
      const bytes = B * S * H * D * 2 * 4 + B * S * H * 2 + stateBytes;
      const tMem = bytes / Math.max(1, bw * mShape(D * 2));
      const fixedUs = chipKindFloorUs(chip, "attention");
      return done(tC, tMem, { shapeEff: eff, flops, bytes, fixedUs,
        metric: flops / Math.max(1e-12, Math.max(tC, tMem) + fixedUs * 1e-6) / 1e12 });
    }

    if (c.kind === "vec") {
      const elems = m * (c.elemsPerM || 1);
      const flops = elems;
      const bytes = elems * 2 * 3;
      const shapeEff = vectorEff(elems, vs.cores, vs);
      const tC = flops / Math.max(1, chipVectorPeak(chip) * shapeEff);
      /* 工作集能否驻留 L2 决定命中比例；容量内按 L2 流式带宽，超出容量
       * 后窄带过渡到 HBM 流式带宽，避免在容量处硬切换。 */
      const memEff = num(chip.memEff, 0.8);
      const hbmStreamBw = bw * num(chip.memEffStream, memEff) / Math.max(1e-9, memEff);
      const l2StreamBw = l2Bw * num(chip.l2Eff, 1);
      const ratio = bytes / Math.max(1, l2Cap);
      const hit = l2Cap > 0 ? clamp(1 - (ratio - 1) / 0.15, 0, 1) : 0;
      const opBw = hit * Math.max(hbmStreamBw, l2StreamBw) + (1 - hit) * hbmStreamBw;
      /* 行宽取该 case 的实际连续行（elemsPerM×2B），不再硬编码 2048B：
       * 大行宽本就接近满带宽，硬编码会对 GPU（memRow=4096）额外打 0.85 折。 */
      const tMem = bytes / Math.max(1, opBw * mShape((c.elemsPerM || 1) * 2));
      return done(tC, tMem, { shapeEff, flops, bytes,
        metric: bytes / Math.max(1e-12, Math.max(tC, tMem) + tFixed) / 1e9 });
    }

    const bytes = m * (c.bytesPerM || 1) * 2;
    const memEff = num(chip.memEff, 0.8);
    const hbmStreamBw = bw * num(chip.memEffStream, memEff) / Math.max(1e-9, memEff);
    const l2StreamBw = l2Bw * num(chip.l2Eff, 1);
    const ratio = bytes / Math.max(1, l2Cap);
    const hit = l2Cap > 0 ? clamp(1 - (ratio - 1) / 0.15, 0, 1) : 0;
    const opBw = hit * Math.max(hbmStreamBw, l2StreamBw) + (1 - hit) * hbmStreamBw;
    const tMem = bytes / Math.max(1, opBw * mShape((c.bytesPerM || 1) * 2));
    /* roofline 口径：纯 copy 只计传输时间，不额外加 aclrtMemcpy + sync 的
     * 固定开销（实测约 65us，属基准调用成本，不是算子极限性能的一部分）。
     * 若某个 case 明确要还原调用成本，可在数据里显式给 fixedUs。 */
    const fixedUs = c.fixedUs != null ? c.fixedUs : chipKernelFloorUs(chip);
    return done(0, tMem, { bytes, fixedUs,
      metric: bytes / Math.max(1e-12, tMem + fixedUs * 1e-6) / 1e9 });
  }

  global.IEEngine = {
    normalizeModel, estimate, buildPareto, paretoFront, gpuHoursFor, resolveParallel,
    measuredTheory,
    visionTokens,
    parallelCandidates, recommendParallel, batchPerDpCandidates, EP_SIZES,
    sweepSeq, sweepBatch, sweepSpec, sweepSpecK, sweepOffload, sweepPrefix,
    sweepItl, itlBreakdown, classifyItlOp,
    sweepPrefill, prefillBreakdown,
    estimateGroupDecode, estimateLayeredDecode, searchLayerParallel,
    sweepPdRatio, sweepTotalCards, evaluatePdDeployment, PD_RATIO_CANDIDATES,
    precisionInfo, precisionSpec, chipPeak, chipVectorPeak, chipKernelFloorUs, chipKindFloorUs, parseRatio, specGain,
    buildTimeline, fmt, num, clamp,
    // 供 bench 校准脚本直接调用形状效率函数
    tileEff, vectorEff, memEffShape, VENDOR_SPEC,
    // 理论 Roofline 常量（无标定），HBM 爬坡页与算子页共用
    ROOFLINE_THEORY
  };
})(window);
