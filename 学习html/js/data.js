/* ============================================================
 * data.js — 芯片规格库 & 内置模型配置
 * 规格为公开资料参考值（dense 算力），实际 SKU/功耗墙差异较大。
 * ============================================================ */
(function (global) {
  "use strict";

  /* ---------------- 芯片规格 ---------------- */
  const DEFAULT_CHIPS = [
    {
      id: "h100-sxm", vendor: "NVIDIA", name: "H100 SXM",
      // Hopper 无原生 FP4，FP4 档按 FP8 速率计
      bf16: 989, fp8: 1979, fp4: 1979, bw: 3350, capacity: 80,
      l2Capacity: 50, l2Bw: 5500,
      vector: 67,
      supernodeSize: 8,
      scaleUp: 900, scaleOut: 100, h2d: 64, tdp: 700,
      cores: 132, launchUs: 2.6,
      collUs: 12,
      computeEff: 0.95, memEff: 0.85, commEff: 0.80,
      color: "#76b900"
    },
    {
      id: "h200-sxm", vendor: "NVIDIA", name: "H200 SXM",
      bf16: 989, fp8: 1979, fp4: 1979, bw: 4800, capacity: 141,
      l2Capacity: 50, l2Bw: 5500,
      vector: 67,
      supernodeSize: 8,
      scaleUp: 900, scaleOut: 100, h2d: 64, tdp: 700,
      cores: 132, launchUs: 2.6,
      collUs: 12,
      computeEff: 0.95, memEff: 0.85, commEff: 0.80,
      color: "#8fd400"
    },
    {
      id: "h20", vendor: "NVIDIA", name: "H20",
      /* Hopper 中国特供版：96GB HBM3 / 4.0TB/s，BF16 148T、FP8 296T（dense）。
       * 与 H100/H200 同代，无原生 FP4，FP4 档按 FP8 速率计。 */
      bf16: 148, fp8: 296, fp4: 296, bw: 4000, capacity: 96,
      l2Capacity: 60, l2Bw: 5000,
      vector: 44,
      supernodeSize: 8,
      scaleUp: 900, scaleOut: 100, h2d: 64, tdp: 400,
      cores: 78, launchUs: 2.6,
      collUs: 12,
      computeEff: 0.95, memEff: 0.85, commEff: 0.80,
      color: "#a3d900"
    },
    {
      id: "b200", vendor: "NVIDIA", name: "B200",
      // Blackwell 原生 FP4：2× FP8
      bf16: 2250, fp8: 4500, fp4: 9000, bw: 8000, capacity: 192,
      l2Capacity: 126, l2Bw: 12000,
      vector: 80,
      supernodeSize: 72,
      scaleUp: 1800, scaleOut: 200, h2d: 128, tdp: 1000,
      cores: 296, launchUs: 2.6,
      collUs: 10,
      computeEff: 0.93, memEff: 0.82, commEff: 0.78,
      color: "#00c2a8"
    },
    {
      id: "gb300", vendor: "NVIDIA", name: "GB300 (B300) 288GB",
      /* Blackwell Ultra B300（GB300 NVL72 的单 GPU 口径）。
       * 公开规格：288GB HBM3e / 8TB/s、NVLink5 1.8TB/s、TDP 1400W；
       * BF16/FP8 与 B200 同档（2.25/4.5 PFLOPS dense），FP4 提升到 15 PFLOPS dense。
       * L2 未单独公开，沿用 B200 量级。 */
      bf16: 2250, fp8: 4500, fp4: 15000, bw: 8000, capacity: 288,
      l2Capacity: 126, l2Bw: 12000,
      vector: 80,
      supernodeSize: 72,
      scaleUp: 1800, scaleOut: 200, h2d: 128, tdp: 1400,
      cores: 296, launchUs: 2.6,
      collUs: 10,
      computeEff: 0.93, memEff: 0.82, commEff: 0.78,
      color: "#00d9a3"
    },
    {
      id: "rubin-vr200", vendor: "NVIDIA", name: "Rubin (VR200) 288GB",
      /* Vera Rubin（NVL72 的单 GPU 口径，2026-10 现行出货规格）。
       * 公开规格：288GB HBM4 / 19.2TB/s（早期目标 22TB/s，已下调）、
       * NVLink6 3.0TB/s 双向（早期 3.6）、Scale-Out 0.45TB/s、PCIe Gen6 x16 256GB/s。
       * 算力取 dense：BF16 4 PFLOPS、FP8 17.5 PFLOPS、FP4 35 PFLOPS
       * （50 PFLOPS 为稀疏推理口径，按项目约定不直接入库）。
       * L2 容量/带宽与 Vector 未公开，暂按 B200 量级估算，可在硬件管理中覆盖。 */
      bf16: 4000, fp8: 17500, fp4: 35000, bw: 19200, capacity: 288,
      l2Capacity: 126, l2Bw: 12000,
      vector: 80,
      supernodeSize: 72,
      scaleUp: 3000, scaleOut: 450, h2d: 256, tdp: 2300,
      cores: 224, launchUs: 2.6,
      collUs: 10,
      computeEff: 0.93, memEff: 0.85, commEff: 0.80,
      color: "#7c5cff"
    },
    {
      id: "a100-80g", vendor: "NVIDIA", name: "A100 80GB",
      // Ampere 无原生 FP8 张量核，FP8 档按 BF16 速率计
      bf16: 312, fp8: 312, fp4: 312, bw: 2039, capacity: 80,
      l2Capacity: 40, l2Bw: 5000,
      vector: 19.5,
      supernodeSize: 8,
      scaleUp: 600, scaleOut: 50, h2d: 32, tdp: 400,
      cores: 108, launchUs: 2.8,
      collUs: 15,
      computeEff: 0.90, memEff: 0.82, commEff: 0.78,
      color: "#5aa9e6"
    },
    {
      id: "l40s", vendor: "NVIDIA", name: "L40S",
      bf16: 362, fp8: 733, fp4: 733, bw: 864, capacity: 48,
      l2Capacity: 96, l2Bw: 3500,
      vector: 91.6,
      supernodeSize: 8,
      scaleUp: 64, scaleOut: 50, h2d: 32, tdp: 350,
      cores: 142, launchUs: 2.8,
      collUs: 20,
      computeEff: 0.90, memEff: 0.8, commEff: 0.60,
      color: "#7aa8ff"
    },
    {
      id: "rtx-pro-5000-blackwell-72", vendor: "NVIDIA", name: "RTX PRO 5000 72GB Blackwell",
      bf16: 258, fp8: 516, fp4: 1032, bw: 1344, capacity: 72,
      l2Capacity: 96, l2Bw: 2500,
      vector: 65,
      supernodeSize: 1,
      scaleUp: 64, scaleOut: 25, h2d: 64, tdp: 300,
      cores: 110, launchUs: 2.5,
      collUs: 20,
      computeEff: 0.94, memEff: 0.85, commEff: 0.60,
      /* 流式访存实测标定（RTX PRO 5000 device 曲线）：L2 流式约 93%
       * 标称（62.9MB 实测 2.32TB/s），超出 96MB L2 后回落到 HBM 约 80%
       * 标称（125.8MB 实测 1.08TB/s），故 memEffStream=0.80。 */
      l2Eff: 0.93, memEffStream: 0.80,
      color: "#76b900"
    },
    {
      id: "rtx-pro-5500-blackwell-84", vendor: "NVIDIA", name: "RTX PRO 5500 84GB Blackwell",
      /* Blackwell 工作站卡（GB202）：84GB GDDR7 ECC / 1398GB/s、21,760 CUDA cores、
       * PCIe 5.0 x16、600W、MIG 2×42GB。Tensor 算力与 RTX 5090 同核数同档：
       * BF16 419T / FP8 838T / FP4 1676T（dense）。L2 沿用 96MB 量级。 */
      bf16: 419, fp8: 838, fp4: 1676, bw: 1398, capacity: 84,
      l2Capacity: 96, l2Bw: 2500,
      vector: 105,
      supernodeSize: 1,
      scaleUp: 64, scaleOut: 25, h2d: 64, tdp: 600,
      cores: 170, launchUs: 2.5,
      collUs: 20,
      computeEff: 0.94, memEff: 0.85, commEff: 0.60,
      color: "#9ad400"
    },
    {
      id: "rtx-pro-6000-blackwell-96", vendor: "NVIDIA", name: "RTX PRO 6000 96GB Blackwell",
      /* Blackwell 工作站/服务器卡（GB202 满血）：96GB GDDR7 ECC / 1792GB/s、
       * 24,064 CUDA cores（188 SM）、PCIe 5.0 x16、600W（Max-Q 300W）、
       * MIG 4×24GB。Tensor 算力取 dense：FP16/BF16 503.8T、FP8 1007.6T、
       * FP4 2015.2T（官方 4000 TOPS 为 FP4 稀疏口径，按项目约定除 2 入库）；
       * FP32 126T 作 vector。L2 128MB、带宽未公开，沿用 RTX PRO 系列 2500 估算。 */
      bf16: 504, fp8: 1008, fp4: 2016, bw: 1792, capacity: 96,
      l2Capacity: 128, l2Bw: 2500,
      vector: 126,
      supernodeSize: 1,
      scaleUp: 64, scaleOut: 25, h2d: 64, tdp: 600,
      cores: 188, launchUs: 2.5,
      collUs: 20,
      computeEff: 0.94, memEff: 0.85, commEff: 0.60,
      color: "#5ad400"
    },
    {
      id: "mi300x", vendor: "AMD", name: "MI300X",
      bf16: 1307, fp8: 2615, fp4: 2615, bw: 5300, capacity: 192,
      l2Capacity: 256, l2Bw: 5300,
      vector: 163,
      supernodeSize: 8,
      scaleUp: 896, scaleOut: 100, h2d: 64, tdp: 750,
      cores: 304, launchUs: 3.0,
      collUs: 15,
      computeEff: 0.90, memEff: 0.8, commEff: 0.72,
      color: "#ed1c24"
    },
    {
      id: "mi325x", vendor: "AMD", name: "MI325X",
      bf16: 1307, fp8: 2615, fp4: 2615, bw: 6000, capacity: 256,
      l2Capacity: 256, l2Bw: 5300,
      vector: 163,
      supernodeSize: 8,
      scaleUp: 896, scaleOut: 100, h2d: 64, tdp: 1000,
      cores: 304, launchUs: 3.0,
      collUs: 15,
      computeEff: 0.90, memEff: 0.8, commEff: 0.72,
      color: "#ff5a5f"
    },
    {
      id: "ascend-910b", vendor: "Ascend", name: "昇腾 910B",
      // 910B 无原生 FP8 张量核，FP8 档按 BF16 速率计
      bf16: 376, fp8: 376, fp4: 376, bw: 1600, capacity: 64,
      l2Capacity: 192, l2Bw: 8000,
      vector: 24,
      supernodeSize: 8,
      scaleUp: 392, scaleOut: 50, h2d: 32, tdp: 400,
      cores: 24, launchUs: 4.5,
      collUs: 20,
      computeEff: 0.92, memEff: 0.78, commEff: 0.70,
      color: "#c8102e"
    },
    {
      id: "ascend-910c", vendor: "Ascend", name: "昇腾 910C",
      // 910C = 2 × 910B 合封（双 die），因此所有资源按 2×910B 计：
      // BF16 752T、FP8/FP4 752T（无原生 FP8/FP4，按 BF16 速率）、Vector 48T、
      // HBM 3200GB/s / 128GB、L2 384MB / 16000GB/s、48 个 AI Core。
      bf16: 752, fp8: 752, fp4: 752, bw: 3200, capacity: 128,
      l2Capacity: 384, l2Bw: 16000,
      vector: 48,
      supernodeSize: 384,
      scaleUp: 392, scaleOut: 50, h2d: 32, tdp: 600,
      cores: 48, launchUs: 4.5,
      collUs: 20,
      computeEff: 0.92, memEff: 0.78, commEff: 0.68,
      color: "#e63946"
    },
    {
      id: "ascend-910b4", vendor: "Ascend", name: "昇腾 910B4",
      bf16: 280, fp8: 280, fp4: 280, bw: 800, capacity: 32,
      l2Capacity: 192, l2Bw: 6000,
      vector: 18,
      supernodeSize: 8,
      scaleUp: 392, scaleOut: 50, h2d: 32, tdp: 300,
      cores: 20, launchUs: 4.5,
      collUs: 22,
      computeEff: 0.90, memEff: 0.76, commEff: 0.68,
      color: "#f4a261"
    },
    /* ---- 昇腾 950PR / 950DT：仅保留 487 档 ----
     * dense 规格（非稀疏标称）：BF16 433T / MXFP8 865T / MXFP4 1946T / Vector 54T。
     * 950PR：112GB（1.4TB/s）、96GB（1.2TB/s），超节点 96 卡；
     * 950DT：96GB（4.0TB/s），超节点 1024 卡。
     * 灵衢互联：单向 400GB/s、双向 800GB/s（scaleUp 填双向 800）。 */
    {
      id: "ascend-950pr-487-112", vendor: "Ascend", name: "昇腾 950PR 487T/112GB",
      bf16: 433, fp8: 865, fp4: 1946, bw: 1400, capacity: 112,
      l2Capacity: 128, l2Bw: 5280,
      vector: 54,
      supernodeSize: 96,
      scaleUp: 800, scaleOut: 100, h2d: 64, tdp: 600,
      cores: 32, launchUs: 4.2,
      collUs: 20,
      computeEff: 1.00, memEff: 0.8, commEff: 0.70,
      color: "#ff8095"
    },
    {
      id: "ascend-950pr-487-96", vendor: "Ascend", name: "昇腾 950PR 487T/96GB",
      bf16: 433, fp8: 865, fp4: 1946, bw: 1200, capacity: 96,
      l2Capacity: 128, l2Bw: 5280,
      vector: 54,
      supernodeSize: 96,
      scaleUp: 800, scaleOut: 100, h2d: 64, tdp: 600,
      cores: 32, launchUs: 4.2,
      collUs: 20,
      computeEff: 1.00, memEff: 0.8, commEff: 0.70,
      color: "#ffa6b5"
    },
    {
      id: "ascend-950dt-487-96", vendor: "Ascend", name: "昇腾 950DT 487T/96GB",
      bf16: 433, fp8: 865, fp4: 1946, bw: 4000, capacity: 96,
      l2Capacity: 128, l2Bw: 5280,
      vector: 54,
      supernodeSize: 1024,
      scaleUp: 800, scaleOut: 100, h2d: 64, tdp: 800,
      cores: 32, launchUs: 4.2,
      collUs: 20,
      computeEff: 1.00, memEff: 0.8, commEff: 0.70,
      /* 流式访存实测标定（950DT 单算子 device 曲线）：
       * L2 流式带宽约为标称 5280 的 77%（125.8MB 实测 4.06TB/s）；
       * 超出 L2 后 HBM 流式可达标称 4000 的 92%（251.7MB 实测 3.69TB/s），
       * 高于全局 memEff=0.8，故单列 memEffStream。 */
      l2Eff: 0.77, memEffStream: 0.92,
      color: "#ffa6b5"
    },
    /* ---- Atlas 350 / Atlas 150：950PR 的商用标卡形态 ----
     * 昇腾社区官方标称（理论值，实测误差 <1%）：
     * MXFP4 1561T / MXFP8·HiF8·mxFP6·INT8 804T / FP16·BF16 425T；
     * 卡间灵衢互联最高 424GB/s，PCIe 5.0，功耗 600W。
     * Atlas 350：112GB HBM、1.4TB/s；Atlas 150：84GB HBM、1.4TB/s，
     * 支持 2/4 卡灵衢互联。两者与既有 950PR 芯片条目（433/865/1946，
     * CANN 理论/实测口径）同源，此处按产品标称入库，便于整机选型对照。
     * L2 / Vector / launchUs 沿用 950PR 芯片条目。 */
    {
      id: "atlas-350", vendor: "Ascend", name: "华为 Atlas 350 112GB",
      bf16: 425, fp8: 804, fp4: 1561, bw: 1400, capacity: 112,
      l2Capacity: 128, l2Bw: 5280,
      vector: 54,
      supernodeSize: 4,
      scaleUp: 424, scaleOut: 100, h2d: 64, tdp: 600,
      cores: 32, launchUs: 4.2,
      collUs: 20,
      computeEff: 1.00, memEff: 0.8, commEff: 0.70,
      color: "#ff6b81"
    },
    {
      id: "atlas-150", vendor: "Ascend", name: "华为 Atlas 150 84GB",
      bf16: 425, fp8: 804, fp4: 1561, bw: 1400, capacity: 84,
      l2Capacity: 128, l2Bw: 5280,
      vector: 54,
      supernodeSize: 4,
      scaleUp: 424, scaleOut: 100, h2d: 64, tdp: 600,
      cores: 32, launchUs: 4.2,
      collUs: 20,
      computeEff: 1.00, memEff: 0.8, commEff: 0.70,
      color: "#ffb3c1"
    },
    /* ---- Atlas 850 / 850E / 650 / 650E / 950 SuperPoD / Flex ----
     * 这些是整机/超节点产品，当前芯片库按「单 NPU」建模：每台服务器
     * 8 × NPU，因此条目里的算力/显存/带宽均为单卡口径，supernodeSize
     * 取该产品可组网的最大 Scale-Up 域；总卡数仍由页面「卡数」控制。
     * 规格来源与口径：
     * - Atlas 850：8 × 950PR，风冷超节点，单层 32/64/96 卡、两层最大 1024 卡；
     *   机内 8 卡 FullMesh 为 7×112 GB/s 双向（单向 392 GB/s）；跨机每 NPU 直出
     *   8 根线，两层交换机组 1024 卡 CLOS，8×112 GB/s 双向（单向 448 GB/s）；
     *   单卡按 950PR 标称 425/804/1561、112GB@1.4TB/s。
     * - Atlas 850E：8 × 950DT，14U 风冷超节点，整机 14.27P mxFP4 / 768GB /
     *   4.0TB/s；单卡 425/804/1784、96GB@4.0TB/s；同样机内 8 卡 FullMesh
     *   7×112 GB/s 双向、跨机 CLOS 8×112 GB/s 双向，最大 1024 卡。
     * - Atlas 650：公开资料未给出独立规格，按 650E 单机形态估算；与 650E 一样
     *   支持双机 16 卡 Full-mesh 互联，单卡 425/804/1561、96GB@4.0TB/s。
     * - Atlas 650E：8 × 950DT，14U 风冷，整机 12.48P mxFP4 / 768GB / 4.0TB/s；
     *   单卡 425/804/1561、96GB@4.0TB/s；双机 16 卡 Full-mesh，单卡双向 1.68TB/s。
     * - Atlas 950 SuperPoD：8192 × 950DT（144GB 版），4.0TB/s，FP8 1P / FP4 2P
     *   每卡，单卡互联约 2TB/s；最大 8192 卡。
     * - Atlas 950 SuperPoD Flex：同 SuperPoD 单卡规格，Scale-Up 组网为
     *   8 卡 FullMesh + 128 卡 CLOS（UBL128 单层交换），因此 supernodeSize 取 128；
     *   超出 128 卡走 Scale-Out。
     * L2 / Vector / cores / launchUs / collUs 沿用 950PR/950DT 芯片条目。 */
    {
      id: "atlas-850", vendor: "Ascend", name: "华为 Atlas 850 (950PR×8) 112GB",
      bf16: 425, fp8: 804, fp4: 1561, bw: 1400, capacity: 112,
      l2Capacity: 128, l2Bw: 5280,
      vector: 54,
      supernodeSize: 1024,
      scaleUp: 896, scaleOut: 100, h2d: 64, tdp: 600,
      cores: 32, launchUs: 4.2,
      collUs: 20,
      computeEff: 1.00, memEff: 0.8, commEff: 0.70,
      color: "#ff5c7a"
    },
    {
      id: "atlas-850e", vendor: "Ascend", name: "华为 Atlas 850E (950DT×8) 96GB",
      bf16: 425, fp8: 804, fp4: 1784, bw: 4000, capacity: 96,
      l2Capacity: 128, l2Bw: 5280,
      vector: 54,
      supernodeSize: 1024,
      scaleUp: 896, scaleOut: 100, h2d: 64, tdp: 600,
      cores: 32, launchUs: 4.2,
      collUs: 20,
      computeEff: 1.00, memEff: 0.8, commEff: 0.70,
      color: "#ff7f9a"
    },
    {
      id: "atlas-650", vendor: "Ascend", name: "华为 Atlas 650 (950DT×8) 96GB",
      bf16: 425, fp8: 804, fp4: 1561, bw: 4000, capacity: 96,
      l2Capacity: 128, l2Bw: 5280,
      vector: 54,
      supernodeSize: 16,
      scaleUp: 1680, scaleOut: 100, h2d: 64, tdp: 600,
      cores: 32, launchUs: 4.2,
      collUs: 20,
      computeEff: 1.00, memEff: 0.8, commEff: 0.70,
      color: "#e85d75"
    },
    {
      id: "atlas-650e", vendor: "Ascend", name: "华为 Atlas 650E (950DT×8) 96GB",
      bf16: 425, fp8: 804, fp4: 1561, bw: 4000, capacity: 96,
      l2Capacity: 128, l2Bw: 5280,
      vector: 54,
      supernodeSize: 16,
      scaleUp: 1680, scaleOut: 100, h2d: 64, tdp: 600,
      cores: 32, launchUs: 4.2,
      collUs: 20,
      computeEff: 1.00, memEff: 0.8, commEff: 0.70,
      color: "#ff9db0"
    },
    {
      id: "atlas-950-superpod", vendor: "Ascend", name: "华为 Atlas 950 SuperPoD (950DT) 144GB",
      bf16: 500, fp8: 1000, fp4: 2000, bw: 4000, capacity: 144,
      l2Capacity: 128, l2Bw: 5280,
      vector: 54,
      supernodeSize: 8192,
      scaleUp: 2000, scaleOut: 100, h2d: 64, tdp: 800,
      cores: 32, launchUs: 4.2,
      collUs: 20,
      computeEff: 1.00, memEff: 0.8, commEff: 0.70,
      color: "#d94f6e"
    },
    {
      id: "atlas-950-superpod-flex", vendor: "Ascend", name: "华为 Atlas 950 SuperPoD Flex (950DT) 144GB",
      bf16: 500, fp8: 1000, fp4: 2000, bw: 4000, capacity: 144,
      l2Capacity: 128, l2Bw: 5280,
      vector: 54,
      supernodeSize: 128,
      scaleUp: 2000, scaleOut: 100, h2d: 64, tdp: 800,
      cores: 32, launchUs: 4.2,
      collUs: 20,
      computeEff: 1.00, memEff: 0.8, commEff: 0.70,
      color: "#ffc2cf"
    },
    {
      id: "mlu590", vendor: "Cambricon", name: "寒武纪 MLU590-M9 96GB",
      /* 思元 590-M9：96GB HBM2e，FP16/BF16 314T、INT8 628T（dense）。
       * 无原生 FP8/FP4，FP8/FP4 档按 BF16 速率计。
       * 设备属性实测：12 cluster × 4 mcore = 48 cores；L2 48MB（50331648 B）；
       * memClock 1800MHz × 2 × 6144bit / 8 ≈ 2765GB/s，取 2760。
       * MLU-Link 公开口径 200GB/s/芯片（单向），双向按 400 计。
       * TDP 550W 为 cnmon 功率上限，公开资料同口径。
       * FP32 公开口径 64T，vector 取 64；L2 读带宽未公开，4000 为估算。
       * launchUs 取实测 host−device 差（M=1 约 17–18us）；kernelFloorUs 取实测
       * 最小 device kernel 时间（o_proj M=1 约 3us）。 */
      bf16: 314, fp8: 314, fp4: 314, bw: 2760, capacity: 96,
      l2Capacity: 48, l2Bw: 4000,
      vector: 64,
      supernodeSize: 8,
      scaleUp: 400, scaleOut: 50, h2d: 32, tdp: 550,
      cores: 48, launchUs: 18, kernelFloorUs: 3.0,
      collUs: 20,
      computeEff: 0.90, memEff: 0.78, commEff: 0.70,
      color: "#00a3e0"
    },
    {
      id: "ppu15", vendor: "PPU", name: "阿里 PPU 1.5 ZW-M890P 144GB",
      /* 平头哥真武 M890P（PPU 1.5）：144GB HBM3，支持 FP32/FP16/BF16/FP8/MXFP4。
       * 官方口径：片间互联 800GB/s，64 卡全带宽互联（单实例 9216GB = 64×144GB），
       * Scale-up 聚合 51.2TB/s（÷64 = 800GB/s/卡），Scale-out 12.8Tbps
       * （÷64 ≈ 25GB/s 单向，双向按 50 计）。
       * 设备属性实测：39 SM、L2 32MB、SM 1300MHz、memClock 1600MHz × 4096bit
       * → HBM 理论约 1638GB/s。官方未公开单卡 dense 算力，BF16 大 GEMM 实测约
       * 160T，故 bf16 取 160；FP8/FP4 按 BF16 的 2×/4× 估算为 320/640。
       * 2026-12-04 复核：SDK 2.2.1 的 acblas FP8 JIT 失败、hggc_mma 无 FP8/FP4
       * MMA，INT8 仅慢速回退（0.1TFLOP/s），暂无公开接口可实测，保留估算标注。
       * vector 按 39 SM × 128 FP32 lanes × 2 × 1.3GHz ≈ 13T 推导；L2 读带宽未公开，
       * 3276（2× HBM）为估算。launchUs 取实测 host−device 差（约 10us）；
       * kernelFloorUs 取实测最小 device kernel 时间（VEC m=1 约 5us）。 */
      bf16: 160, fp8: 320, fp4: 640, bw: 1638, capacity: 144,
      l2Capacity: 32, l2Bw: 3276,
      vector: 13,
      supernodeSize: 64,
      scaleUp: 800, scaleOut: 50, h2d: 64, tdp: 850,
      cores: 39, launchUs: 10, kernelFloorUs: 5.0,
      collUs: 15,
      computeEff: 0.90, memEff: 0.80, commEff: 0.75,
      color: "#ff8a3d"
    },
  ];

  /* ---------------- 内置模型（HuggingFace config 风格） ---------------- */
  const MODEL_PRESETS = [
    {
      id: "llama-3.1-8b",
      label: "Llama-3.1-8B",
      series: "Llama",
      config: {
        architectures: ["LlamaForCausalLM"],
        model_type: "llama",
        hidden_size: 4096,
        intermediate_size: 14336,
        num_hidden_layers: 32,
        num_attention_heads: 32,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 128256,
        max_position_embeddings: 131072,
        rms_norm_eps: 1e-5,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16",
        hidden_act: "silu"
      }
    },
    {
      id: "llama-3.1-70b",
      label: "Llama-3.1-70B",
      series: "Llama",
      config: {
        architectures: ["LlamaForCausalLM"],
        model_type: "llama",
        hidden_size: 8192,
        intermediate_size: 28672,
        num_hidden_layers: 80,
        num_attention_heads: 64,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 128256,
        max_position_embeddings: 131072,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "qwen2.5-7b",
      label: "Qwen2.5-7B",
      series: "Qwen",
      config: {
        architectures: ["Qwen2ForCausalLM"],
        model_type: "qwen2",
        hidden_size: 3584,
        intermediate_size: 18944,
        num_hidden_layers: 28,
        num_attention_heads: 28,
        num_key_value_heads: 4,
        head_dim: 128,
        vocab_size: 152064,
        max_position_embeddings: 131072,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "qwen2.5-72b",
      label: "Qwen2.5-72B",
      series: "Qwen",
      config: {
        architectures: ["Qwen2ForCausalLM"],
        model_type: "qwen2",
        hidden_size: 8192,
        intermediate_size: 29568,
        num_hidden_layers: 80,
        num_attention_heads: 64,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 152064,
        max_position_embeddings: 131072,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "qwen3-32b",
      label: "Qwen3-32B",
      series: "Qwen",
      config: {
        architectures: ["Qwen3ForCausalLM"],
        model_type: "qwen3",
        hidden_size: 5120,
        intermediate_size: 25600,
        num_hidden_layers: 64,
        num_attention_heads: 64,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 151936,
        max_position_embeddings: 131072,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "mixtral-8x7b",
      label: "Mixtral-8x7B (MoE)",
      series: "Mixtral",
      config: {
        architectures: ["MixtralForCausalLM"],
        model_type: "mixtral",
        hidden_size: 4096,
        intermediate_size: 14336,
        num_hidden_layers: 32,
        num_attention_heads: 32,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 32000,
        max_position_embeddings: 32768,
        num_local_experts: 8,
        num_experts_per_tok: 2,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "deepseek-v2-lite",
      label: "DeepSeek-V2-Lite (MLA MoE)",
      series: "DeepSeek",
      note: "官方激活参数 2.4B 未计共享专家；此处按 6 路由 + 2 共享计算得 2.7B",
      config: {
        architectures: ["DeepseekV2ForCausalLM"],
        model_type: "deepseek_v2",
        hidden_size: 2048,
        intermediate_size: 10944,
        moe_intermediate_size: 1408,
        num_hidden_layers: 27,
        num_attention_heads: 16,
        num_key_value_heads: 16,
        qk_nope_head_dim: 128,
        qk_rope_head_dim: 64,
        v_head_dim: 128,
        kv_lora_rank: 512,
        q_lora_rank: null,
        vocab_size: 102400,
        max_position_embeddings: 163840,
        n_routed_experts: 64,
        num_experts_per_tok: 6,
        n_shared_experts: 2,
        first_k_dense_replace: 1,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "deepseek-v3",
      label: "DeepSeek-V3 (671B MoE)",
      series: "DeepSeek",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        architectures: ["DeepseekV3ForCausalLM"],
        model_type: "deepseek_v3",
        hidden_size: 7168,
        intermediate_size: 18432,
        moe_intermediate_size: 2048,
        num_hidden_layers: 61,
        num_attention_heads: 128,
        num_key_value_heads: 128,
        qk_nope_head_dim: 128,
        qk_rope_head_dim: 64,
        v_head_dim: 128,
        kv_lora_rank: 512,
        q_lora_rank: 1536,
        vocab_size: 129280,
        max_position_embeddings: 163840,
        n_routed_experts: 256,
        num_experts_per_tok: 8,
        n_shared_experts: 1,
        first_k_dense_replace: 3,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },

    /* ================= 国内主流大模型 ================= */
    {
      id: "deepseek-r1",
      label: "DeepSeek-R1 (671B MoE)",
      series: "DeepSeek",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        architectures: ["DeepseekV3ForCausalLM"],
        model_type: "deepseek_v3",
        hidden_size: 7168,
        intermediate_size: 18432,
        moe_intermediate_size: 2048,
        num_hidden_layers: 61,
        num_attention_heads: 128,
        num_key_value_heads: 128,
        qk_nope_head_dim: 128,
        qk_rope_head_dim: 64,
        v_head_dim: 128,
        kv_lora_rank: 512,
        q_lora_rank: 1536,
        vocab_size: 129280,
        max_position_embeddings: 163840,
        n_routed_experts: 256,
        num_experts_per_tok: 8,
        n_shared_experts: 1,
        first_k_dense_replace: 3,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "deepseek-v3.1",
      label: "DeepSeek-V3.1 (671B MoE)",
      series: "DeepSeek",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        architectures: ["DeepseekV3ForCausalLM"],
        model_type: "deepseek_v3",
        hidden_size: 7168,
        intermediate_size: 18432,
        moe_intermediate_size: 2048,
        num_hidden_layers: 61,
        num_attention_heads: 128,
        num_key_value_heads: 128,
        qk_nope_head_dim: 128,
        qk_rope_head_dim: 64,
        v_head_dim: 128,
        kv_lora_rank: 512,
        q_lora_rank: 1536,
        vocab_size: 129280,
        max_position_embeddings: 163840,
        n_routed_experts: 256,
        num_experts_per_tok: 8,
        n_shared_experts: 1,
        first_k_dense_replace: 3,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "glm-4.5",
      label: "GLM-4.5 (355B MoE / 32B 激活)",
      series: "GLM",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        architectures: ["Glm4MoeForCausalLM"],
        model_type: "glm4_moe",
        hidden_size: 5120,
        intermediate_size: 12288,
        moe_intermediate_size: 1536,
        num_hidden_layers: 92,
        num_attention_heads: 96,
        num_key_value_heads: 8,
        head_dim: 128,
        partial_rotary_factor: 0.5,
        vocab_size: 151552,
        max_position_embeddings: 131072,
        n_routed_experts: 160,
        num_experts_per_tok: 8,
        n_shared_experts: 1,
        first_k_dense_replace: 3,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "glm-4.5-air",
      label: "GLM-4.5-Air (106B MoE / 12B 激活)",
      series: "GLM",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        architectures: ["Glm4MoeForCausalLM"],
        model_type: "glm4_moe",
        hidden_size: 3584,
        intermediate_size: 16384,
        moe_intermediate_size: 1536,
        num_hidden_layers: 48,
        num_attention_heads: 64,
        num_key_value_heads: 8,
        head_dim: 128,
        partial_rotary_factor: 0.5,
        vocab_size: 151552,
        max_position_embeddings: 131072,
        n_routed_experts: 128,
        num_experts_per_tok: 8,
        n_shared_experts: 1,
        first_k_dense_replace: 1,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "glm-4-9b",
      label: "GLM-4-9B (Dense)",
      series: "GLM",
      config: {
        architectures: ["Glm4ForCausalLM"],
        model_type: "glm4",
        hidden_size: 4096,
        intermediate_size: 13696,
        num_hidden_layers: 40,
        num_attention_heads: 32,
        num_key_value_heads: 2,
        head_dim: 128,
        partial_rotary_factor: 0.5,
        vocab_size: 151552,
        max_position_embeddings: 131072,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "kimi-k2",
      label: "Kimi K2 (1T MoE / 32B 激活)",
      series: "Kimi",
      defaultPrec: { weight: "mxfp4", act: "fp8", kv: "bf16" },
      config: {
        architectures: ["DeepseekV3ForCausalLM"],
        model_type: "deepseek_v3",
        hidden_size: 7168,
        intermediate_size: 18432,
        moe_intermediate_size: 2048,
        num_hidden_layers: 61,
        num_attention_heads: 64,
        num_key_value_heads: 64,
        qk_nope_head_dim: 128,
        qk_rope_head_dim: 64,
        v_head_dim: 128,
        kv_lora_rank: 512,
        q_lora_rank: 1536,
        vocab_size: 163840,
        max_position_embeddings: 131072,
        n_routed_experts: 384,
        num_experts_per_tok: 8,
        n_shared_experts: 1,
        first_k_dense_replace: 1,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "minimax-text-01",
      label: "MiniMax-Text-01 (456B MoE)",
      series: "MiniMax",
      note: "官方：80 层中每 7 层 Lightning Attention（线性注意力）+ 1 层全注意力，共 70 层线性 + 10 层全注意力；激活参数按 32 专家 top2 计算，官方 45.9B 含 MTP 等额外结构",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        architectures: ["MiniMaxText01ForCausalLM"],
        model_type: "minimax_text_01",
        hidden_size: 6144,
        intermediate_size: 9216,
        moe_intermediate_size: 9216,
        num_hidden_layers: 80,
        attn_hybrid_pattern: "7:1",
        num_attention_heads: 64,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 200064,
        max_position_embeddings: 1048576,
        n_routed_experts: 32,
        num_experts_per_tok: 2,
        n_shared_experts: 0,
        first_k_dense_replace: 0,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "minimax-m1",
      label: "MiniMax-M1 (456B MoE)",
      series: "MiniMax",
      note: "官方：80 层中每 7 层 Lightning Attention（线性注意力）+ 1 层全注意力；激活参数按 32 专家 top2 计算，官方 45.9B 含 MTP 等额外结构",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        architectures: ["MiniMaxM1ForCausalLM"],
        model_type: "minimax_m1",
        hidden_size: 6144,
        intermediate_size: 9216,
        moe_intermediate_size: 9216,
        num_hidden_layers: 80,
        attn_hybrid_pattern: "7:1",
        num_attention_heads: 64,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 200064,
        max_position_embeddings: 1048576,
        n_routed_experts: 32,
        num_experts_per_tok: 2,
        n_shared_experts: 0,
        first_k_dense_replace: 0,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "step-2",
      label: "Step-2 (321B MoE / 38B 激活)",
      series: "Step",
      note: "公开配置细节有限，按同量级 MoE 结构近似",
      config: {
        architectures: ["StepForCausalLM"],
        model_type: "step2",
        hidden_size: 7168,
        intermediate_size: 18432,
        moe_intermediate_size: 2560,
        num_hidden_layers: 61,
        num_attention_heads: 56,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 100352,
        max_position_embeddings: 65536,
        n_routed_experts: 96,
        num_experts_per_tok: 8,
        n_shared_experts: 0,
        first_k_dense_replace: 0,
        official_total_params: 321000000000,
        official_active_params: 38000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "step-3",
      label: "Step-3 (321B MoE / 38B 激活 · 多模态)",
      series: "Step",
      note: "官方 config：61 层、hidden 7168、64 头 / 1 个 KV 组（MFA）、词表 128815、96 路由专家 top-8、321B 总参 / 38B 激活；MFA 按标准 GQA（1 KV 组）近似；原生多模态，视觉塔按 Step3 Vision Encoder 结构估算（63 层 / 1792 维 / patch 14 / 728px）",
      config: {
        vision_config: {
          num_hidden_layers: 63, hidden_size: 1792, intermediate_size: 3072,
          num_attention_heads: 16, num_key_value_heads: 16, head_dim: 112,
          patch_size: 14, spatial_merge_size: 2, num_channels: 3,
          image_size: 728, max_image_size: 728, max_vit_seq_len: 2704,
          img_max_token_num: 676, out_hidden_size: 4096,
          projector_type: "mlp", estimated: true
        },
        architectures: ["Step3ForCausalLM"],
        model_type: "step3",
        hidden_size: 7168,
        intermediate_size: 18432,
        moe_intermediate_size: 2560,
        num_hidden_layers: 61,
        num_attention_heads: 64,
        num_key_value_heads: 1,
        head_dim: 128,
        vocab_size: 128815,
        max_position_embeddings: 65536,
        n_routed_experts: 96,
        num_experts_per_tok: 8,
        n_shared_experts: 0,
        first_k_dense_replace: 0,
        official_total_params: 321000000000,
        official_active_params: 38000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "qwen3-235b-a22b",
      label: "Qwen3-235B-A22B (MoE)",
      series: "Qwen",
      defaultPrec: { weight: "bf16", act: "bf16", kv: "bf16" },
      config: {
        architectures: ["Qwen3MoeForCausalLM"],
        model_type: "qwen3_moe",
        hidden_size: 4096,
        intermediate_size: 12288,
        moe_intermediate_size: 1536,
        num_hidden_layers: 94,
        num_attention_heads: 64,
        num_key_value_heads: 4,
        head_dim: 128,
        vocab_size: 151936,
        max_position_embeddings: 131072,
        n_routed_experts: 128,
        num_experts_per_tok: 8,
        n_shared_experts: 0,
        first_k_dense_replace: 0,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "qwen3-30b-a3b",
      label: "Qwen3-30B-A3B (MoE)",
      series: "Qwen",
      config: {
        architectures: ["Qwen3MoeForCausalLM"],
        model_type: "qwen3_moe",
        hidden_size: 2048,
        intermediate_size: 6144,
        moe_intermediate_size: 768,
        num_hidden_layers: 48,
        num_attention_heads: 32,
        num_key_value_heads: 4,
        head_dim: 128,
        vocab_size: 151936,
        max_position_embeddings: 131072,
        n_routed_experts: 128,
        num_experts_per_tok: 8,
        n_shared_experts: 0,
        first_k_dense_replace: 0,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },

    /* ========== 新一代模型（参数取自官方发布 / 权威技术报告） ========== */
    {
      id: "kimi-k3",
      label: "Kimi K3 (2.8T MoE / 104B 激活 · 多模态)",
      series: "Kimi",
      note: "官方：2.8T 总参、104B 激活、896 专家 top-16、93 层、69 层 KDA + 24 层 Gated MLA 混合注意力。此处 KDA 按线性注意力建模、Gated MLA 按 MLA 建模，层间按 3:1 交错近似；LatentMoE 按 routed_expert_hidden_size=3584 建模（hidden→latent 下投影 + latent→hidden 上投影，896 路由专家在 latent 空间、专家维 3072；2 个共享专家仍在 hidden 空间）。KV 存储：69 层 KDA 维护固定大小循环状态，24 层 MLA 维护 token 级 latent KV",
      defaultPrec: { weight: "mxfp4", act: "mxfp8", kv: "mxfp8" },
      config: {
        vision_config: {
          num_hidden_layers: 27, hidden_size: 1024, intermediate_size: 4096,
          num_attention_heads: 16, num_key_value_heads: 16, head_dim: 64,
          patch_size: 14, spatial_merge_size: 2, num_channels: 3,
          image_size: 448, max_image_size: 448, max_vit_seq_len: 1024,
          img_max_token_num: 256, out_hidden_size: 7168,
          projector_type: "patchmergerv2", estimated: true
        },
        architectures: ["DeepseekV3ForCausalLM"],
        model_type: "deepseek_v3",
        hidden_size: 7168,
        intermediate_size: 18432,
        moe_intermediate_size: 3072,
        /* LatentMoE：路由专家在 3584 维 latent 空间计算（hidden 7168）。 */
        routed_expert_hidden_size: 3584,
        latent_moe_use_norm: true,
        num_hidden_layers: 93,
        attn_hybrid_pattern: "3:1",
        attn_hybrid_start: "full",
        /* 线性层为 KDA（Kimi Delta Attention），不是 MLA 投影。 */
        linear_attn_kind: "kda",
        num_attention_heads: 64,
        num_key_value_heads: 64,
        qk_nope_head_dim: 128,
        qk_rope_head_dim: 64,
        v_head_dim: 128,
        kv_lora_rank: 512,
        q_lora_rank: 1536,
        vocab_size: 163840,
        max_position_embeddings: 1048576,
        n_routed_experts: 896,
        num_experts_per_tok: 16,
        n_shared_experts: 2,
        first_k_dense_replace: 1,
        official_total_params: 2800000000000,
        official_active_params: 104000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "kimi-k3.1-pro",
      label: "Kimi K3.1 Pro (2.8T MoE / 104B 激活 · 多模态)",
      series: "Kimi",
      note: "官方：K3 的后训练版本，同为 2.8T 总参、104B 激活、896 专家 top-16、93 层；采用 KDA（线性注意力）+ DSA 类稀疏门控 MLA（top-k 2048）混合，层间按 3:1 交错近似；LatentMoE 按 routed_expert_hidden_size=3584 建模（hidden→latent 下投影 + latent→hidden 上投影，896 路由专家在 latent 空间、专家维 3072，Dispatch/Combine 载荷按 latent 维计；2 个共享专家仍在 hidden 空间）。KV 存储：69 层 KDA 维护固定大小循环状态（不随序列增长），24 层 MLA/DSA 维护 token 级 latent KV",
      defaultPrec: { weight: "mxfp4", act: "mxfp8", kv: "mxfp8" },
      config: {
        vision_config: {
          num_hidden_layers: 27, hidden_size: 1024, intermediate_size: 4096,
          num_attention_heads: 16, num_key_value_heads: 16, head_dim: 64,
          patch_size: 14, spatial_merge_size: 2, num_channels: 3,
          image_size: 448, max_image_size: 448, max_vit_seq_len: 1024,
          img_max_token_num: 256, out_hidden_size: 7168,
          projector_type: "patchmergerv2", estimated: true
        },
        sparse_attn_topk: 2048,
        sparse_attn_indexer: true,
        attn_hybrid_full_type: "sparse",
        architectures: ["DeepseekV3ForCausalLM"],
        model_type: "deepseek_v3",
        hidden_size: 7168,
        intermediate_size: 18432,
        moe_intermediate_size: 3072,
        /* LatentMoE：路由专家在 3584 维 latent 空间计算（hidden 7168）。 */
        routed_expert_hidden_size: 3584,
        latent_moe_use_norm: true,
        num_hidden_layers: 93,
        attn_hybrid_pattern: "3:1",
        attn_hybrid_start: "full",
        /* 线性层为 KDA（Kimi Delta Attention），不是 MLA 投影。 */
        linear_attn_kind: "kda",
        num_attention_heads: 64,
        num_key_value_heads: 64,
        qk_nope_head_dim: 128,
        qk_rope_head_dim: 64,
        v_head_dim: 128,
        kv_lora_rank: 512,
        q_lora_rank: 1536,
        vocab_size: 163840,
        max_position_embeddings: 1048576,
        n_routed_experts: 896,
        num_experts_per_tok: 16,
        n_shared_experts: 2,
        first_k_dense_replace: 1,
        official_total_params: 2800000000000,
        official_active_params: 104000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "kimi-k3.1-pro-10t",
      label: "Kimi K3.1 Pro 10T (10.1T MoE / 210B 激活 · 多模态 · 外推)",
      series: "Kimi",
      note: "外推假设模型（非官方发布）：以 Kimi K3.1 Pro 为模板，保持单专家大小（latent 3584 × 专家维 3072）与激活专家比例（16/896≈1.79%）不变，把路由专家从 896 扩到 3300、top-k 从 16 扩到 59，总参约 10.1T、激活约 210B。层数 93、hidden 7168、2 个共享专家、KDA+DSA 混合、LatentMoE、KV 结构均与 K3.1 Pro 相同；仅用于 10T 级容量规划",
      defaultPrec: { weight: "mxfp4", act: "mxfp8", kv: "mxfp8" },
      config: {
        vision_config: {
          num_hidden_layers: 27, hidden_size: 1024, intermediate_size: 4096,
          num_attention_heads: 16, num_key_value_heads: 16, head_dim: 64,
          patch_size: 14, spatial_merge_size: 2, num_channels: 3,
          image_size: 448, max_image_size: 448, max_vit_seq_len: 1024,
          img_max_token_num: 256, out_hidden_size: 7168,
          projector_type: "patchmergerv2", estimated: true
        },
        sparse_attn_topk: 2048,
        sparse_attn_indexer: true,
        attn_hybrid_full_type: "sparse",
        architectures: ["DeepseekV3ForCausalLM"],
        model_type: "deepseek_v3",
        hidden_size: 7168,
        intermediate_size: 18432,
        moe_intermediate_size: 3072,
        routed_expert_hidden_size: 3584,
        latent_moe_use_norm: true,
        num_hidden_layers: 93,
        attn_hybrid_pattern: "3:1",
        attn_hybrid_start: "full",
        linear_attn_kind: "kda",
        num_attention_heads: 64,
        num_key_value_heads: 64,
        qk_nope_head_dim: 128,
        qk_rope_head_dim: 64,
        v_head_dim: 128,
        kv_lora_rank: 512,
        q_lora_rank: 1536,
        vocab_size: 163840,
        max_position_embeddings: 1048576,
        /* 896 → 3300 专家；top-16 → 59，保持激活专家比例不变。 */
        n_routed_experts: 3300,
        num_experts_per_tok: 59,
        n_shared_experts: 2,
        first_k_dense_replace: 1,
        official_total_params: 10060000000000,
        official_active_params: 210500000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "glm-5.3",
      label: "GLM-5.3 (753B MoE / 40B 激活)",
      series: "GLM",
      note: "官方：沿用 GLM-5.2 基座，753B 总参、约 40B 激活、256 路由专家 top-8 + 1 共享、78 层；架构为 glm_moe_dsa，即 MLA + DeepSeek 稀疏注意力（DSA lightning indexer，top-k 2048）",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        sparse_attn_topk: 2048,
        sparse_attn_indexer: true,
        /* 官方 config：DSA indexer 32 heads × head_dim 128，index_topk=2048。 */
        index_n_heads: 32,
        index_head_dim: 128,
        architectures: ["Glm4MoeForCausalLM"],
        model_type: "glm_moe_dsa",
        hidden_size: 5120,
        intermediate_size: 14336,
        moe_intermediate_size: 2520,
        num_hidden_layers: 78,
        num_attention_heads: 96,
        num_key_value_heads: 8,
        head_dim: 128,
        q_lora_rank: 1536,
        kv_lora_rank: 512,
        qk_nope_head_dim: 128,
        qk_rope_head_dim: 64,
        v_head_dim: 128,
        partial_rotary_factor: 0.5,
        vocab_size: 151552,
        max_position_embeddings: 1048576,
        n_routed_experts: 256,
        num_experts_per_tok: 8,
        n_shared_experts: 1,
        first_k_dense_replace: 3,
        official_total_params: 753000000000,
        official_active_params: 40000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "glm-5.3-flash",
      label: "GLM-5.3 Flash (320B MoE / 18B 激活 · 多模态)",
      series: "GLM",
      note: "官方 config：45 层（34 层 KDA 线性注意力 + 11 层 DSA 稀疏注意力，3:1 交错）、hidden 4096、64 头；DSA 稀疏层为 MLA（q_lora 1536 / kv_lora 512 / qk_nope 256 / v 256），KDA 线性层用独立 q/k/v 投影 + 短卷积 + L2 norm + 输出门；288 路由专家 top-8 + 1 共享、专家维 2048、前 3 层 Dense、320B 总参 / 18B 激活、1M 上下文、原生多模态；视觉塔为估算结构",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        vision_config: {
          num_hidden_layers: 24, hidden_size: 1536, intermediate_size: 13696,
          num_attention_heads: 12, num_key_value_heads: 12, head_dim: 128,
          patch_size: 14, spatial_merge_size: 2, num_channels: 3,
          image_size: 1120, max_image_size: 1120, max_vit_seq_len: 6400,
          img_max_token_num: 1600, out_hidden_size: 4096,
          projector_type: "mlp", estimated: true
        },
        sparse_attn_topk: 2048,
        sparse_attn_indexer: true,
        index_head_dim: 128,
        index_n_heads: 32,
        attn_hybrid_pattern: "3:1",
        attn_hybrid_full_type: "sparse",
        /* 34 个线性层为 KDA（Kimi Delta Attention），不是 MLA 投影。 */
        linear_attn_kind: "kda",
        architectures: ["Glm5NextForConditionalGeneration"],
        model_type: "glm5_next",
        hidden_size: 4096,
        intermediate_size: 12288,
        moe_intermediate_size: 2048,
        num_hidden_layers: 45,
        num_attention_heads: 64,
        num_key_value_heads: 64,
        head_dim: 256,
        q_lora_rank: 1536,
        kv_lora_rank: 512,
        qk_nope_head_dim: 256,
        qk_rope_head_dim: 0,
        v_head_dim: 256,
        vocab_size: 154880,
        max_position_embeddings: 1048576,
        n_routed_experts: 288,
        num_experts_per_tok: 8,
        n_shared_experts: 1,
        first_k_dense_replace: 3,
        official_total_params: 320000000000,
        official_active_params: 18000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "deepseek-v4.1",
      label: "DeepSeek-V4.1 (552B MoE / 8B-16B 激活 · 多模态)",
      series: "DeepSeek",
      note: "官方 config：40 层 Causal-Encoder-Decoder（20 encoder + 20 decoder），hidden 5120、64 头、head_dim 512、q_lora 1280 / o_lora 1024，384 路由专家 top-6 + 1 共享、专家维 2304；CSA2 稀疏注意力 top-512、Indexer 32 头 × 128 维，sliding_window=128。前 2 层为 SWA-only，其余层为 SWA + CSA2/HCA 压缩分支（global kv_compress_ratio=2 近似逐层压缩比，并显式计入 mHC 压缩器）。mHC 按 hc_mult=4 建模（pre/post/comb 多流残差）。Prefill 只跑 encoder 20 层（激活 8B），Decode 40 层（激活 16B）；官方权重 MXFP4、激活 MXFP8、global KV FP4。Engram（196B，FP8 查表，约 203GB，常驻 Host DDR）已建模",
      defaultPrec: { weight: "mxfp4", act: "mxfp8", kv: "mxfp4" },
      config: {
        vision_config: {
          num_hidden_layers: 24, hidden_size: 1024, intermediate_size: 4096,
          num_attention_heads: 16, num_key_value_heads: 16, head_dim: 64,
          patch_size: 14, spatial_merge_size: 2, num_channels: 3,
          image_size: 448, max_image_size: 448, max_vit_seq_len: 1024,
          img_max_token_num: 256, out_hidden_size: 5120,
          projector_type: "mlp", estimated: true
        },
        sparse_attn_topk: 512,
        sparse_attn_indexer: true,
        /* 官方 config：Indexer 32 heads × head_dim 128，index_topk=512。 */
        index_n_heads: 32,
        index_head_dim: 128,
        /* lightning indexer 独立精度（默认 MXFP4）。 */
        indexer_prec: "mxfp4",
        /* 官方 config：sliding_window=128；前 2 层为 SWA-only，其余层在
         * 压缩历史之外再叠加 128 token 的原始窗口。 */
        sliding_window: 128,
        sparse_window: 128,
        swa_pattern: [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
          0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        /* CSA2 对 KV Cache 序列长度做压缩：每 2 个 token 合并为 1 个 KV 条目。 */
        kv_compress_ratio: 2,
        /* mHC：残差流扩成 4 条（hc_mult=4），每个子层前后做 pre/post/comb。 */
        hc_mult: 4,
        architectures: ["DeepseekV41ForCausalLM"],
        model_type: "deepseek_v41",
        hidden_size: 5120,
        intermediate_size: 2304,
        moe_intermediate_size: 2304,
        num_hidden_layers: 40,
        num_attention_heads: 64,
        num_key_value_heads: 1,
        head_dim: 512,
        qk_nope_head_dim: 448,
        qk_rope_head_dim: 64,
        v_head_dim: 512,
        kv_lora_rank: 512,
        q_lora_rank: 1280,
        o_lora_rank: 1024,
        vocab_size: 129280,
        max_position_embeddings: 1048576,
        n_routed_experts: 384,
        num_experts_per_tok: 6,
        n_shared_experts: 1,
        first_k_dense_replace: 0,
        official_total_params: 552000000000,
        official_active_params: 16000000000,
        /* Engram：196B 条件记忆（n-gram 查表），不参与矩阵计算。
         * 2 个模块插在第 1 / 14 层；每个 token 最多 4 次 hashed n-gram lookup，
         * 每次返回 8 头 × 256 维向量。官方表约 203GB，按 FP8（1B/参数）常驻
         * Host DDR，按需经 PCIe 搬到设备。 */
        engram: {
          params: 196000000000,
          layers: [1, 14],
          lookups: 4,
          heads: 8,
          dim: 256,
          bytes: 1,
          table_gb: 203
        },
        /* Causal-Encoder-Decoder + cross-layer KV sharing：
         * Prefill 只计算前 20 层（encoder 段），这些层产出 KV Cache；
         * 后续 20 层（decoder 段）的 global KV 由 encoder 末层隐状态逐层投影，
         * 不再参与 Prefill 计算。Decode 仍逐层前向全部 40 层。 */
        prefill_layers: 20,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "deepseek-v4-flash",
      label: "DeepSeek-V4 Flash (284B MoE / 13B 激活)",
      series: "DeepSeek",
      note: "官方 config：284B 总参、13B 激活、43 层、hidden 4096、64 头 / 单 KV 头、head_dim 512 的 MLA（qk_nope 448 + qk_rope 64 / v 512）、256 路由专家 top-6 + 1 共享、1M 上下文；CSA 稀疏注意力按 top-k 2048 建模，mHC 按 hc_mult=4 + kv_compress_ratio=2 建模",
      defaultPrec: { weight: "mxfp4", act: "mxfp8", kv: "mxfp8" },
      config: {
        sparse_attn_topk: 2048,
        sparse_attn_indexer: true,
        kv_compress_ratio: 2,
        hc_mult: 4,
        architectures: ["DeepseekV4ForCausalLM"],
        model_type: "deepseek_v4",
        hidden_size: 4096,
        intermediate_size: 12288,
        moe_intermediate_size: 2176,
        num_hidden_layers: 43,
        num_attention_heads: 64,
        num_key_value_heads: 1,
        head_dim: 512,
        qk_nope_head_dim: 448,
        qk_rope_head_dim: 64,
        v_head_dim: 512,
        kv_lora_rank: 512,
        q_lora_rank: 1024,
        vocab_size: 129280,
        max_position_embeddings: 1048576,
        n_routed_experts: 256,
        num_experts_per_tok: 6,
        n_shared_experts: 1,
        first_k_dense_replace: 1,
        official_total_params: 284000000000,
        official_active_params: 13000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "deepseek-v4.1-flash-10t",
      label: "DeepSeek V4.1 Flash 10T (10.1T MoE / 250B 激活 · 外推)",
      series: "DeepSeek",
      note: "外推假设模型（非官方发布）：以 DeepSeek V4 Flash（V4.1 同代结构）为模板，保持单专家大小（hidden 4096 × 专家维 2176）与激活专家比例（6/256≈2.34%）不变，把路由专家从 256 扩到 9000、top-6 扩到 211，总参约 10.1T、激活约 250B。43 层（1 dense + 42 MoE）、hidden 4096、64 头 / head_dim 512、MLA（q_lora 1024 / kv_lora 512）、CSA 稀疏 top-2048、kv_compress_ratio=2、mHC hc_mult=4 均与 V4 Flash 相同；仅用于 10T 级容量规划",
      defaultPrec: { weight: "mxfp4", act: "mxfp8", kv: "mxfp4" },
      config: {
        sparse_attn_topk: 2048,
        sparse_attn_indexer: true,
        kv_compress_ratio: 2,
        hc_mult: 4,
        architectures: ["DeepseekV4ForCausalLM"],
        model_type: "deepseek_v4",
        hidden_size: 4096,
        intermediate_size: 12288,
        moe_intermediate_size: 2176,
        num_hidden_layers: 43,
        num_attention_heads: 64,
        num_key_value_heads: 1,
        head_dim: 512,
        qk_nope_head_dim: 448,
        qk_rope_head_dim: 64,
        v_head_dim: 512,
        kv_lora_rank: 512,
        q_lora_rank: 1024,
        vocab_size: 129280,
        max_position_embeddings: 1048576,
        /* 256 → 9000 专家；top-6 → 211，保持激活专家比例不变。 */
        n_routed_experts: 9000,
        num_experts_per_tok: 211,
        n_shared_experts: 1,
        first_k_dense_replace: 1,
        official_total_params: 10120000000000,
        official_active_params: 249700000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "deepseek-v4-pro",
      label: "DeepSeek-V4 Pro (1.6T MoE / 49B 激活)",
      series: "DeepSeek",
      note: "官方 config：1.6T 总参、49B 激活、61 层、hidden 7168、64 头 / 单 KV 头、head_dim 512 的 MLA、384 路由专家 top-6 + 1 共享、1M 上下文；CSA/HCA 混合注意力按 MLA + top-k 2048 稀疏近似，mHC 按 hc_mult=4 + kv_compress_ratio=2 建模",
      defaultPrec: { weight: "mxfp4", act: "mxfp8", kv: "mxfp8" },
      config: {
        sparse_attn_topk: 2048,
        sparse_attn_indexer: true,
        kv_compress_ratio: 2,
        hc_mult: 4,
        architectures: ["DeepseekV4ForCausalLM"],
        model_type: "deepseek_v4",
        hidden_size: 7168,
        intermediate_size: 18432,
        moe_intermediate_size: 3296,
        num_hidden_layers: 61,
        num_attention_heads: 64,
        num_key_value_heads: 1,
        head_dim: 512,
        qk_nope_head_dim: 448,
        qk_rope_head_dim: 64,
        v_head_dim: 512,
        kv_lora_rank: 512,
        q_lora_rank: 1536,
        vocab_size: 129280,
        max_position_embeddings: 1048576,
        n_routed_experts: 384,
        num_experts_per_tok: 6,
        n_shared_experts: 1,
        first_k_dense_replace: 3,
        official_total_params: 1600000000000,
        official_active_params: 49000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "minimax-m3.1-flash",
      label: "MiniMax M3.1 Flash (428B MoE / 23B 激活 · 多模态)",
      series: "MiniMax",
      note: "官方：428B 总参、23B 激活、1M 上下文、原生多模态；60 层（3 层 Dense + 57 层 MoE）、128 路由专家 top-4 + 1 共享；每层均采用 MSA（MiniMax Sparse Attention，索引分支选块 + 稀疏分支计算）",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        vision_config: {
          num_hidden_layers: 24, hidden_size: 1024, intermediate_size: 4096,
          num_attention_heads: 16, num_key_value_heads: 16, head_dim: 64,
          patch_size: 14, spatial_merge_size: 2, num_channels: 3,
          image_size: 448, max_image_size: 448, max_vit_seq_len: 1024,
          img_max_token_num: 256, out_hidden_size: 6144,
          projector_type: "mlp", estimated: true
        },
        sparse_attn_topk: 2048,
        sparse_attn_indexer: true,
        architectures: ["MiniMaxM1ForCausalLM"],
        model_type: "minimax_m1",
        hidden_size: 6144,
        intermediate_size: 9216,
        moe_intermediate_size: 3104,
        /* M3.1 Flash 的 MSA 使用 per-head QK RMSNorm（minimax_m2 同构）。 */
        qk_norm: true,
        num_hidden_layers: 60,
        num_attention_heads: 64,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 200064,
        max_position_embeddings: 1048576,
        n_routed_experts: 128,
        num_experts_per_tok: 4,
        n_shared_experts: 1,
        first_k_dense_replace: 3,
        official_total_params: 428000000000,
        official_active_params: 23000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "minimax-m4",
      label: "MiniMax M4 (2.74T MoE / 66B 激活 · 多模态)",
      series: "MiniMax",
      note: "官方：2.74T 总参、66B 激活、1M 上下文、原生多模态；68 层（4 层 Dense + 64 层 MoE）、hidden 7168、128 查询头共享 1 个 KV 头（head_dim 256）、384 路由专家 top-4 + 1 共享、专家中间维 5120；全部注意力层采用 MSA2（共享 KV 的 MQA + 细粒度块稀疏 + 压缩多头索引 + 提前两层索引预测），单 Token KV 需求约为上代的 1/4；视觉塔为 ViT-H 估算结构。权重尚未发布，结构取自公开技术资料",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        vision_config: {
          num_hidden_layers: 32, hidden_size: 1280, intermediate_size: 5120,
          num_attention_heads: 16, num_key_value_heads: 16, head_dim: 80,
          patch_size: 14, spatial_merge_size: 2, num_channels: 3,
          image_size: 448, max_image_size: 448, max_vit_seq_len: 1024,
          img_max_token_num: 256, out_hidden_size: 7168,
          projector_type: "mlp", estimated: true
        },
        sparse_attn_topk: 2048,
        sparse_attn_indexer: true,
        architectures: ["MiniMaxM4ForCausalLM"],
        model_type: "minimax_m4",
        hidden_size: 7168,
        intermediate_size: 5120,
        moe_intermediate_size: 5120,
        /* MSA2 沿用 per-head QK RMSNorm。 */
        qk_norm: true,
        num_hidden_layers: 68,
        num_attention_heads: 128,
        num_key_value_heads: 1,
        head_dim: 256,
        vocab_size: 200064,
        max_position_embeddings: 1048576,
        n_routed_experts: 384,
        num_experts_per_tok: 4,
        n_shared_experts: 1,
        first_k_dense_replace: 4,
        official_total_params: 2740000000000,
        official_active_params: 66000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "qwen3.6",
      label: "Qwen3.6-35B-A3B (MoE · 多模态)",
      series: "Qwen",
      note: "官方开源版本：35B 总参、约 3B 激活、40 层、256 路由专家 top-8 + 1 共享、262K 上下文；采用 GDN 线性注意力与全注意力 3:1 混合（每 3 层线性 + 1 层全注意力），视觉塔为估算结构",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        vision_config: {
          num_hidden_layers: 27, hidden_size: 1152, intermediate_size: 4304,
          num_attention_heads: 16, num_key_value_heads: 16, head_dim: 72,
          patch_size: 16, spatial_merge_size: 2, num_channels: 3,
          image_size: 1024, max_image_size: 1024, max_vit_seq_len: 4096,
          img_max_token_num: 1024, out_hidden_size: 2048,
          projector_type: "mlp", estimated: true
        },
        architectures: ["Qwen3MoeForCausalLM"],
        model_type: "qwen3_moe",
        hidden_size: 2048,
        intermediate_size: 6144,
        moe_intermediate_size: 512,
        num_hidden_layers: 40,
        attn_hybrid_pattern: "3:1",
        num_attention_heads: 32,
        num_key_value_heads: 4,
        head_dim: 128,
        vocab_size: 151936,
        max_position_embeddings: 262144,
        n_routed_experts: 256,
        num_experts_per_tok: 8,
        n_shared_experts: 1,
        first_k_dense_replace: 0,
        /* Qwen3.5/Next：attention 输出门 + 共享专家门。 */
        attn_output_gate: true,
        shared_expert_gate: true,
        official_total_params: 35000000000,
        official_active_params: 3000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "qwen3.8",
      label: "Qwen3.8-Max (2.4T MoE / 95B 激活 · 多模态)",
      series: "Qwen",
      note: "官方：2.4T 总参、95B 激活、1M 上下文、GDN+QSA 混合稀疏注意力（QSA 稀疏全注意力 top-k 2048，与 GDN 线性层 3:1 交错）；另有 51B N-gram Embedding（16 头 × 160 维，FP8 查表，约 51GB，常驻 Host DDR，未计入 2.4T 主模型）",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        vision_config: {
          num_hidden_layers: 27, hidden_size: 1152, intermediate_size: 4304,
          num_attention_heads: 16, num_key_value_heads: 16, head_dim: 72,
          patch_size: 16, spatial_merge_size: 2, num_channels: 3,
          image_size: 1024, max_image_size: 1024, max_vit_seq_len: 4096,
          img_max_token_num: 1024, out_hidden_size: 7168,
          projector_type: "mlp", estimated: true
        },
        sparse_attn_topk: 2048,
        sparse_attn_indexer: true,
        attn_hybrid_pattern: "3:1",
        /* 51B N-gram Embedding：bigram + trigram 各一次查表，16 头 × 160 维，FP8。 */
        engram: {
          params: 51200000000,
          layers: [0],
          lookups: 2,
          heads: 16,
          dim: 160,
          bytes: 1,
          table_gb: 51.2
        },
        architectures: ["Qwen3MoeForCausalLM"],
        model_type: "qwen3_moe",
        attn_output_gate: true,
        shared_expert_gate: true,
        hidden_size: 7168,
        intermediate_size: 18432,
        moe_intermediate_size: 2240,
        num_hidden_layers: 96,
        num_attention_heads: 128,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 151936,
        max_position_embeddings: 1048576,
        n_routed_experts: 512,
        num_experts_per_tok: 16,
        n_shared_experts: 1,
        first_k_dense_replace: 0,
        official_total_params: 2400000000000,
        official_active_params: 95000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "qwen3.8-flash",
      label: "Qwen3.8 Flash (125B MoE / 6B 激活 · 多模态)",
      series: "Qwen",
      note: "官方 config：主模型 125B 总参、每 token 激活 6B，48 层（36 层 GDN 线性注意力 + 12 层 QSA 稀疏注意力，3:1 交错）；另有 51B N-gram Embedding（16 头 × 160 维，FP8 查表，约 51GB，常驻 Host DDR，未计入 125B 主模型）；262K 上下文可扩至 1M",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        vision_config: {
          num_hidden_layers: 27, hidden_size: 1152, intermediate_size: 4304,
          num_attention_heads: 16, num_key_value_heads: 16, head_dim: 72,
          patch_size: 16, spatial_merge_size: 2, num_channels: 3,
          image_size: 1024, max_image_size: 1024, max_vit_seq_len: 4096,
          img_max_token_num: 1024, out_hidden_size: 3072,
          projector_type: "mlp", estimated: true
        },
        sparse_attn_topk: 2048,
        sparse_attn_indexer: true,
        attn_hybrid_pattern: "3:1",
        /* 51B N-gram Embedding：bigram + trigram 各一次查表，16 头 × 160 维，FP8。 */
        engram: {
          params: 51200000000,
          layers: [0],
          lookups: 2,
          heads: 16,
          dim: 160,
          bytes: 1,
          table_gb: 51.2
        },
        architectures: ["Qwen3MoeForCausalLM"],
        model_type: "qwen3_moe",
        attn_output_gate: true,
        hidden_size: 3072,
        intermediate_size: 9216,
        /* 官方未逐项给出专家维；按 48 层 / 256 专家反解到 1088，使总参贴近 125B。 */
        moe_intermediate_size: 1088,
        num_hidden_layers: 48,
        num_attention_heads: 48,
        num_key_value_heads: 4,
        head_dim: 128,
        vocab_size: 151936,
        max_position_embeddings: 262144,
        n_routed_experts: 256,
        num_experts_per_tok: 8,
        n_shared_experts: 0,
        first_k_dense_replace: 0,
        official_total_params: 125000000000,
        official_active_params: 6000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "qwen4-35b-a3b",
      label: "Qwen4-35B-A3B (MoE · 多模态)",
      series: "Qwen",
      note: "官方开源（2026-12-04）：35B 主干 / 约 3B 激活、40 层 = 10×(3×Gated DeltaNet + 1×Qwen Sparse Attention)，256 路由专家 top-8 + 1 共享，原生 1M 上下文；另有约 20.5B N-gram Embedding（FP8、每 token 读 16 行，常驻 Host DDR，未计入 35B）与约 2B MTP（未单独建模）；Gated Residual 将残差流扩为 4 条（hc_mult=4）；视觉塔为同系列估算结构",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        vision_config: {
          num_hidden_layers: 27, hidden_size: 1152, intermediate_size: 4304,
          num_attention_heads: 16, num_key_value_heads: 16, head_dim: 72,
          patch_size: 16, spatial_merge_size: 2, num_channels: 3,
          image_size: 1024, max_image_size: 1024, max_vit_seq_len: 4096,
          img_max_token_num: 1024, out_hidden_size: 2048,
          projector_type: "mlp", estimated: true
        },
        architectures: ["Qwen4ExpForConditionalGeneration"],
        model_type: "qwen4_exp",
        sparse_attn_topk: 2048,
        sparse_attn_indexer: true,
        index_n_heads: 32,
        index_head_dim: 128,
        attn_hybrid_pattern: "3:1",
        attn_hybrid_full_type: "sparse",
        /* Gated Residual：四条并行残差流，动态读写门控。 */
        hc_mult: 4,
        /* 20.5B N-gram Embedding：每 token 读 16 行（16 头 × 160 维），FP8。 */
        engram: {
          params: 20500000000,
          layers: [1],
          lookups: 1,
          heads: 16,
          dim: 160,
          bytes: 1,
          table_gb: 20.5
        },
        hidden_size: 2048,
        intermediate_size: 6144,
        moe_intermediate_size: 512,
        num_hidden_layers: 40,
        num_attention_heads: 32,
        num_key_value_heads: 4,
        head_dim: 128,
        qk_norm: true,
        attn_output_gate: true,
        shared_expert_gate: true,
        vocab_size: 248320,
        max_position_embeddings: 1048576,
        n_routed_experts: 256,
        num_experts_per_tok: 8,
        n_shared_experts: 1,
        first_k_dense_replace: 0,
        official_total_params: 35000000000,
        official_active_params: 3000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "qwen4-max",
      label: "Qwen4-Max (2.4T MoE / 71B 激活 · 多模态)",
      series: "Qwen",
      note: "官方（2026-11-16）：2.4T 主干 / 71B 激活、原生 1M 上下文与视觉；GDN + QSA 3:1 混合（QSA 按 block 选 top-k 2048）、Gated Residual 四条残差流（hc_mult=4）；另有 328B N-gram Embedding（FP8，常驻 Host DDR，未计入 2.4T）。官方未公开层数/专家数/隐藏维/词表，此处按同规模 Qwen3.8-Max 结构（92 层、hidden 8192、512 专家、词表 248320）并将 top-k 下调至 8 以反解 71B 激活；视觉塔为估算结构",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        vision_config: {
          num_hidden_layers: 27, hidden_size: 1152, intermediate_size: 4304,
          num_attention_heads: 16, num_key_value_heads: 16, head_dim: 72,
          patch_size: 16, spatial_merge_size: 2, num_channels: 3,
          image_size: 1024, max_image_size: 1024, max_vit_seq_len: 4096,
          img_max_token_num: 1024, out_hidden_size: 8192,
          projector_type: "mlp", estimated: true
        },
        sparse_attn_topk: 2048,
        sparse_attn_indexer: true,
        index_n_heads: 32,
        index_head_dim: 128,
        attn_hybrid_pattern: "3:1",
        attn_hybrid_full_type: "sparse",
        /* Gated Residual：四条并行残差流，动态读写门控。 */
        hc_mult: 4,
        /* 328B N-gram Embedding：FP8 查表，常驻 Host DDR。 */
        engram: {
          params: 328000000000,
          layers: [1],
          lookups: 1,
          heads: 16,
          dim: 160,
          bytes: 1,
          table_gb: 328
        },
        architectures: ["Qwen4ExpForConditionalGeneration"],
        model_type: "qwen4_exp",
        hidden_size: 8192,
        intermediate_size: 18432,
        moe_intermediate_size: 2048,
        num_hidden_layers: 92,
        num_attention_heads: 64,
        num_key_value_heads: 4,
        head_dim: 256,
        qk_norm: true,
        attn_output_gate: true,
        shared_expert_gate: true,
        vocab_size: 248320,
        max_position_embeddings: 1048576,
        n_routed_experts: 512,
        num_experts_per_tok: 8,
        n_shared_experts: 1,
        first_k_dense_replace: 0,
        official_total_params: 2400000000000,
        official_active_params: 71000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "longcat-flash",
      label: "LongCat-Flash (560B MoE / 27B 激活)",
      series: "LongCat",
      note: "官方 config：560B 参数池、约 27B 激活、512 路由专家 top-12 + 256 个 Zero-Computation Experts（zero_expert_num=256，命中即直通、不产生专家计算）、MLA（q_lora 1536 / kv_lora 512）、128K 上下文；此处按 28 个 MoE 层近似以匹配 560B 规模",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        architectures: ["LongcatFlashForCausalLM"],
        model_type: "longcat_flash",
        hidden_size: 6144,
        intermediate_size: 12288,
        moe_intermediate_size: 2048,
        num_hidden_layers: 28,
        num_attention_heads: 64,
        num_key_value_heads: 64,
        head_dim: 128,
        q_lora_rank: 1536,
        kv_lora_rank: 512,
        qk_nope_head_dim: 128,
        qk_rope_head_dim: 64,
        v_head_dim: 128,
        vocab_size: 131072,
        max_position_embeddings: 131072,
        n_routed_experts: 512,
        num_experts_per_tok: 12,
        zero_expert_num: 256,
        /* 公开资料只给出 18.6B–31.3B（均值 27B）的激活区间，未给零专家命中率；
         * 这里按 top-k 上界计（不折减专家计算），零专家只计入 router 规模。 */
        zero_expert_share: 0,
        n_shared_experts: 0,
        first_k_dense_replace: 0,
        official_total_params: 560000000000,
        official_active_params: 27000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "longcat-2.0",
      label: "LongCat-2.0 (1.6T MoE / 48B 激活 · 多模态)",
      series: "LongCat",
      note: "官方：1.6T 总参、约 48B 激活、原生多模态、1M 上下文；结构按 LongCat-Flash 演进估算（MLA + 640 专家 top-16），视觉塔为估算",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        vision_config: {
          num_hidden_layers: 24, hidden_size: 1024, intermediate_size: 4096,
          num_attention_heads: 16, num_key_value_heads: 16, head_dim: 64,
          patch_size: 14, spatial_merge_size: 2, num_channels: 3,
          image_size: 448, max_image_size: 448, max_vit_seq_len: 1024,
          img_max_token_num: 256, out_hidden_size: 7168,
          projector_type: "mlp", estimated: true
        },
        architectures: ["LongcatFlashForCausalLM"],
        model_type: "longcat_flash",
        hidden_size: 7168,
        intermediate_size: 14336,
        moe_intermediate_size: 2048,
        num_hidden_layers: 56,
        num_attention_heads: 64,
        num_key_value_heads: 64,
        head_dim: 128,
        q_lora_rank: 1536,
        kv_lora_rank: 512,
        qk_nope_head_dim: 128,
        qk_rope_head_dim: 64,
        v_head_dim: 128,
        vocab_size: 131072,
        max_position_embeddings: 1048576,
        n_routed_experts: 640,
        num_experts_per_tok: 16,
        n_shared_experts: 0,
        first_k_dense_replace: 0,
        official_total_params: 1600000000000,
        official_active_params: 48000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "hunyuan-a13b",
      label: "Hunyuan-A13B (80B MoE / 13B 激活)",
      series: "Hunyuan",
      note: "官方：80B 总参、13B 激活、64 路由专家 top-8 + 1 共享专家、256K 上下文；GQA + MoE 结构，路由专家维按 3072 估算，共享专家按 Hunyuan v1 的 dense intermediate_size=11008 计",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        architectures: ["HunYuanMoEV1ForCausalLM"],
        model_type: "hunyuan_v1_moe",
        hidden_size: 4096,
        intermediate_size: 11008,
        moe_intermediate_size: 3072,
        num_hidden_layers: 32,
        num_attention_heads: 32,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 129280,
        max_position_embeddings: 262144,
        n_routed_experts: 64,
        num_experts_per_tok: 8,
        n_shared_experts: 1,
        first_k_dense_replace: 0,
        official_total_params: 80000000000,
        official_active_params: 13000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "hunyuan-large",
      label: "Hunyuan-Large (389B MoE / 52B 激活)",
      series: "Hunyuan",
      note: "官方：389B 总参、52B 激活、64 路由专家 top-8 + 1 共享专家、256K 上下文；GQA + MoE 结构，专家维按 8192 估算（与 52B 激活口径一致），共享专家按 Hunyuan v1 的 dense intermediate_size=13824 计",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        architectures: ["HunYuanMoEV1ForCausalLM"],
        model_type: "hunyuan_v1_moe",
        hidden_size: 5120,
        intermediate_size: 13824,
        moe_intermediate_size: 8192,
        num_hidden_layers: 48,
        num_attention_heads: 64,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 129280,
        max_position_embeddings: 262144,
        n_routed_experts: 64,
        num_experts_per_tok: 8,
        n_shared_experts: 1,
        first_k_dense_replace: 0,
        official_total_params: 389000000000,
        official_active_params: 52000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "hunyuan-4",
      label: "Hunyuan 4 (Hy4 · 770B MoE / 49B 激活 · 多模态)",
      series: "Hunyuan",
      note: "官方：2026-11-04 发布，770B 总参、49B 激活、78 层（1 层 dense FFN + 77 层 MoE）、256 路由专家 top-8 + 1 共享、hidden 6144、64 头、q-LoRA 2048 / kv-LoRA 512、专家维 2048、1M 上下文；首次加入视觉理解与 Computer Use。MLA + Gated DSA（IndexCache）已建模；iHC 超连接按 hc_mult=4 估算（pre/post/comb 多流残差）；视觉塔为同系列估算结构",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        hc_mult: 4,
        vision_config: {
          num_hidden_layers: 24, hidden_size: 1024, intermediate_size: 4096,
          num_attention_heads: 16, num_key_value_heads: 16, head_dim: 64,
          patch_size: 14, spatial_merge_size: 2, num_channels: 3,
          image_size: 448, max_image_size: 448, max_vit_seq_len: 1024,
          img_max_token_num: 256, out_hidden_size: 6144,
          projector_type: "mlp", estimated: true
        },
        sparse_attn_topk: 2048,
        sparse_attn_indexer: true,
        index_head_dim: 128,
        index_n_heads: 32,
        architectures: ["HYV4ForCausalLM"],
        model_type: "hy_v4",
        hidden_size: 6144,
        intermediate_size: 12288,
        moe_intermediate_size: 2048,
        num_hidden_layers: 78,
        num_attention_heads: 64,
        num_key_value_heads: 1,
        head_dim: 256,
        qk_nope_head_dim: 192,
        qk_rope_head_dim: 64,
        v_head_dim: 256,
        kv_lora_rank: 512,
        q_lora_rank: 2048,
        vocab_size: 120832,
        max_position_embeddings: 1048576,
        n_routed_experts: 256,
        num_experts_per_tok: 8,
        n_shared_experts: 1,
        first_k_dense_replace: 1,
        official_total_params: 770000000000,
        official_active_params: 49000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "hunyuan-4-preview",
      label: "Hunyuan 4 Preview (Hy4 preview · 770B MoE / 49B 激活)",
      series: "Hunyuan",
      note: "官方：2026-08-28 开源预览版，纯文本；770B 总参、49B 激活、78 层（1 层 dense FFN + 77 层 MoE）、256 路由专家 top-8 + 1 共享、hidden 6144、64 头、q-LoRA 2048 / kv-LoRA 512、专家维 2048、1M 上下文。原生 MTP 层（约 10B / 0.7B 激活）未单独建模；MLA + Gated DSA（IndexCache）已建模，iHC 超连接按 hc_mult=4 估算（pre/post/comb 多流残差）",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        hc_mult: 4,
        sparse_attn_topk: 2048,
        sparse_attn_indexer: true,
        index_head_dim: 128,
        index_n_heads: 32,
        architectures: ["HYV4ForCausalLM"],
        model_type: "hy_v4",
        hidden_size: 6144,
        intermediate_size: 12288,
        moe_intermediate_size: 2048,
        num_hidden_layers: 78,
        num_attention_heads: 64,
        num_key_value_heads: 1,
        head_dim: 256,
        qk_nope_head_dim: 192,
        qk_rope_head_dim: 64,
        v_head_dim: 256,
        kv_lora_rank: 512,
        q_lora_rank: 2048,
        vocab_size: 120832,
        max_position_embeddings: 1048576,
        n_routed_experts: 256,
        num_experts_per_tok: 8,
        n_shared_experts: 1,
        first_k_dense_replace: 1,
        official_total_params: 770000000000,
        official_active_params: 49000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "hunyuan-4-flash",
      label: "Hunyuan 4.0 Flash (Hy4 flash · 224B MoE / 12B 激活 · 多模态)",
      series: "Hunyuan",
      note: "官方：2026-11-16 发布、11-18 开源，224B 总参（含 64B Engram 查表参数）、12B 激活、1M 上下文、原生多模态；采用混合注意力（IndexPool 稀疏 + SWA 1:3 交错）+ LatentMoE + Engram + iHC，KV Cache 约为 Hy4 的 1/6，内置 DFly2 推测解码。按官方模型卡：42 层（1 dense + 41 MoE）、hidden 3072、512 路由专家 top-16 + 1 共享；路由专家在 1536 维 latent 空间计算（routed_expert_hidden_size=1536、专家中间维 1536），共享专家使用 dense 中间维 12288；iHC 按 hc_mult=4 建模。该组合反解出 backbone 约 155B，与官方 155.5B backbone（224B 含 64B Engram）一致；Engram 与视觉塔为估算结构",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        vision_config: {
          num_hidden_layers: 24, hidden_size: 1024, intermediate_size: 4096,
          num_attention_heads: 16, num_key_value_heads: 16, head_dim: 64,
          patch_size: 14, spatial_merge_size: 2, num_channels: 3,
          image_size: 448, max_image_size: 448, max_vit_seq_len: 1024,
          img_max_token_num: 256, out_hidden_size: 3072,
          projector_type: "mlp", estimated: true
        },
        sparse_attn_topk: 2048,
        sparse_attn_indexer: true,
        index_head_dim: 128,
        index_n_heads: 32,
        architectures: ["HYV4ForCausalLM"],
        model_type: "hy_v4",
        hidden_size: 3072,
        intermediate_size: 12288,
        /* LatentMoE：路由专家在 1536 维 latent 空间计算（hidden 3072）。 */
        routed_expert_hidden_size: 1536,
        latent_moe_use_norm: true,
        moe_intermediate_size: 1536,
        /* 共享专家使用 dense 中间维 12288（官方 155.5B backbone 反解所需）。 */
        shared_expert_intermediate_size: 12288,
        /* iHC（identity Hyper-Connections）：4 条残差流，按 hc_mult=4 建模。 */
        hc_mult: 4,
        num_hidden_layers: 42,
        num_attention_heads: 32,
        num_key_value_heads: 1,
        head_dim: 192,
        qk_nope_head_dim: 128,
        qk_rope_head_dim: 64,
        v_head_dim: 128,
        kv_lora_rank: 128,
        q_lora_rank: 1024,
        vocab_size: 120832,
        max_position_embeddings: 1048576,
        n_routed_experts: 512,
        num_experts_per_tok: 16,
        n_shared_experts: 1,
        first_k_dense_replace: 1,
        official_total_params: 224000000000,
        official_active_params: 12000000000,
        /* 官方 224B 总参包含 64B Engram 查表参数：缩放专家算力前需剔除，
         * 否则 transformer 部分会被高估约 1.4 倍。 */
        official_includes_engram: true,
        /* Engram：64B 查表参数，按 BF16 常驻 Host DDR（约 128GB），
         * 每 token 少量 hashed n-gram lookup，不参与矩阵计算。 */
        engram: {
          params: 64000000000,
          layers: [1, 14],
          lookups: 4,
          heads: 8,
          dim: 256,
          bytes: 2,
          table_gb: 128
        },
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "ernie-4.5-300b-a47b",
      label: "ERNIE-4.5-300B-A47B (MoE)",
      series: "Ernie",
      note: "官方：300B 总参、47B 激活、64 路由专家 top-8、128K 上下文；GQA + MoE 结构，专家维按 3584 估算（与 47B 激活口径一致）",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        architectures: ["Ernie4_5_MoeForCausalLM"],
        model_type: "ernie4_5_moe",
        hidden_size: 8192,
        intermediate_size: 21504,
        moe_intermediate_size: 3584,
        num_hidden_layers: 54,
        num_attention_heads: 64,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 103424,
        max_position_embeddings: 131072,
        n_routed_experts: 64,
        num_experts_per_tok: 8,
        n_shared_experts: 0,
        first_k_dense_replace: 0,
        official_total_params: 300000000000,
        official_active_params: 47000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "ernie-4.5-21b-a3b",
      label: "ERNIE-4.5-21B-A3B (MoE)",
      series: "Ernie",
      note: "官方：21B 总参、3B 激活、64 路由专家 top-6、128K 上下文；GQA + MoE 结构，专家维按 1536 估算（与 3B 激活口径一致）",
      defaultPrec: { weight: "fp8", act: "fp8", kv: "bf16" },
      config: {
        architectures: ["Ernie4_5_MoeForCausalLM"],
        model_type: "ernie4_5_moe",
        hidden_size: 2560,
        intermediate_size: 8192,
        moe_intermediate_size: 1536,
        num_hidden_layers: 28,
        num_attention_heads: 32,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 103424,
        max_position_embeddings: 131072,
        n_routed_experts: 64,
        num_experts_per_tok: 6,
        n_shared_experts: 0,
        first_k_dense_replace: 0,
        official_total_params: 21000000000,
        official_active_params: 3000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "seed-oss-36b",
      label: "Seed-OSS-36B (Dense)",
      series: "ByteDance",
      note: "官方：36B 稠密模型、512K 上下文；GQA + SwiGLU 结构，中间维按 30720 估算",
      defaultPrec: { weight: "bf16", act: "bf16", kv: "bf16" },
      config: {
        architectures: ["SeedOssForCausalLM"],
        model_type: "seed_oss",
        hidden_size: 5120,
        intermediate_size: 30720,
        num_hidden_layers: 64,
        num_attention_heads: 40,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 155136,
        max_position_embeddings: 524288,
        official_total_params: 36000000000,
        official_active_params: 36000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    },
    {
      id: "mimo-7b",
      label: "MiMo-7B (Dense)",
      series: "Xiaomi",
      note: "官方：7B 稠密模型、32K 上下文；GQA + SwiGLU 结构，中间维按 11008 估算",
      defaultPrec: { weight: "bf16", act: "bf16", kv: "bf16" },
      config: {
        architectures: ["MiMoForCausalLM"],
        model_type: "mimo",
        hidden_size: 4096,
        intermediate_size: 11008,
        num_hidden_layers: 32,
        num_attention_heads: 32,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 151936,
        max_position_embeddings: 32768,
        official_total_params: 7000000000,
        official_active_params: 7000000000,
        tie_word_embeddings: false,
        torch_dtype: "bfloat16"
      }
    }

  ];

  /* ---------------- 精度表 ---------------- */
  /* 每个精度同时给出权重/激活/KV 的字节宽度与对应算力档位。
   * MXFP8 / MXFP4 为 OCP 微缩放格式（每 32 元素共享 8bit 指数），
   * 字节宽度与 FP8 / FP4 相同，但算力档位按对应硬件 FP8 / FP4 峰值计。
   *
   * scaleGroup / scaleBytes：量化 scale（及 zero-point）的存储开销。
   * 每 scaleGroup 个元素附带 scaleBytes 字节，等效每元素额外
   * scaleBytes / scaleGroup 字节。取值依据：
   *   - MXFP8 / MXFP4：OCP MX 每 32 元素共享 1 个 E8M0 指数（1B）→ 1/32 B/元素；
   *   - FP8：per-channel/per-tensor FP32 scale 近似为每 128 元素 4B；
   *   - FP4：NVFP4 每 16 元素共享 1 个 E4M3 scale（1B）→ 1/16 B/元素；
   *   - INT8 / INT4：group-wise 量化，每 128 元素 1 个 FP16 scale + 1 个 FP16 zero-point（4B）。
   * 未量化（BF16/FP16）无 scale。 */
  const PRECISIONS = {
    bf16: { label: "BF16", bytes: 2, computeKey: "bf16", scaleGroup: 0, scaleBytes: 0 },
    fp16: { label: "FP16", bytes: 2, computeKey: "bf16", scaleGroup: 0, scaleBytes: 0 },
    fp8: { label: "FP8", bytes: 1, computeKey: "fp8", scaleGroup: 128, scaleBytes: 4 },
    mxfp8: { label: "MXFP8", bytes: 1, computeKey: "fp8", scaleGroup: 32, scaleBytes: 1 },
    int8: { label: "INT8", bytes: 1, computeKey: "fp8", scaleGroup: 128, scaleBytes: 4 },
    fp4: { label: "FP4", bytes: 0.5, computeKey: "fp4", scaleGroup: 16, scaleBytes: 1 },
    mxfp4: { label: "MXFP4", bytes: 0.5, computeKey: "fp4", scaleGroup: 32, scaleBytes: 1 },
    int4: { label: "INT4", bytes: 0.5, computeKey: "fp4", scaleGroup: 128, scaleBytes: 4 }
  };

  /* 三个维度各自可选的精度 */
  const PRECISION_DIMS = {
    weight: ["bf16", "fp16", "fp8", "mxfp8", "int8", "fp4", "mxfp4", "int4"],
    // 激活支持 FP4/MXFP4/INT4，用于 W4A4（权重与激活同时 4bit）
    act: ["bf16", "fp16", "fp8", "mxfp8", "int8", "fp4", "mxfp4", "int4"],
    kv: ["bf16", "fp16", "fp8", "mxfp8", "int8", "fp4", "mxfp4", "int4"]
  };

  /* ---------------- 本地专属芯片（信息隔离） ----------------
   * js/local-chips.js 被 .gitignore 忽略，仅在本地来源下合并：
   * file:// / localhost / 127.0.0.1 / ::1。
   * 即使该文件被误复制到远端部署目录，非本地来源也不会加载其规格。 */
  (function mergeLocalChips() {
    let localOrigin = false;
    try {
      const h = location.hostname;
      localOrigin = location.protocol === "file:"
        || h === "localhost" || h === "127.0.0.1" || h === "::1";
    } catch (e) { /* 非浏览器环境（Node 回归）不合并 */ }
    if (!localOrigin) return;
    const local = global.IE_LOCAL_CHIPS;
    if (!Array.isArray(local) || !local.length) return;
    const ids = new Set(DEFAULT_CHIPS.map(c => c.id));
    local.forEach(c => {
      if (!c || !c.id || ids.has(c.id)) return;
      DEFAULT_CHIPS.push(JSON.parse(JSON.stringify(c)));
      ids.add(c.id);
    });
  })();

  /* 本地专属模型预设（js/local-models.js，已被 .gitignore 忽略）。
   * 与本地芯片同一道来源门控：仅 file:// / localhost / 127.0.0.1 / ::1
   * 合并；即使文件被误复制到远端部署目录，非本地来源也不会加载。 */
  (function mergeLocalModels() {
    let localOrigin = false;
    try {
      const h = location.hostname;
      localOrigin = location.protocol === "file:"
        || h === "localhost" || h === "127.0.0.1" || h === "::1";
    } catch (e) { /* 非浏览器环境（Node 回归）不合并 */ }
    if (!localOrigin) return;
    const local = global.IE_LOCAL_MODELS;
    if (!Array.isArray(local) || !local.length) return;
    const ids = new Set(MODEL_PRESETS.map(m => m.id));
    local.forEach(m => {
      if (!m || !m.id || ids.has(m.id)) return;
      MODEL_PRESETS.push(JSON.parse(JSON.stringify(m)));
      ids.add(m.id);
    });
  })();

  global.IE_DATA = { DEFAULT_CHIPS, MODEL_PRESETS, PRECISIONS, PRECISION_DIMS };
})(window);
