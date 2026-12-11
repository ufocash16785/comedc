# CoME v2.0（Dynamic Overlapping-Circuit CoME）PyTorch 實作

依「CoME v2.0 從零預訓練設計規格書」寫成。需要 PyTorch 2.x 與 numpy。

## 檔案

| 檔案 | 內容 |
|---|---|
| `config.py` | 所有超參數。標 `# SPEC` 的是規格書數值，標 `# DEFAULT` 的是規格書沒定、我自選的預設值 |
| `model.py` | 骨幹（12 層 Pre-Norm、RMSNorm、RoPE、tied embedding）、`DynamicCircuitFFN`（細胞池、重疊成員表 M、C 輪獨立路由接力、共享專家、EMA 共激活、可重疊 top-m 重組、結構指標）、`PeerFreeFFN`（PEER-CoE-Free 對照組） |
| `train.py` | 訓練迴圈：LB 損失從第 1 步起、梯度範數分組（backbone / circuit_router / cell_pool / clip_scale）、Phase A 每 T=200 步重組、Phase B 凍結 M、驗證時另測「交換 Step 1/2 順序」的掉分 |
| `smoke_test.py` | CPU 冒煙測試 |
| `smoke_results/` | 冒煙測試的輸出（log、JSON 報告、逐步 log.jsonl；`log_peer_free.jsonl` 是 PEER-CoE-Free 的 400 步紀錄；`log_gate_x1_before_fix.jsonl` 與 `report_before_review_fix.json` 是門控修正前的對照）；`coverage_sweep.md` 是覆蓋率實驗 |
| `experiments/` | 覆蓋率實驗：`make_data.py` 產生資料，`sweep.py` 跑一組，`results*.jsonl` 是結果 |

## 執行

```bash
# 資料：nanoGPT 格式的 uint16 token 檔（GPT-2 BPE）
# 4090 先測吞吐：CoME 只放在第 4、8 層
python train.py --come_layers 4,8 --train_bin data/train.bin --val_bin data/val.bin
# 正式：奇數層 [1,3,5,7,9,11]
python train.py --train_bin data/train.bin --val_bin data/val.bin
# 對照組
python train.py --arm dyn_flat   # C=1, Top-2
python train.py --arm coe_fixed  # 不重疊、不重組
python train.py --arm peer_free  # PEER-CoE-Free：每輪自由挑 512 顆單細胞，無電路
python train.py --arm dense      # Std-Transformer（每層 FFN 寬 2048，骨幹基準）
python train.py --arm dense_iso  # Std-Transformer，同活躍算力：CoME 那幾層的 FFN 寬 1280，其餘 2048
# share_penalty 隨步數衰減（預設 constant 1.0，不衰減）
python train.py --come_layers 4,8 --share_penalty_schedule cosine --share_penalty_final 0.3
# 其他：--lr（預設 3e-4）、--share_penalty、--circuit_impl bmm|loop
# 不給 --train_bin 時用合成馬可夫資料（只適合除錯）
python smoke_test.py
```

log 寫在 `runs/come_v2/log.jsonl`，每筆含 `loss, lb_loss, backbone_grad_norm, circuit_router_grad_norm, cell_pool_grad_norm, clip_scale, circuit_impl, circuit_overlap_jaccard, cell_coverage_frac, membership_churn_rate, router_usage_entropy, cross_round_asymmetry, tokens_per_s`；評估筆含 `val_loss, val_ppl, swap_penalty`。

## 對規格書的解讀

1. **初始化** `N(0, 1/√d)`、`N(0, 1/√(C·k·m·d))`：第二個參數讀作標準差（V 的 std ≈ 0.00113）。若原意是變異數，設 `init_arg_is_variance=True`。
2. **輸出** `y = x^(C) + Ê(x^(0))`：x^(0) 是 RMSNorm 後的區塊輸入，所以加回殘差流的是 `y − x^(0)`（電路接力增量 + 共享專家），不重複加 x^(0)。
3. **共激活 A[G,N]**：成員細胞的 |SiLU(x·w_gate)·(x·u)| 直接取自前向；另每步隨機抽 1,024 顆候選細胞、每條電路抽 64 個 token 打分，讓非成員也能進來。EMA 衰減 0.99，含偏差校正。
4. **重疊上限 r_max=4**：預設為硬上限（`overlap_penalty=inf`）；改成有限值即是規格書說的「軟懲罰」。電路輪流每次挑 64 顆，避免先挑的電路搶光熱細胞。
5. **circuit_overlap_jaccard**：記錄全部電路對的平均，另附 `_adj`（第 g 與 g+1 條，照字面的「相鄰」）與最大值。
6. **G=32**（2026-12-11 你選的）：讓 G×m = N = 16,384。G=16 時覆蓋率上限只有 50%。
7. **share_penalty = 1.0**（規格書沒有，2026-12-11 你選的預設；設 0 即回到規格書原樣）：細胞每多屬於一條電路，重組時分數就扣「1.0 × 平均親和度」，用來防止電路都去搶同一批熱細胞。可用 `share_penalty_schedule` 讓它隨步數衰減（見 Code review 修正第 3 點）。小模型測試（3 種資料 × 3 個 seed，修正門控前）：真實文字覆蓋率從約 32% 升到約 55%（修正門控後約 65%），val loss 不變，代價是重疊變少（Jaccard 0.107 → 0.054），成員變動率較難收斂。三種設定在真實文字上都沒到 80%，要在 4090 長訓練上再確認。細節見 `smoke_results/coverage_sweep.md`。
8. **細胞池不做 weight decay**（預設）：不在任何電路裡的細胞沒有梯度，AdamW 的衰減會讓它們在等待期間被縮小，違反「換入保留原權重」。

9. **電路門控 = G · s_{t,g}**（2026-12-11 依 code review 修正，見下節）。
10. **學習率 3e-4**：v2 規格書沒寫學習率；v1.0 規格書 §3.1 規定所有手臂用 AdamW、lr 3e-4、cosine、clip 1.0，v2 沿用 v1 的設定，所以預設從原本自選的 6e-4 改回 3e-4。冒煙測試的小模型另外明寫 3e-3，不受影響。長訓練時請看 log 的 `clip_scale`：若長時間低於 1，代表梯度一直被裁，可以再降 lr。

## Code review 修正（2026-12-11）

### 1. 電路輸出尺度：門控乘 G

**問題**：路由 softmax 在 G=32 條電路上，初始時 s_{t,g} ≈ 1/32，舊版直接把電路輸出乘上 s，所以每條電路的輸出被縮小約 32 倍。PEER 對照組的細胞權重是 `k · softmax`（平均每顆 1），兩組尺度差了 G 倍，梯度也一樣差：電路細胞和路由器幾乎學不動，交換 Step 1/2 順序也幾乎不掉分（0.015）。

**修正**：門控改成 `G · s_{t,g}`（`circuit_gate_mult`，預設 None = G）。均勻路由時期望權重 1，與 PEER 同尺度，也不隨 G 改變。設 `circuit_gate_mult=1.0` 可回到舊版。dyn_flat 的 Top-2 兩條權重合計約 2，與 PEER 每輪 512 顆的總權重一致。

**V 初始化要不要再改？不用。** V 的 std `1/√(C·k·m·d)` 本身就是規格書值，兩組完全相同。舊版的「雙重衰減」是 V 的 1/√(C·k·m) 再乘上 1/G 的門控；乘回 G 之後只剩 V 這一層，初始時每輪電路輸出與 PEER 同一量級（每維約 0.015，dense FFN 約 0.1），是規格書刻意的「小但非零」初始化，訓練後會長大。所以只修門控、保留規格書的 V。

**修正前後**（冒煙測試，`smoke_results/report.json`）：

| 指標 | 修正前（×1） | 修正後（×G） | PEER-CoE-Free |
|---|---|---|---|
| 全尺寸第 1 步 cell_pool 梯度範數 | 1.089 | 41.09 | 13.57 |
| 全尺寸第 1 步 circuit_router 梯度範數 | 0.041 | 1.069 | 0.478 |
| 小模型 400 步 swap_penalty | 0.015 | 0.303 | 1.686 |
| 小模型 400 步 cell_coverage_frac（馬可夫資料） | 0.814 | 0.940 | 1.0 |
| 小模型 400 步平均 cell_pool / router 梯度範數 | 0.351 / 0.049 | 0.658 / 0.128 | 0.695 / 0.114 |
| 小模型 400 步 val loss | 1.439 | 1.453 | 1.431 |

修正後主組的梯度與 PEER 同一量級（初始第 1 步甚至略大；clip 1.0 會一視同仁地裁）。swap_penalty 從 0.015 升到 0.30：兩輪路由器現在真的學到了各自的分工。PEER 仍高很多，因為它每輪路由器直接決定 512 顆細胞，主組只選 32 條電路之一。

**要注意的代價**：在真實文字的小模型（400 步，3 個 seed）上，門控 ×G 的 val loss 比舊門控差：同 lr 3e-3 時 2.40 vs 2.17，同 lr 1e-3 時 2.20 vs 2.10。同尺度的 PEER 是 2.22。舊門控的電路分支幾乎不起作用，小模型主要靠骨幹與共享專家，短訓練反而較好；這不能直接推到正式規模。建議 4090 第一輪同時跑預設（×G）、`circuit_gate_mult=1.0` 與 `dense_iso`，看前幾千步再決定。細節見 `smoke_results/coverage_sweep.md` 第三輪。

### 2. 同活躍算力的 dense 對照組 `--arm dense_iso`

主組每個 CoME 層每 token 的活躍 FFN 寬度是 C·k·m + d_shared = 2·1·512 + 256 = 1280，dense 是 2048（0.625 倍）。`dense_iso` 把 CoME 那幾層換成寬 1280 的 SwiGLU（其餘層 2048），用來比「同樣活躍算力」；原本的 `dense`（全部 2048）保留當骨幹基準。寬度可用 `d_ff_iso` 指定。參數量：[4,8] 版 120.01M、奇數 6 層版 112.93M（dense 123.55M）。注意 iso 只對齊 FFN 的乘加量，主組還有路由、gather 與 scatter 的額外開銷，吞吐要另外比。

### 3. share_penalty 可隨步數衰減

`GroupingConfig.share_penalty_schedule`：`constant`（預設，維持 1.0 不變）、`linear`、`cosine`，在 Phase A 內從 `share_penalty` 降到 `share_penalty_final`（進度 = 目前步數 / Phase B 起點）。每次重組的實際值會記在 log 的 `share_penalty`。review 的建議：修完尺度後先在 4090 上用 `--come_layers 4,8` 長訓練，若 `membership_churn_rate` 不降，再試 0.3–0.5 固定值或 `--share_penalty_schedule cosine --share_penalty_final 0.3`。

### 4. 學習率

見上方第 10 點：預設改回 3e-4。

### 5. 電路 GEMM：batched GEMM 取代 G 次迴圈

舊版每輪 `for g in range(32)` 各做 3 次小 GEMM，6 層 × 2 輪 × 32 條 = 每次前向 384 次迴圈、上千個小 kernel。新版（`circuit_impl="bmm"`，預設）把每條電路的 token 補零到最大負載 cap，整輪只用 3 次 `torch.bmm`（[G, cap, d] × [G, d, m]），再 scatter 回 token。負載太不平均時（cap·G 超過實際 token 數的 `bmm_max_pad`=4 倍）會自動退回迴圈，log 的 `circuit_impl` 會記錄用了哪一種。LB 損失讓路由接近平均，所以正常訓練時補零浪費很小。

驗證：同一份權重與輸入，bmm 與迴圈的輸出、所有梯度、成員共激活統計完全相同（CPU 上差值 0，冒煙測試第 7 節）。候選細胞的統計兩邊都是隨機抽樣，期望值相同，但 bmm 版一律有放回抽 64 個 token。

沒用 `torch._grouped_mm`：它需要 Hopper（SM90），4090 是 SM89。若補零浪費變大，可改寫成 Triton grouped GEMM。4090 上請比較 `--circuit_impl bmm` 與 `loop` 的 `tokens_per_s`。

## PEER-CoE-Free 對照組（`--arm peer_free`）

規格書第 4 節：「自由挑 K_t=512 單細胞（無電路分群）、C=2」，用來證明電路線性打包的吞吐紅利與語意內聚增益。

- **共用**：同一個細胞池（N=16,384，U、W_gate、V 同樣的初始化）、同樣的 C=2 內殘差接力 `x^(t) = x^(t-1) + 1/√C · Σ w_i · cell_i(x^(t-1))`、同樣的共享專家、骨幹、LB 係數 0.01、訓練設定。每 token 每輪活躍 512 顆、兩輪共 1,024 顆（Iso-Active-Compute，`apply_arm` 會檢查）。
- **不同**：沒有成員表 M、沒有共激活統計、沒有重組。每輪每個 token 用 PEER 的 product-key 檢索，從全部 16,384 顆裡挑自己的 512 顆，再逐 token gather 這些細胞的權重計算。這正是規格書說的「逐 token 隨機訪存」，Gate 3 要比的就是這個吞吐差距。
- **路由**：每輪一組獨立的 query 投影與兩張子鍵表（128×16，N = 128²），8 個 head 共用鍵、各挑 top-64。分數可加，所以 top-64 是對全部 16,384 顆的精確 top-k（冒煙測試有對暴力搜尋驗證）。
- **LB 損失**：對細胞做 Switch 式 `N · Σ f_i P_i`（1.0 = 平均），每個 head 各算再平均。全 N 的 softmax 可拆成兩個子鍵 softmax 的乘積，所以不必真的掃 16,384 顆。
- **log**：沒有電路，所以不記 `circuit_overlap_jaccard`、`membership_churn_rate`、`cross_round_asymmetry`。`cell_coverage_frac` 改成「這個 log 區間內至少被挑過一次的細胞比例」，另有 `cell_coverage_frac_ever`；`router_usage_entropy` 是對 16,384 顆細胞算（1.0 = 平均）。query 與子鍵記在 `circuit_router` 那組梯度範數。log 裡的 phase A/B 對這組沒有作用。
- **參數量**：只多了檢索路由器。6 層版 327.68M，比主組 325.57M 多 0.65%；[4, 8] 雙層版多 0.37%。

規格書沒定、我自選的值（`config.py` 標 `# DEFAULT`）：

| 參數 | 預設 | 說明 |
|---|---|---|
| `peer_heads` × `peer_topk` | 8 × 64 | 乘積須等於 512（K_t，規格書值）。64 ≤ 128 才能用 product key 精確取 top-k |
| `peer_key_dim` | 32 | 每個 head 的 query／鍵寬度，對半切成兩個 16 維子鍵。調大會讓路由器參數變多 |
| query 初始化 | N(0, 0.02) | 與電路路由器相同；子鍵 N(0, 1/√16) |
| `peer_gate_scale` | 1.0 | 細胞權重 = 64 · softmax(該 head 的 top-64 分數)，fp32，平均每顆權重 1。PEER 原論文是 softmax 總和 1；要比照就設 1/64 |
| `peer_token_chunk` | 512 | 每次 gather 的 token 數；backward 時重算，避免存下 [token, 512, 768] 的大張量 |

冒煙測試（CPU、小模型、合成資料、同樣 400 步）：PEER-CoE-Free val loss 1.431，主組 1.453，接近；CPU 吞吐約 4,000 vs 16,000 tok/s（CPU 數字不代表 4090）。交換 Step 1/2 順序時 PEER 掉 1.69、主組掉 0.30（門控修正前只掉 0.015，見上節）。

## 未實作

- Stage 2 持續學習（交集保護濾網、逐段撤銷帳本）。
- Triton grouped GEMM（目前是補零的 batched GEMM，見 Code review 修正第 5 點）。
