# CoME v2.0（Dynamic Overlapping-Circuit CoME）PyTorch 實作

依「CoME v2.0 從零預訓練設計規格書」寫成。需要 PyTorch 2.x 與 numpy。

## 檔案

| 檔案 | 內容 |
|---|---|
| `config.py` | 所有超參數。標 `# SPEC` 的是規格書數值，標 `# DEFAULT` 的是規格書沒定、我自選的預設值 |
| `model.py` | 骨幹（12 層 Pre-Norm、RMSNorm、RoPE、tied embedding）、`DynamicCircuitFFN`（細胞池、重疊成員表 M、C 輪獨立路由接力、共享專家、EMA 共激活、可重疊 top-m 重組、結構指標）、`PeerFreeFFN`（PEER-CoE-Free 對照組） |
| `train.py` | 訓練迴圈：LB 損失從第 1 步起、梯度範數分組（backbone / circuit_router / cell_pool / clip_scale）、Phase A 每 T=200 步重組、Phase B 凍結 M、驗證時另測「交換 Step 1/2 順序」的掉分 |
| `smoke_test.py` | CPU 冒煙測試 |
| `smoke_results/` | 冒煙測試的輸出（log、JSON 報告、逐步 log.jsonl；`log_peer_free.jsonl` 是 PEER-CoE-Free 的 400 步紀錄） |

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
python train.py --arm dense      # Std-Transformer
# 不給 --train_bin 時用合成馬可夫資料（只適合除錯）
python smoke_test.py
```

log 寫在 `runs/come_v2/log.jsonl`，每筆含 `loss, lb_loss, backbone_grad_norm, circuit_router_grad_norm, cell_pool_grad_norm, clip_scale, circuit_overlap_jaccard, cell_coverage_frac, membership_churn_rate, router_usage_entropy, cross_round_asymmetry, tokens_per_s`；評估筆含 `val_loss, val_ppl, swap_penalty`。

## 對規格書的解讀

1. **初始化** `N(0, 1/√d)`、`N(0, 1/√(C·k·m·d))`：第二個參數讀作標準差（V 的 std ≈ 0.00113）。若原意是變異數，設 `init_arg_is_variance=True`。
2. **輸出** `y = x^(C) + Ê(x^(0))`：x^(0) 是 RMSNorm 後的區塊輸入，所以加回殘差流的是 `y − x^(0)`（電路接力增量 + 共享專家），不重複加 x^(0)。
3. **共激活 A[G,N]**：成員細胞的 |SiLU(x·w_gate)·(x·u)| 直接取自前向；另每步隨機抽 1,024 顆候選細胞、每條電路抽 64 個 token 打分，讓非成員也能進來。EMA 衰減 0.99，含偏差校正。
4. **重疊上限 r_max=4**：預設為硬上限（`overlap_penalty=inf`）；改成有限值即是規格書說的「軟懲罰」。電路輪流每次挑 64 顆，避免先挑的電路搶光熱細胞。
5. **circuit_overlap_jaccard**：記錄全部電路對的平均，另附 `_adj`（第 g 與 g+1 條，照字面的「相鄰」）與最大值。
6. **G=32**（2026-12-11 你選的）：讓 G×m = N = 16,384。G=16 時覆蓋率上限只有 50%。
7. **share_penalty = 1.0**（規格書沒有，2026-12-11 你選的預設；設 0 即回到規格書原樣）：細胞每多屬於一條電路，重組時分數就扣「1.0 × 平均親和度」，用來防止電路都去搶同一批熱細胞。小模型測試（3 種資料 × 3 個 seed）：真實文字覆蓋率從約 32% 升到約 55%，val loss 不變，代價是重疊變少（Jaccard 0.107 → 0.054），成員變動率較難收斂。三種設定在真實文字上都沒到 80%，要在 4090 長訓練上再確認。細節見 `smoke_results/coverage_sweep.md`。
8. **細胞池不做 weight decay**（預設）：不在任何電路裡的細胞沒有梯度，AdamW 的衰減會讓它們在等待期間被縮小，違反「換入保留原權重」。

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

冒煙測試（CPU、小模型、合成資料、同樣 400 步）：PEER-CoE-Free val loss 1.431，主組 1.439，幾乎一樣；CPU 吞吐約 4,000 vs 13,000 tok/s（CPU 數字不代表 4090）。交換 Step 1/2 順序時 PEER 掉 1.69、主組掉 0.015：PEER 每輪的檢索路由器學到了自己那一輪的分工，換掉就挑錯細胞。

## 未實作

- Stage 2 持續學習（交集保護濾網、逐段撤銷帳本）。
- 電路 GEMM 目前是 G 次迴圈；4090 上若吞吐不足，可換成 grouped GEMM 或 padding 到固定容量的 batched GEMM。
