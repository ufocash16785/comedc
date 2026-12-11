# CoME v2.0（Dynamic Overlapping-Circuit CoME）PyTorch 實作

依「CoME v2.0 從零預訓練設計規格書」寫成。需要 PyTorch 2.x 與 numpy。

## 檔案

| 檔案 | 內容 |
|---|---|
| `config.py` | 所有超參數。標 `# SPEC` 的是規格書數值，標 `# DEFAULT` 的是規格書沒定、我自選的預設值 |
| `model.py` | 骨幹（12 層 Pre-Norm、RMSNorm、RoPE、tied embedding）、`DynamicCircuitFFN`（細胞池、重疊成員表 M、C 輪獨立路由接力、共享專家、EMA 共激活、可重疊 top-m 重組、結構指標） |
| `train.py` | 訓練迴圈：LB 損失從第 1 步起、梯度範數分組（backbone / circuit_router / cell_pool / clip_scale）、Phase A 每 T=200 步重組、Phase B 凍結 M、驗證時另測「交換 Step 1/2 順序」的掉分 |
| `smoke_test.py` | CPU 冒煙測試 |
| `smoke_results/` | 冒煙測試的輸出（log、JSON 報告、逐步 log.jsonl） |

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

## 未實作

- PEER-CoE-Free 對照組（另一種架構）。
- Stage 2 持續學習（交集保護濾網、逐段撤銷帳本）。
- 電路 GEMM 目前是 G 次迴圈；4090 上若吞吐不足，可換成 grouped GEMM 或 padding 到固定容量的 batched GEMM。
