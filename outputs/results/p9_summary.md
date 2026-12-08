# Tổng hợp Kết quả P9 — Tái hiện Paper Cutout (DeVries & Taylor, 2017)

## Bảng 1: So sánh Paper vs Repo tác giả vs Bản tự code (ResNet-18, CIFAR-10)

| Nguồn / Phiên bản | Dữ liệu & Seeds | Test Accuracy (%) ↑ | Test Error (%) ↓ | Val Acc (%) | Stopped Epochs | Time/Epoch |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| Paper (No Cutout) | 50k full (5 runs) | 95.28 | 4.72 | — | 200 | — |
| Paper (Cutout L=16) | 50k full (5 runs) | 96.01 | 3.99 | — | 200 | — |
| Author Repo (No Cutout) | 10k P2 subset (3 seeds) | 83.02 ± 0.96 | 16.98 ± 0.96 | 84.70 ± 0.98 | [95, 86, 86] | 7.13s |
| Author Repo (Cutout L=16) | 10k P2 subset (3 seeds) | 84.04 ± 0.48 | 15.96 ± 0.48 | 86.07 ± 0.53 | [85, 79, 92] | 7.25s |
| Self-Coded (No Cutout) | 10k P2 subset (3 seeds) | 83.88 ± 0.56 | 16.12 ± 0.56 | 85.37 ± 0.82 | [80, 109, 86] | 7.49s |
| Self-Coded (Cutout L=16) | 10k P2 subset (3 seeds) | 84.27 ± 0.75 | 15.73 ± 0.75 | 86.03 ± 0.52 | [105, 88, 85] | 7.53s |

- **Đối chiếu Author vs Self-Coded (Cutout L=16):** |Δ Test Acc| = `0.23%`, max(std) = `0.75%` (nằm trong mức nhiễu giữa các seed).
- **Tác động của Cutout L=16 (Bản tự code):** Δ Test Acc = `+0.39%` (Δ Test Error = `-0.39%`).
- **Tác động của Cutout L=16 (Repo tác giả):** Δ Test Acc = `+1.02%` (Δ Test Error = `-1.02%`).

## Bảng 2: Ablation Kích Thước Ô Vuông Cutout (0, 8, 12, 16, 20 px — 3 Seeds)

| Cạnh ô vuông (px) | Diện tích che tối đa | Val Acc (%) | Test Accuracy (%) ↑ | Test Error (%) ↓ | Stopped Epochs | Time/Epoch |
| ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 0 | 0.00% | 85.37 ± 0.82 | 83.88 ± 0.56 | 16.12 ± 0.56 | [80, 109, 86] | 7.49s |
| 8 | 6.25% | 85.37 ± 0.52 | 84.43 ± 0.51 | 15.57 ± 0.51 | [78, 80, 110] | 7.03s |
| 12 | 14.06% | 86.50 ± 0.59 | 84.46 ± 0.75 | 15.54 ± 0.75 | [102, 89, 89] | 7.01s |
| 16 | 25.00% | 86.03 ± 0.52 | 84.27 ± 0.75 | 15.73 ± 0.75 | [105, 88, 85] | 7.53s |
| 20 | 39.06% | 84.47 ± 0.37 | 82.26 ± 0.59 | 17.74 ± 0.59 | [101, 80, 79] | 7.53s |

- **Kích thước tốt nhất trên tập con P2:** `L = 12 px` (Test Acc = `84.46 ± 0.75%`, Test Error = `15.54 ± 0.75%`).
