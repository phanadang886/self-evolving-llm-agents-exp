# Thực nghiệm kiểm chứng: Tự tiến hóa dựa trên kinh nghiệm của LLM Agents

Kho lưu trữ này chứa mã nguồn, notebook đã chạy, dữ liệu JSON và ảnh chụp đầu ra trên Google Colab Pro phục vụ **Mục 4.8** và **Phụ lục A** trong báo cáo bài tập lớn học phần **Khai phá dữ liệu (INT3209E 3)**, Nhóm 7, Trường Đại học Công nghệ, ĐHQGHN (UET-VNU).

## Môi trường thực nghiệm

- **Nền tảng:** Google Colab Pro (Python 3.13)
- **GPU:** `NVIDIA L4` (23.034 MiB VRAM)
- **Mô hình nền:** `Qwen/Qwen2.5-3B-Instruct` (`bfloat16`, `temperature = 0.0` cho suy luận chuẩn)
- **Bộ nhúng văn bản:** `sentence-transformers/all-MiniLM-L6-v2` (CPU)
- **Hạt giống ngẫu nhiên:** `seed = 42`

## Kết quả đo được

### Thí nghiệm 1: HotpotQA `distractor` (`validation`, 40 train / 40 test)

| Cấu hình | EM (%) | F1 (%) | Tok vào | Tok tổng | Độ trễ (s) | Token / câu đúng |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (CoT, 1 lượt) | 55,00 | 61,68 | 733,0 | 826,3 | 4,08 | 1.502,3 |
| Reflexion (≤3 lượt; TB 1,82) | **67,50** | **73,25** | 1.603,5 | 1.865,5 | 11,42 | 2.763,6 |
| ExpeL-lite (R0, k=2) | 37,50 | 50,71 | 1.041,8 | 1.132,6 | **4,05** | 3.020,3 |
| EvolveR-SFT-lite (tắt truy xuất) | 57,50 | 63,58 | 733,0 | **823,4** | 5,49 | **1.432,0** |
| EvolveR-SFT-lite (bật top-3) | 57,50 | 66,38 | 788,9 | 880,0 | 5,53 | 1.530,3 |

Trên tập huấn luyện (`n = 40`), Baseline đạt EM `35,0%` (`14/40`, F1 `44,28%`) và Reflexion (≤2 lượt) đạt `45,0%` (`18/40`, F1 `59,08%`, tạo `4` cặp thất bại chuyển sang thành công). Khi tinh chỉnh LoRA (`r = 8`, 2 epoch trên 18 quỹ đạo đúng), hàm mất mát giảm từ `0,3368` xuống `0,2634`.

### Thí nghiệm 2: Sinh công cụ Python kiểm thử qua `sandbox` (4 train / 15 test)

| Nhóm tác vụ (số bài) | Không KN (FP / Pass@3) | Có KN (FP / Pass@3) | TB lượt sửa (Không KN) | TB lượt sửa (Có KN) |
| :--- | :---: | :---: | :---: | :---: |
| `excel_style` (5) | 0/5 (0,0%) / 0/5 | 0/5 (0,0%) / 0/5 | 2,00 | 2,00 |
| `csv_dirty` (6) | **3/6 (50,0%)** / **3/6** | 1/6 (16,7%) / 1/6 | **1,00** | 1,67 |
| `json_agg` (4) | **3/4 (75,0%)** / 3/4 | 0/4 (0,0%) / 3/4 | **0,50** | 1,25 |
| **Tổng hợp (15)** | **6/15 (40,0%)** / **6/15** | 1/15 (6,7%) / 4/15 | **1,20** | 1,67 |

Trong giới hạn 160 token khi tự rút quy tắc, mô hình 3B gán nhầm mã màu xanh lá thành `'0000FF'` (mã màu xanh dương) và cắt cụt câu ở quy tắc thứ ba, khiến tỷ lệ đạt lần đầu giảm từ `6/15` xuống `1/15`. Vòng sửa lỗi dựa trên thông báo từ `sandbox` sau đó cứu được `3/4` tác vụ JSON lồng nhau (`Pass@3 = 4/15`).

## Cấu trúc thư mục

```text
.
├── colab_controlled_experiment.ipynb      # Notebook đã chạy kèm đầy đủ đầu ra các cell
├── colab_experiment_runner.py             # Kịch bản Python độc lập để chạy lại
├── results/
│   ├── suite1_hotpotqa_results.json       # Kết quả Thí nghiệm 1 và 5 insight ExpeL-lite
│   └── suite2_tools_results.json          # Kết quả Thí nghiệm 2 và quy tắc thô tự rút
└── screenshots/
    ├── cell1_gpu_setup.png
    ├── cell2_hotpotqa_baseline_reflexion.png
    ├── cell4_evolver_sft.png
    └── cell5_mem2evolve_tools.png
```

## Cách chạy lại

- Mở trực tiếp `colab_controlled_experiment.ipynb` trên Google Colab (chọn runtime GPU `L4`) và chạy lần lượt từ Cell 1 đến Cell 5.
- Hoặc chạy bằng dòng lệnh trên máy có GPU tương đương: `PYTHONHASHSEED=42 python colab_experiment_runner.py`. Đặt `PYTHONHASHSEED=42` giúp cố định thứ tự xáo trộn các đoạn văn gây nhiễu giữa các phiên Python.

## Ảnh chụp đầu ra trên Google Colab Pro

![Cell 1: Kiểm tra GPU và tải mô hình](screenshots/cell1_gpu_setup.png)
![Cell 2: HotpotQA Baseline và Reflexion](screenshots/cell2_hotpotqa_baseline_reflexion.png)
![Cell 4: Huấn luyện và đánh giá EvolveR-SFT-lite](screenshots/cell4_evolver_sft.png)
![Cell 5: Sinh công cụ Python với Mem2Evolve-lite](screenshots/cell5_mem2evolve_tools.png)
