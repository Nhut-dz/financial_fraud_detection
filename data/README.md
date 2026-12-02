# Dữ liệu

Đồ án dùng bộ dữ liệu tổng hợp **Credit Card Transactions Fraud Detection Dataset** (Kartik Shenoy, Kaggle),
sinh bằng công cụ [Sparkov Data Generation](https://github.com/namebrandon/Sparkov_Data_Generation).

## Cách tải

1. Truy cập https://www.kaggle.com/datasets/kartik2112/fraud-detection (cần tài khoản Kaggle).
2. Tải và giải nén, lấy hai tệp `fraudTrain.csv` và `fraudTest.csv`.
3. Đặt hai tệp vào thư mục này:

```
data/
├── fraudTrain.csv   # 1.296.675 giao dịch, 01/2019 – 06/2020 (≈ 351 MB)
└── fraudTest.csv    #   555.719 giao dịch, 06/2020 – 12/2020 (≈ 150 MB)
```

Hoặc dùng Kaggle CLI (đã cấu hình `~/.kaggle/kaggle.json`):

```bash
kaggle datasets download -d kartik2112/fraud-detection -p data --unzip
```

## Kiểm tra nhanh

| Tệp | Số dòng | Số gian lận |
|---|---|---|
| fraudTrain.csv | 1.296.675 | 7.506 |
| fraudTest.csv | 555.719 | 2.145 |

Chương trình tự kiểm tra chất lượng (thiếu, trùng lặp, số tiền ≤ 0) khi đọc dữ liệu; kết quả ghi ở
`report/results/data_info.json`.

## Ghi chú

- Dữ liệu là **mô phỏng**: không chứa thông tin người thật. Các cột định danh (`first`, `last`, `street`) vẫn bị loại
  bỏ ngay khi đọc để giữ đúng nguyên tắc xử lý dữ liệu cá nhân.
- Tệp dữ liệu không được đưa vào git (xem `.gitignore`) vì dung lượng lớn.
