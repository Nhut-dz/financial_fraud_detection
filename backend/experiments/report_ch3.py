"""Chương 3: Phân tích và tiền xử lý dữ liệu."""
from __future__ import annotations

from .common import CATEGORY_VI
from .docx_helpers import Report, d, f, func, r, rad, sub, sup, t
from .report_fmt import fl, n, pct

COLUMNS = [
    ("trans_date_trans_time", "Thời điểm giao dịch", "Dùng: sắp xếp, đặc trưng thời gian, chia tập"),
    ("cc_num", "Số thẻ tín dụng", "Dùng để nhóm lịch sử theo thẻ (không làm đặc trưng)"),
    ("merchant", "Tên đơn vị chấp nhận thẻ", "Không dùng (100% có tiền tố “fraud_” do bộ sinh dữ liệu)"),
    ("category", "Loại dịch vụ (14 loại)", "Dùng: mã hóa one-hot và tỷ lệ sử dụng theo thẻ"),
    ("amt", "Số tiền giao dịch (USD)", "Dùng: đặc trưng tài chính chính"),
    ("first, last", "Họ, tên chủ thẻ", "Loại bỏ (thông tin định danh cá nhân – PII)"),
    ("gender, dob, job", "Giới tính, ngày sinh, nghề nghiệp", "Không dùng (nhân khẩu học, tránh thiên lệch)"),
    ("street, city, state, zip", "Địa chỉ chủ thẻ", "Loại bỏ street (PII); không dùng các cột còn lại"),
    ("lat, long", "Tọa độ nơi ở chủ thẻ", "Dùng để tính khoảng cách nhà → merchant"),
    ("city_pop", "Dân số thành phố", "Không dùng"),
    ("trans_num", "Mã giao dịch (duy nhất)", "Khóa định danh giao dịch"),
    ("unix_time", "Thời điểm dạng Unix", "Không dùng (trùng thông tin thời điểm)"),
    ("merch_lat, merch_long", "Tọa độ merchant", "Dùng: khoảng cách, tốc độ di chuyển"),
    ("is_fraud", "Nhãn: 1 = gian lận, 0 = hợp lệ", "Biến mục tiêu"),
]

FEATURES = [
    ("Số tiền", "amt", "Số tiền giao dịch (USD)"),
    ("Số tiền", "log_amt", "log(1 + amt), giảm độ lệch phải"),
    ("Số tiền", "amt_ratio_card_mean", "amt chia trung bình số tiền các giao dịch trước của thẻ"),
    ("Số tiền", "amt_zscore_card", "(amt − μ) / σ theo các giao dịch trước của thẻ, cắt trong [−50; 50]"),
    ("Thời gian", "hour, day_of_week", "Giờ trong ngày, thứ trong tuần"),
    ("Thời gian", "is_night", "1 nếu giao dịch trong khung 22h–3h (xác định từ EDA trên tập huấn luyện)"),
    ("Thời gian", "hours_since_prev", "Số giờ từ giao dịch trước của thẻ (tối đa 720)"),
    ("Tần suất", "n_tx_1h, n_tx_24h, n_tx_7d", "Số giao dịch của thẻ trong 1 giờ / 24 giờ / 7 ngày trước"),
    ("Tần suất", "amt_sum_24h", "Tổng số tiền của thẻ trong 24 giờ trước"),
    ("Địa lý", "dist_home_merch_km", "Khoảng cách haversine từ nhà chủ thẻ đến merchant (km)"),
    ("Địa lý", "dist_prev_merch_km", "Khoảng cách giữa merchant hiện tại và merchant của giao dịch trước (km)"),
    ("Địa lý", "speed_kmh", "dist_prev_merch_km / max(hours_since_prev, 1/60): tốc độ di chuyển ngụ ý"),
    ("Loại dịch vụ", "card_cat_share", "Tỷ lệ giao dịch trước của thẻ thuộc cùng loại dịch vụ"),
    ("Loại dịch vụ", "cat_* (14 cột)", "Mã hóa one-hot của category"),
]


def chapter3(R: Report, D: dict) -> None:
    info, eda, tr = D["info"], D["eda"], D["train"]
    sp = info["splits"]
    cls = eda["fig_class_distribution"]
    facts = eda.get("dataset_facts", {})
    amt = info["amt_describe_by_class"]
    R.chapter_heading("Phân tích và tiền xử lý dữ liệu")

    # ---------------------------------------------------------------- 3.1
    R.h2("3.1. Nguồn gốc bộ dữ liệu")
    R.para("Đồ án sử dụng bộ dữ liệu **Credit Card Transactions Fraud Detection Dataset** do Kartik Shenoy công bố trên "
           "Kaggle [16]. Đây là dữ liệu **tổng hợp (synthetic)** được sinh bằng công cụ mã nguồn mở **Sparkov Data "
           "Generation** của Brandon Harris [17]. Theo mô tả của tác giả, công cụ tạo ra danh sách khách hàng giả lập "
           "(họ tên, địa chỉ, tọa độ, nghề nghiệp, ngày sinh) rồi sinh giao dịch cho từng khách hàng dựa trên các *hồ "
           "sơ hành vi* (profile) theo nhóm nhân khẩu học, quy định tần suất giao dịch, phân bố số tiền theo loại dịch "
           "vụ và khung giờ; giao dịch gian lận được chèn vào theo các kịch bản riêng. Bộ dữ liệu gồm hai tệp "
           "`fraudTrain.csv` và `fraudTest.csv`, bao phủ giai đoạn từ "
           f"{info['time_start'][:10]} đến {info['time_end'][:10]}.")
    R.para("Lý do lựa chọn: (i) quy mô lớn — "
           f"{n(info['n_rows'])} giao dịch, vượt xa yêu cầu tối thiểu 500 mẫu; (ii) có đầy đủ các trường cần cho yêu "
           "cầu trích xuất đặc trưng của đề tài: số tiền, thời điểm (để tính tần suất theo khung giờ), tọa độ chủ thẻ và "
           "merchant (để tính khoảng cách địa lý), loại dịch vụ; (iii) có mã thẻ nên xây dựng được đặc trưng theo lịch "
           "sử từng thẻ; (iv) có trục thời gian liên tục nên chia tập theo thời gian được. Bộ “Credit Card Fraud "
           "Detection” (châu Âu, 2013) cũng phổ biến nhưng các đặc trưng đã bị biến đổi PCA thành V1–V28 nên không thể "
           "trích xuất đặc trưng tần suất, địa lý hay loại dịch vụ như đề tài yêu cầu.")
    R.para("**Hạn chế của dữ liệu tổng hợp.** Hành vi gian lận được sinh theo kịch bản nên có quy luật rõ hơn dữ liệu "
           "thật; vị trí merchant được sinh ngẫu nhiên quanh nơi ở của chủ thẻ (độ lệch tối đa "
           f"{fl(info['merch_dist_deg']['max_abs_dlat'], 2)}° vĩ độ và {fl(info['merch_dist_deg']['max_abs_dlong'], 2)}° "
           "kinh độ — đo trực tiếp trên dữ liệu) nên đặc trưng địa lý kém ý nghĩa hơn thực tế; tên merchant đều có tiền "
           "tố “fraud_” " + (f"({pct(facts['merchant_prefix_fraud_share'], 0)} số dòng) " if facts else "") +
           "nên không mang thông tin. Các kết luận của đồ án vì vậy cần được hiểu trong phạm vi dữ liệu mô phỏng.")

    # ---------------------------------------------------------------- 3.2
    R.h2("3.2. Cấu trúc và ý nghĩa các trường dữ liệu")
    R.para(f"Mỗi dòng là một giao dịch với {len(info['columns_raw'])} cột (không kể cột chỉ số). Bảng 3.1 mô tả ý nghĩa "
           "và cách xử lý từng trường.")
    R.table(["Trường", "Ý nghĩa", "Cách sử dụng trong đồ án"], [list(c) for c in COLUMNS],
            "Cấu trúc các trường của bộ dữ liệu Sparkov", [4.2, 4.8, 7.0], font_size=10.5, key="columns")

    # ---------------------------------------------------------------- 3.3
    R.h2("3.3. Thống kê mô tả")
    R.table(["Thông tin", "Giá trị"], [
        ["Tổng số giao dịch", n(info["n_rows"])],
        ["Số giao dịch gian lận / hợp lệ", f"{n(info['n_fraud'])} / {n(info['n_rows'] - info['n_fraud'])}"],
        ["Tỷ lệ gian lận", pct(cls["fraud_rate_overall"], 3)],
        ["Tỷ lệ mất cân bằng (hợp lệ : gian lận)", f"≈ {fl(cls['imbalance_ratio'], 0)} : 1"],
        ["Số thẻ / số merchant / số loại dịch vụ / số bang",
         f"{n(info['n_cards'])} / {n(info['n_merchants'])} / {info['n_categories']} / {info['n_states']}"],
        ["Số giao dịch mỗi thẻ (nhỏ nhất – trung vị – lớn nhất)",
         f"{n(facts['tx_per_card_min'])} – {n(facts['tx_per_card_median'])} – {n(facts['tx_per_card_max'])}" if facts else "–"],
        ["Số thẻ có ít nhất một giao dịch gian lận", f"{n(facts['cards_with_fraud'])} / {n(facts['n_cards'])}" if facts else "–"],
        ["Khoảng thời gian", f"{info['time_start'][:10]} → {info['time_end'][:10]}"],
    ], "Thống kê tổng quan bộ dữ liệu", [9.0, 7.0], align=["l", "r"], key="overview")
    R.para("Thống kê số tiền theo lớp (Bảng 3.3) cho thấy giao dịch gian lận có số tiền điển hình cao hơn hẳn: trung vị "
           f"{fl(amt['Gian lận']['50%'], 2)} USD so với {fl(amt['Hợp lệ']['50%'], 2)} USD ở giao dịch hợp lệ. Đáng chú "
           f"ý, số tiền gian lận lớn nhất chỉ là {fl(amt['Gian lận']['max'], 2)} USD trong khi giao dịch hợp lệ lên tới "
           f"{fl(amt['Hợp lệ']['max'], 2)} USD — nghĩa là “số tiền lớn” chưa đủ để kết luận gian lận.")
    rows = []
    for k, lab in [("mean", "Trung bình"), ("std", "Độ lệch chuẩn"), ("min", "Nhỏ nhất"), ("25%", "Phân vị 25%"),
                   ("50%", "Trung vị"), ("75%", "Phân vị 75%"), ("max", "Lớn nhất")]:
        rows.append([lab, fl(amt["Hợp lệ"][k], 2), fl(amt["Gian lận"][k], 2)])
    R.table(["Thống kê (USD)", "Hợp lệ", "Gian lận"], rows, "Thống kê mô tả số tiền giao dịch theo lớp",
            [6, 5, 5], align=["l", "r", "r"], key="amt_stats")

    # ---------------------------------------------------------------- 3.4
    R.h2("3.4. Kiểm tra chất lượng dữ liệu")
    q = info["quality"]
    R.para("Chương trình kiểm tra tự động các vấn đề chất lượng phổ biến; kết quả ở Bảng 3.4.")
    R.table(["Tiêu chí kiểm tra", "fraudTrain.csv", "fraudTest.csv", "Xử lý"], [
        ["Số dòng", n(q["train_file"]["rows"]), n(q["test_file"]["rows"]), "–"],
        ["Ô dữ liệu thiếu", n(q["train_file"]["missing_cells"]), n(q["test_file"]["missing_cells"]),
         "Không cần điền khuyết"],
        ["Trùng mã giao dịch (trans_num)", n(q["train_file"]["duplicate_trans_num"]), n(q["test_file"]["duplicate_trans_num"]),
         "Không có"],
        ["Dòng trùng lặp toàn bộ (trừ mã GD)", n(info["duplicate_rows_exact"]) + " (cả hai tệp)", "", "Không có"],
        ["Số tiền ≤ 0", n(q["train_file"]["amt_le_0"]), n(q["test_file"]["amt_le_0"]), "Không có"],
        ["Số giao dịch gian lận", n(q["train_file"]["fraud"]), n(q["test_file"]["fraud"]), "–"],
    ], "Kết quả kiểm tra chất lượng dữ liệu", [5.6, 3.0, 3.0, 4.4], align=["l", "r", "r", "l"], key="quality")
    R.para("Dữ liệu không có giá trị thiếu và không có bản ghi trùng lặp, do đó không cần bước điền khuyết hay loại trùng. "
           "Dù vậy, các bước kiểm tra vẫn được giữ trong pipeline (`ffd.data.audit_quality`) để phát hiện vấn đề nếu "
           "dữ liệu đầu vào thay đổi. Ngoài ra, các cột định danh cá nhân (first, last, street) được loại bỏ ngay khi đọc "
           "dữ liệu.")

    # ---------------------------------------------------------------- 3.5
    R.h2("3.5. Phân tích khám phá dữ liệu (EDA)")
    R.h3("3.5.1. Phân bố giao dịch hợp lệ và gian lận")
    R.figure("fig_3_1_class_distribution.png", "Phân bố giao dịch hợp lệ và gian lận: (a) toàn bộ dữ liệu, (b) theo tập "
             "huấn luyện/xác thực/kiểm thử, (c) tỷ lệ gian lận theo tập.", key="class")
    R.para(f"Hình 3.1 cho thấy mức mất cân bằng nghiêm trọng: chỉ {pct(cls['fraud_rate_overall'])} giao dịch là gian lận, "
           f"tương ứng khoảng {fl(cls['imbalance_ratio'], 0)} giao dịch hợp lệ cho mỗi giao dịch gian lận. Tỷ lệ gian lận "
           f"giảm dần theo thời gian: {pct(sp['train']['fraud_rate'], 3)} (huấn luyện), {pct(sp['val']['fraud_rate'], 3)} "
           f"(xác thực) và {pct(sp['test']['fraud_rate'], 3)} (kiểm thử). Sự dịch chuyển phân bố này là điều kiện thực tế "
           "mà mô hình phải đối mặt khi triển khai, và là lý do cần chọn ngưỡng/đánh giá cẩn thận thay vì giả định phân bố "
           "không đổi.")
    m = eda["fig_monthly"]
    R.figure("fig_3_2_monthly.png", "Số giao dịch và tỷ lệ gian lận theo tháng; đường nét đứt là mốc bắt đầu tập xác "
             "thực và tập kiểm thử.", key="monthly")
    R.para(f"Theo tháng (Hình 3.2), lượng giao dịch có tính mùa vụ rõ (tăng mạnh vào cuối năm), còn tỷ lệ gian lận dao "
           f"động từ {pct(m['monthly_rate_min'])} (tháng {m['monthly_rate_min_month'][5:7]}/{m['monthly_rate_min_month'][:4]}) "
           f"đến {pct(m['monthly_rate_max'])} (tháng {m['monthly_rate_max_month'][5:7]}/{m['monthly_rate_max_month'][:4]}). "
           "Tỷ lệ gian lận thấp hơn vào các tháng cao điểm cuối năm do số giao dịch hợp lệ tăng mạnh.")

    R.h3("3.5.2. Số tiền giao dịch")
    R.figure("fig_3_3_amount.png", "Số tiền giao dịch: (a) phân bố theo lớp (thang log), (b) tỷ lệ gian lận theo khoảng "
             "số tiền (tập huấn luyện).", key="amount")
    ab = eda["fig_amount"]["fraud_rate_by_amount_bin"]
    R.para("Phân bố số tiền của hai lớp khác biệt rõ (Hình 3.3a): giao dịch hợp lệ tập trung ở mức vài chục USD, còn giao "
           "dịch gian lận có hai cụm — các giao dịch nhỏ (dưới khoảng 20 USD, phù hợp kịch bản thử thẻ) và cụm lớn từ vài "
           f"trăm đến khoảng 1.300 USD. Tỷ lệ gian lận theo khoảng số tiền (Hình 3.3b) tăng vọt từ {pct(ab['100–200'])} ở "
           f"khoảng 100–200 USD lên {pct(ab['800–1k'])} ở khoảng 800–1.000 USD; không có giao dịch gian lận nào trên "
           "1.500 USD. Như vậy quan hệ giữa số tiền và gian lận là **phi tuyến**, phù hợp với các mô hình cây.")

    R.h3("3.5.3. Thời điểm giao dịch")
    h = eda["fig_hour"]
    R.figure("fig_3_4_hour.png", "Số giao dịch và tỷ lệ gian lận theo giờ trong ngày (tập huấn luyện).", key="hour")
    R.para(f"Khung giờ đêm 22h–3h chỉ chiếm {pct(h['share_all_at_night'], 1)} tổng số giao dịch nhưng chứa tới "
           f"{pct(h['share_fraud_at_night'], 1)} số giao dịch gian lận (Hình 3.4); tỷ lệ gian lận ban đêm là "
           f"{pct(h['fraud_rate_night'])}, cao gấp khoảng {fl(h['fraud_rate_night'] / h['fraud_rate_day'], 0)} lần ban "
           f"ngày ({pct(h['fraud_rate_day'])}). Đây là cơ sở để xây dựng đặc trưng nhị phân `is_night`. Khung giờ được "
           "xác định **chỉ trên tập huấn luyện** để không rò rỉ thông tin từ tập kiểm thử.")

    R.h3("3.5.4. Loại dịch vụ")
    c = eda["fig_category"]["fraud_rate_by_category"]
    top = sorted(c.items(), key=lambda kv: -kv[1])[:3]
    low = sorted(c.items(), key=lambda kv: kv[1])[0]
    R.figure("fig_3_5_category.png", "Số giao dịch và tỷ lệ gian lận theo loại dịch vụ (tập huấn luyện).", key="category")
    R.para("Tỷ lệ gian lận khác nhau đáng kể giữa các loại dịch vụ (Hình 3.5). Ba loại rủi ro cao nhất là " +
           ", ".join(f"{CATEGORY_VI[k].lower()} ({pct(v)})" for k, v in top) +
           f", trong khi thấp nhất là {CATEGORY_VI[low[0]].lower()} ({pct(low[1])}). Các giao dịch trực tuyến (`*_net`) "
           "và mua sắm/tạp hóa tại cửa hàng là mục tiêu chính của kẻ gian — phù hợp với kịch bản CNP và tiêu thụ hàng "
           "hóa dễ quy đổi.")

    # ---------------------------------------------------------------- 3.6
    R.h2("3.6. Trích xuất đặc trưng tài chính")
    R.para("Từ 9 trường thô có ý nghĩa (thời điểm, thẻ, số tiền, loại dịch vụ, tọa độ), đồ án xây dựng "
           f"{tr['n_features'] if tr else 30} đặc trưng chia thành năm nhóm (Bảng 3.5), bám sát yêu cầu đề tài về số tiền, "
           "tần suất theo khung giờ, khoảng cách địa lý và loại dịch vụ. Nguyên tắc quan trọng nhất: **mọi đặc trưng theo "
           "thẻ chỉ dùng các giao dịch có thời điểm trước giao dịch hiện tại** (cửa sổ trượt `closed='left'`) và không "
           "dùng nhãn. Nhờ vậy, đặc trưng tại thời điểm huấn luyện trùng khớp với đặc trưng tính được khi chấm điểm trực "
           "tuyến, và không có rò rỉ thông tin tương lai.")
    R.table(["Nhóm", "Đặc trưng", "Ý nghĩa / cách tính"], [list(x) for x in FEATURES],
            "Danh sách đặc trưng được trích xuất", [2.6, 4.6, 8.8], font_size=10.5, key="features")
    R.para("Khoảng cách địa lý được tính bằng công thức haversine trên mặt cầu bán kính *r* = 6.371 km, với φ là vĩ độ "
           "và λ là kinh độ (radian):")
    R.equation(r("d") + r("=") + r("2r") + r("·") + func("arcsin", rad(sup(t("sin"), r("2")) + d(f(r("Δφ"), r("2"))) +
               r("+") + func("cos", sub(r("φ"), r("1"))) + func("cos", sub(r("φ"), r("2"))) + sup(t("sin"), r("2")) +
               d(f(r("Δλ"), r("2"))))))
    R.para("Đặc trưng độ lệch số tiền so với thói quen của thẻ được tính từ trung bình μ và độ lệch chuẩn σ của các giao "
           "dịch **trước đó** (cập nhật tích lũy):")
    R.equation(t("amt_zscore_card") + r("=") + f(t("amt") + r("−") + sub(r("μ"), t("prev")), sub(r("σ"), t("prev"))))
    R.equation(t("amt_ratio_card_mean") + r("=") + f(t("amt"), sub(r("μ"), t("prev"))))
    med = eda["fig_engineered"]["median_by_class"]
    R.figure("fig_3_6_engineered_features.png", "Phân bố một số đặc trưng hành vi theo lớp (tập huấn luyện, trục tung "
             "log(1 + giá trị)).", key="engineered")
    R.para("Hình 3.6 xác nhận các đặc trưng hành vi tách lớp tốt: trung vị tỷ lệ số tiền so với trung bình của thẻ là "
           f"{fl(med['amt_ratio_card_mean']['Gian lận'], 2)} ở giao dịch gian lận so với "
           f"{fl(med['amt_ratio_card_mean']['Hợp lệ'], 2)} ở giao dịch hợp lệ; tổng tiền 24 giờ trước tương ứng "
           f"{fl(med['amt_sum_24h']['Gian lận'], 0)} và {fl(med['amt_sum_24h']['Hợp lệ'], 0)} USD; thời gian từ giao "
           f"dịch trước ngắn hơn ({fl(med['hours_since_prev']['Gian lận'], 2)} so với "
           f"{fl(med['hours_since_prev']['Hợp lệ'], 2)} giờ) — dấu hiệu tiêu tiền dồn dập. Ngược lại, khoảng cách nhà → "
           f"merchant gần như trùng nhau ({fl(med['dist_home_merch_km']['Gian lận'], 1)} và "
           f"{fl(med['dist_home_merch_km']['Hợp lệ'], 1)} km) do cách sinh dữ liệu đã nêu ở mục 3.1. Tốc độ di chuyển "
           "ngụ ý cao hơn ở gian lận chủ yếu vì khoảng thời gian giữa hai giao dịch ngắn hơn, không phải do vị trí xa.")

    # ---------------------------------------------------------------- 3.7
    R.h2("3.7. Phân tích tương quan giữa các đặc trưng")
    cr = eda["fig_correlation"]
    R.figure("fig_3_7_correlation.png", "Ma trận tương quan Pearson giữa các đặc trưng định lượng và nhãn is_fraud "
             "(tập huấn luyện).", key="corr")
    tp = cr["top_feature_pairs"]
    ct = list(cr["corr_with_target"].items())
    R.para("Ma trận tương quan (Hình 3.7) cho thấy các nhóm đặc trưng có tương quan cao với nhau: " +
           "; ".join(f"`{p['a']}` – `{p['b']}` (r = {fl(p['r'], 2)})" for p in tp[:4]) +
           ". Đây là đa cộng tuyến có chủ đích (cùng mô tả số tiền hoặc tần suất ở các góc nhìn khác nhau); các mô hình "
           "cây không bị ảnh hưởng nhiều bởi đa cộng tuyến về mặt dự đoán, nhưng độ quan trọng sẽ bị chia sẻ giữa các "
           "đặc trưng tương quan.")
    R.para("Tương quan tuyến tính với nhãn cao nhất thuộc về " +
           ", ".join(f"`{k}` ({fl(v, 3)})" for k, v in ct[:4]) +
           f"; các đặc trưng địa lý như `dist_home_merch_km` gần như bằng 0 ({fl(cr['corr_with_target']['dist_home_merch_km'], 4)}). "
           "Các hệ số đều nhỏ (|r| < 0,3) vì quan hệ giữa đặc trưng và gian lận là phi tuyến và có tương tác (ví dụ: số "
           "tiền lớn **và** ban đêm), điều mà hệ số Pearson không nắm bắt được — lý do lựa chọn mô hình phi tuyến.")

    # ---------------------------------------------------------------- 3.8
    R.h2("3.8. Phân tích và xử lý ngoại lai")
    o = {x["feature"]: x for x in eda["outlier_analysis"]["outliers"]}
    R.para(f"Ngoại lai được xác định theo quy tắc IQR (công thức {R.eq_labels.get('iqr', '2.12')}) trên tập huấn luyện. Kết quả (Bảng 3.6, Hình 3.8) "
           "là bằng chứng định lượng cho nguyên tắc **không loại bỏ ngoại lai một cách tùy tiện**.")
    R.table(["Đặc trưng", "Ngưỡng trên", "Số ngoại lai", "% dòng", "Tỷ lệ gian lận trong ngoại lai",
             "% gian lận nằm trong ngoại lai"],
            [[k, fl(v["upper_fence"], 2), n(v["n_outliers"]), pct(v["pct_outliers"]), pct(v["fraud_rate_outliers"]),
              pct(v["share_of_fraud_in_outliers"], 1)] for k, v in o.items()],
            "Phân tích ngoại lai theo quy tắc IQR (tập huấn luyện)", [3.6, 2.2, 2.4, 1.8, 3.0, 3.0], font_size=10,
            align=["l", "r", "r", "r", "r", "r"], key="outliers")
    R.figure("fig_3_8_outliers.png", "Ngoại lai và gian lận: (a) tỷ lệ gian lận trong vùng ngoại lai so với vùng bình "
             "thường, (b) tỷ lệ giao dịch gian lận rơi vào vùng ngoại lai.", key="outliers_fig")
    R.para(f"Với số tiền giao dịch, vùng ngoại lai (trên {fl(o['amt']['upper_fence'], 2)} USD) chỉ chiếm "
           f"{pct(o['amt']['pct_outliers'])} số dòng nhưng chứa tới **{pct(o['amt']['share_of_fraud_in_outliers'], 1)} "
           f"số giao dịch gian lận**; tỷ lệ gian lận trong vùng này là {pct(o['amt']['fraud_rate_outliers'])}, gấp "
           f"khoảng {fl(o['amt']['fraud_rate_outliers'] / o['amt']['fraud_rate_inliers'], 0)} lần vùng bình thường. Nếu "
           "xóa ngoại lai, ta sẽ xóa phần lớn chính các mẫu cần phát hiện. Vì vậy đồ án áp dụng chiến lược:")
    R.bullets([
        "**Giữ nguyên toàn bộ giao dịch** trong mọi tập dữ liệu.",
        "**Mô hình cây** (Random Forest, XGBoost): dùng giá trị gốc, vì phép chia theo ngưỡng không nhạy với độ lớn ngoại lai.",
        "**Autoencoder:** biến đổi log(1 + x) cho các đặc trưng lệch phải, sau đó **cắt ngưỡng (winsorize)** tại phân "
        "vị 0,1% và 99,9% ước lượng trên giao dịch hợp lệ của tập huấn luyện, để vài giá trị cực lớn không chi phối hàm "
        "mất mát MSE. Cắt ngưỡng chỉ giới hạn giá trị chứ không xóa dòng.",
    ])

    # ---------------------------------------------------------------- 3.9
    R.h2("3.9. Chuẩn hóa dữ liệu")
    s = eda["fig_scaling"]
    R.figure("fig_3_9_scaling.png", "Ảnh hưởng của các phép chuẩn hóa lên phân bố số tiền giao dịch (mẫu 300.000 giao "
             "dịch huấn luyện).", key="scaling")
    R.para(f"Số tiền giao dịch có độ lệch (skewness) {fl(s['skew_raw'], 1)} — lệch phải rất mạnh (Hình 3.9a). "
           "MinMaxScaler chỉ co giãn tuyến tính nên giữ nguyên hình dạng lệch và bị giá trị cực đại chi phối: "
           f"99% giao dịch bị dồn vào đoạn [0; {fl(s['minmax_p99'], 3)}] (Hình 3.9b). StandardScaler cũng không thay "
           "đổi hình dạng phân bố (Hình 3.9c). Kết hợp log(1 + x) với StandardScaler đưa độ lệch về "
           f"{fl(s['skew_log_std'], 2)}, phân bố gần đối xứng hơn nhiều (Hình 3.9d).")
    R.para("Do đó đồ án chọn **log1p + StandardScaler** cho các mô hình nhạy thang đo — Autoencoder và không gian khoảng "
           "cách của SMOTE — với tham số μ, σ fit **chỉ trên tập huấn luyện** (Autoencoder: chỉ trên giao dịch hợp lệ của "
           "tập huấn luyện). Random Forest và XGBoost dùng đặc trưng gốc vì bất biến với phép biến đổi đơn điệu.")

    # ---------------------------------------------------------------- 3.10
    R.h2("3.10. Phân chia tập dữ liệu và phòng tránh rò rỉ dữ liệu")
    R.para("Thay vì chia ngẫu nhiên, dữ liệu được chia **theo thời gian** để mô phỏng đúng tình huống triển khai: mô "
           "hình học từ quá khứ và dự đoán tương lai. Tệp `fraudTest.csv` (nửa cuối năm 2020) được giữ nguyên làm tập "
           "kiểm thử; tệp `fraudTrain.csv` được tách tại mốc 21/03/2020 thành tập huấn luyện và tập xác thực.")
    R.table(["Tập", "Khoảng thời gian", "Số giao dịch", "Gian lận", "Tỷ lệ", "Vai trò"], [
        ["Huấn luyện", f"{sp['train']['start'][:10]} → {sp['train']['end'][:10]}", n(sp["train"]["rows"]),
         n(sp["train"]["fraud"]), pct(sp["train"]["fraud_rate"], 3), "Học tham số mô hình, fit scaler, SMOTE"],
        ["Xác thực", f"{sp['val']['start'][:10]} → {sp['val']['end'][:10]}", n(sp["val"]["rows"]), n(sp["val"]["fraud"]),
         pct(sp["val"]["fraud_rate"], 3), "Early stopping, chọn biến thể, chọn ngưỡng"],
        ["Kiểm thử", f"{sp['test']['start'][:10]} → {sp['test']['end'][:10]}", n(sp["test"]["rows"]),
         n(sp["test"]["fraud"]), pct(sp["test"]["fraud_rate"], 3), "Đánh giá cuối cùng, dùng một lần"],
    ], "Phân chia tập dữ liệu theo thời gian", [2.2, 4.0, 2.4, 1.6, 1.6, 4.2], font_size=10,
        align=["l", "c", "r", "r", "r", "l"], key="splits")
    R.para("Danh sách các biện pháp chống rò rỉ dữ liệu được áp dụng:")
    R.bullets([
        "Chia theo thời gian, không xáo trộn; tập kiểm thử nằm hoàn toàn sau tập huấn luyện và xác thực.",
        "Đặc trưng theo thẻ chỉ dùng giao dịch trước đó (cửa sổ `closed='left'`, trung bình/độ lệch chuẩn tích lũy loại "
        "trừ giao dịch hiện tại); không đặc trưng nào dùng nhãn.",
        "StandardScaler, ngưỡng cắt phân vị, khung giờ đêm: ước lượng chỉ trên tập huấn luyện.",
        "SMOTE-NC chỉ áp dụng trên tập huấn luyện; tập xác thực và kiểm thử giữ phân bố thật.",
        "Biến thể mô hình, số cây (early stopping) và ngưỡng quyết định chỉ chọn trên tập xác thực; tập kiểm thử chỉ "
        "dùng để báo cáo kết quả một lần.",
    ])
    R.para("Lưu ý: đặc trưng của giao dịch đầu kỳ kiểm thử được tính từ lịch sử của chính thẻ đó trong giai đoạn trước "
           "— điều này hợp lệ vì trong vận hành thực tế, lịch sử giao dịch quá khứ luôn sẵn có tại thời điểm chấm điểm. "
           + (f"Có {n(facts['test_cards_unseen'])} thẻ chỉ xuất hiện trong tập kiểm thử; với các thẻ này, các đặc trưng "
              "lịch sử được tính từ những giao dịch trước đó trong chính tập kiểm thử." if facts else ""))

    # ---------------------------------------------------------------- 3.11
    R.h2("3.11. Xử lý mất cân bằng dữ liệu")
    sm = tr["smote"] if tr else None
    R.para("Kỹ thuật xử lý mất cân bằng được chọn **tùy theo đặc điểm từng mô hình**:")
    R.bullets([
        "**Random Forest và XGBoost:** thử nghiệm và so sánh cả ba phương án — không xử lý, trọng số lớp (class weights: "
        "`class_weight='balanced_subsample'` cho Random Forest, `scale_pos_weight` = "
        f"{fl(tr['config']['xgb_scale_pos_weight'], 1) if tr else '…'} cho XGBoost) và SMOTE-NC. Phương án tốt nhất "
        "được chọn theo PR-AUC trên tập xác thực (mục 5.2).",
        "**Autoencoder:** không tái lấy mẫu; mô hình chỉ học trên giao dịch hợp lệ, nên mất cân bằng không làm hại mà "
        "còn cung cấp dữ liệu huấn luyện dồi dào cho lớp “bình thường”.",
    ])
    R.para("**Lựa chọn SMOTE-NC thay vì SMOTE thường hoặc ADASYN.** Tập đặc trưng chứa biến định danh (loại dịch vụ) và "
           "biến rời rạc (giờ, thứ, cờ ban đêm). SMOTE thường nội suy cả các cột one-hot, sinh ra mẫu vô nghĩa như “0,3 "
           "giải trí + 0,7 du lịch”; ADASYN có cùng hạn chế và còn tập trung sinh mẫu ở vùng chồng lấn — nơi dễ khuếch "
           "đại nhiễu. SMOTE-NC xử lý đúng các biến định danh. Quy trình cụ thể:")
    R.numbered([
        "Biến đổi các đặc trưng liên tục bằng log1p (với cột lệch phải) và StandardScaler fit trên tập huấn luyện, để "
        "khoảng cách k-NN không bị chi phối bởi cột có thang đo lớn.",
        "Các cột loại dịch vụ, giờ, thứ, cờ ban đêm được khai báo là biến định danh cho SMOTE-NC.",
        f"Sinh mẫu với k = {sm['k_neighbors'] if sm else 5} láng giềng đến khi số gian lận bằng "
        f"{pct(sm['ratio'], 0) if sm else '10%'} số hợp lệ; tỷ lệ này tăng mạnh tín hiệu lớp thiểu số nhưng vẫn giữ "
        "phần lớn dữ liệu là thật.",
        "Đưa mẫu tổng hợp về không gian đặc trưng gốc (nghịch đảo chuẩn hóa và log1p, tính lại log_amt và one-hot); "
        "mẫu gốc được giữ nguyên giá trị.",
    ])
    if sm:
        R.figure("fig_3_10_smote.png", "Dữ liệu huấn luyện trước và sau SMOTE-NC: (a) số mẫu theo lớp, (b)–(c) chiếu PCA "
                 "hai chiều của không gian đặc trưng đã chuẩn hóa.", key="smote")
        R.para(f"Sau SMOTE-NC, số giao dịch gian lận trong tập huấn luyện tăng từ {n(sm['before']['fraud'])} lên "
               f"{n(sm['after']['fraud'])} (thêm {n(sm['synthetic'])} mẫu tổng hợp), tỷ lệ gian lận tăng từ "
               f"{pct(sm['before']['fraud'] / (sm['before']['fraud'] + sm['before']['legit']))} lên "
               f"{pct(sm['after']['fraud'] / (sm['after']['fraud'] + sm['after']['legit']))}; số giao dịch hợp lệ giữ "
               f"nguyên {n(sm['after']['legit'])}. Thời gian thực hiện {fl(sm['seconds'], 0)} giây. Hình 3.10(b–c) cho "
               "thấy mẫu tổng hợp nằm trong vùng của các mẫu gian lận gốc, không lấn sang vùng tập trung của giao dịch "
               "hợp lệ — đúng bản chất nội suy giữa các láng giềng cùng lớp. Tập xác thực và kiểm thử không bị thay đổi.")
