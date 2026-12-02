"""Chương 4: Thiết kế hệ thống và xây dựng mô hình."""
from __future__ import annotations

from .common import FIG_DIR, MODEL_NAMES
from .docx_helpers import Report
from .report_fmt import fl, n, pct, sec

TUNE_LABEL = {"gốc": "Cấu hình gốc", "leaf1": "min_samples_leaf = 1", "leaf5": "min_samples_leaf = 5",
              "mf03": "max_features = 0,3", "d4": "max_depth = 4", "d8": "max_depth = 8",
              "lr01": "learning_rate = 0,1", "b4": "Mã ẩn 4 chiều", "b16": "Mã ẩn 16 chiều",
              "h128": "Lớp ẩn 128–64"}


def variant_name(key: str) -> str:
    base, _, cfg = key.partition("__")
    tech = {"rf_none": "không xử lý", "rf_cw": "class weights", "rf_smote": "SMOTE-NC", "xgb_none": "không xử lý",
            "xgb_cw": "class weights", "xgb_smote": "SMOTE-NC", "ae": "học trên lớp hợp lệ"}[base]
    return tech + (f", {TUNE_LABEL[cfg]}" if cfg else "")


def chapter4(R: Report, D: dict) -> None:
    tr, env, ev, sysm = D["train"], D["env"], D["eval"], D["system"]
    cfg = tr["config"]
    sel = tr["selected"]
    sel0 = tr.get("selected_before_tuning", sel)
    tun = {row["key"]: row for row in tr.get("tuning", [])}
    R.chapter_heading("Thiết kế hệ thống và xây dựng mô hình")

    # ---------------------------------------------------------------- 4.1
    R.h2("4.1. Quy trình tổng thể")
    R.figure("fig_4_1_pipeline.png", "Sơ đồ tổng thể quy trình xây dựng hệ thống phát hiện giao dịch gian lận.",
             key="pipeline")
    R.para("Quy trình (Hình 4.1) gồm ba tầng. **Tầng dữ liệu** đọc hai tệp CSV, kiểm tra chất lượng, loại bỏ cột định "
           "danh, trích xuất 30 đặc trưng hành vi theo thẻ và chia tập theo thời gian. **Tầng mô hình** huấn luyện ba họ "
           "mô hình với các biến thể xử lý mất cân bằng; mọi lựa chọn (biến thể, siêu tham số, số cây, ngưỡng) chỉ dựa "
           "trên tập xác thực. **Tầng đánh giá và triển khai** đánh giá một lần trên tập kiểm thử, sau đó tích hợp mô "
           "hình vào API chấm điểm trực tuyến. Toàn bộ quy trình được tự động hóa trong gói `backend/experiments` và chạy "
           "lại bằng một lệnh `python -m experiments.run_all` (hướng dẫn trong tệp `report/README.md`).")

    # ---------------------------------------------------------------- 4.2
    R.h2("4.2. Môi trường thực nghiệm")
    libs = env["libraries"]
    R.table(["Thành phần", "Cấu hình / phiên bản"], [
        ["Bộ xử lý (CPU)", f"{env['cpu']} ({env['logical_threads']} luồng logic), không dùng GPU"],
        ["Bộ nhớ RAM", f"{env['ram_gb']} GB"],
        ["Hệ điều hành", env["os"]],
        ["Ngôn ngữ", f"Python {env['python']}"],
        ["Xử lý dữ liệu", f"pandas {libs['pandas']}, NumPy {libs['numpy']}"],
        ["Học máy", f"scikit-learn {libs['scikit-learn']} (Random Forest, đánh giá), XGBoost {libs['xgboost']}, "
                    f"imbalanced-learn {libs['imbalanced-learn']} (SMOTE-NC)"],
        ["Học sâu", f"PyTorch {libs['torch']} (Autoencoder, chạy trên CPU)"],
        ["Trực quan hóa", f"Matplotlib {libs['matplotlib']}, Seaborn {libs['seaborn']}"],
        ["Ứng dụng", f"FastAPI {libs['fastapi']}, SQLite, React + TypeScript (Vite)"],
        ["Tái lập", f"random_state = {42} cho mọi thành phần ngẫu nhiên (bootstrap, SMOTE, mô hình, PyTorch)"],
    ], "Môi trường và công cụ thực nghiệm", [4.0, 12.0], key="env")

    # ---------------------------------------------------------------- 4.3 Random Forest
    rf = cfg["rf"]
    R.h2("4.3. Mô hình Random Forest")
    R.h3("4.3.1. Lý do lựa chọn")
    R.para("Random Forest là mô hình cơ sở mạnh cho dữ liệu dạng bảng: nắm bắt được quan hệ phi tuyến và tương tác giữa "
           "các đặc trưng (ví dụ số tiền lớn kết hợp giờ đêm) mà EDA đã chỉ ra; không cần chuẩn hóa, ít nhạy với ngoại "
           "lai và đa cộng tuyến; ít siêu tham số nhạy cảm; huấn luyện song song được. Đây cũng là đối trọng tốt với "
           "XGBoost để so sánh hai chiến lược tổ hợp cây: bagging (giảm phương sai) và boosting (giảm độ chệch).")
    R.h3("4.3.2. Cấu hình huấn luyện")
    R.table(["Tham số", "Giá trị", "Lý do"], [
        ["n_estimators", str(rf["n_estimators"]), "Đủ để trung bình hóa ổn định; tăng thêm chỉ cải thiện rất ít"],
        ["max_features", str(rf["max_features"]), "√30 ≈ 5 đặc trưng mỗi nút, giảm tương quan giữa các cây"],
        ["min_samples_leaf", str(rf["min_samples_leaf"]), "Hạn chế lá quá nhỏ, giảm quá khớp vào vài mẫu gian lận"],
        ["max_samples", fl(rf["max_samples"], 2), "Mỗi cây học trên 25% dữ liệu bootstrap: nhanh hơn ~4 lần và tăng "
                                                  "đa dạng giữa các cây"],
        ["max_depth", "Không giới hạn", "Kiểm soát độ phức tạp bằng min_samples_leaf"],
        ["class_weight", "None / balanced_subsample", "Biến thể không xử lý / class weights (tính lại trên từng mẫu "
                                                       "bootstrap)"],
        ["Dữ liệu SMOTE-NC", f"tỷ lệ {fl(cfg['smote']['ratio'], 2)}, k = {cfg['smote']['k_neighbors']}",
         "Biến thể SMOTE (mục 3.11)"],
        ["random_state, n_jobs", "42, −1", "Tái lập kết quả; dùng toàn bộ luồng CPU"],
    ], "Cấu hình Random Forest", [3.6, 3.6, 8.8], font_size=10.5, key="rf_cfg")
    R.h3("4.3.3. Quy trình huấn luyện và tối ưu")
    R.para("Ba biến thể (không xử lý, class weights, SMOTE-NC) được huấn luyện trên cùng tập huấn luyện và chấm điểm trên "
           f"tập xác thực. Biến thể có PR-AUC xác thực cao nhất là **{variant_name(sel0['rf'])}**. Sau đó, một lưới nhỏ "
           "các siêu tham số quan trọng nhất (min_samples_leaf ∈ {1, 2, 5}, max_features ∈ {√p, 0,3}) được thử trên biến "
           f"thể này; cấu hình cuối cùng được chọn là **{variant_name(sel['rf'])}** (Bảng 4.5). Random Forest không có cơ "
           "chế early stopping; ngưỡng quyết định được chọn trên tập xác thực (mục 4.6).")
    R.h3("4.3.4. Ưu điểm, nhược điểm và khả năng ứng dụng")
    R.bullets([
        "**Ưu điểm:** ổn định, ít cần tinh chỉnh; chống quá khớp tốt nhờ bagging; cho độ quan trọng đặc trưng; xử lý "
        "trực tiếp dữ liệu chưa chuẩn hóa.",
        "**Nhược điểm:** mô hình lớn (hàng trăm cây sâu) nên tốn bộ nhớ, dự đoán chậm hơn XGBoost; xác suất đầu ra "
        "thường bị “nén” về hai đầu và không hiệu chỉnh tốt khi dữ liệu mất cân bằng, nên cần chọn ngưỡng riêng.",
        "**Ứng dụng:** phù hợp làm mô hình cơ sở hoặc mô hình dự phòng trong hệ thống chấm điểm; có thể chạy theo lô "
        "(batch) cho việc rà soát giao dịch hằng ngày.",
    ])

    # ---------------------------------------------------------------- 4.4 XGBoost
    xg = cfg["xgb"]
    ex = tr["extra"]
    R.h2("4.4. Mô hình XGBoost")
    R.h3("4.4.1. Lý do lựa chọn")
    R.para("XGBoost là thuật toán hàng đầu cho dữ liệu dạng bảng nhờ boosting bậc hai có điều chuẩn; hỗ trợ trực tiếp "
           "trọng số lớp qua `scale_pos_weight`; có early stopping theo tập xác thực để tự chọn số cây; thuật toán "
           "histogram giúp huấn luyện nhanh trên hơn một triệu dòng chỉ bằng CPU; mô hình nhỏ gọn, dự đoán nhanh — phù "
           "hợp yêu cầu chấm điểm trực tuyến. Ngoài ra TreeSHAP cho phép giải thích chính xác từng dự đoán.")
    R.h3("4.4.2. Cấu hình huấn luyện")
    R.table(["Tham số", "Giá trị", "Lý do"], [
        ["n_estimators (tối đa)", str(xg["n_estimators"]), "Giới hạn trên; số cây thực tế do early stopping quyết định"],
        ["learning_rate (η)", fl(xg["learning_rate"], 2), "Học co nhỏ, cần nhiều cây hơn nhưng tổng quát hóa tốt hơn"],
        ["max_depth", str(xg["max_depth"]), "Đủ biểu diễn tương tác bậc cao giữa đặc trưng"],
        ["subsample / colsample_bytree", f"{fl(xg['subsample'], 1)} / {fl(xg['colsample_bytree'], 1)}",
         "Lấy mẫu con theo dòng/cột, giảm phương sai"],
        ["tree_method", xg["tree_method"], "Tìm điểm chia bằng histogram, nhanh trên dữ liệu lớn"],
        ["eval_metric", xg["eval_metric"], "Theo dõi PR-AUC trên tập xác thực — độ đo phù hợp dữ liệu mất cân bằng"],
        ["early_stopping_rounds", str(xg["early_stopping_rounds"]), "Dừng nếu PR-AUC xác thực không tăng sau 50 cây"],
        ["scale_pos_weight", f"1 / {fl(cfg['xgb_scale_pos_weight'], 1)}",
         "Biến thể không xử lý / class weights (= số hợp lệ ÷ số gian lận trên tập huấn luyện)"],
    ], "Cấu hình XGBoost", [4.4, 3.0, 8.6], font_size=10.5, key="xgb_cfg")
    R.h3("4.4.3. Quy trình huấn luyện và tối ưu")
    xgb_trees = ", ".join(f"{variant_name(k)}: {ex[k]['n_trees']} cây" for k in ("xgb_none", "xgb_cw", "xgb_smote"))
    R.para("Ba biến thể được huấn luyện với early stopping trên tập xác thực; số cây thực tế lần lượt là "
           f"{xgb_trees}. Biến thể có PR-AUC xác thực cao nhất là **{variant_name(sel0['xgb'])}**. Lưới siêu tham số được "
           "thử tiếp trên biến thể này gồm độ sâu cây (4, 6, 8) và tốc độ học (0,05; 0,1); cấu hình cuối cùng là "
           f"**{variant_name(sel['xgb'])}**"
           + (f" với {ex[sel['xgb']]['n_trees']} cây" if sel["xgb"] in ex else "") + ".")
    R.h3("4.4.4. Ưu điểm, nhược điểm và khả năng ứng dụng")
    R.bullets([
        "**Ưu điểm:** độ chính xác cao trên dữ liệu bảng; có điều chuẩn và early stopping; mô hình gọn, dự đoán nhanh; "
        "hỗ trợ trọng số lớp và giải thích bằng SHAP.",
        "**Nhược điểm:** nhiều siêu tham số; huấn luyện tuần tự theo cây nên khó song song hóa bằng Random Forest; vẫn "
        "chỉ học được các kiểu gian lận có trong dữ liệu có nhãn.",
        "**Ứng dụng:** phù hợp làm mô hình chấm điểm chính trong hệ thống trực tuyến (đã được tích hợp trong hệ thống "
        "của đồ án, mục 4.7).",
    ])

    # ---------------------------------------------------------------- 4.5 Autoencoder
    ae = cfg["ae"]
    ae_sel = ex.get(sel["ae"], ex["ae"])
    R.h2("4.5. Mô hình Autoencoder")
    R.h3("4.5.1. Lý do lựa chọn")
    R.para("Autoencoder đại diện cho hướng **phát hiện bất thường bán giám sát**: chỉ cần dữ liệu giao dịch hợp lệ (vốn "
           "rất dồi dào), không cần nhãn gian lận và về nguyên tắc có thể phát hiện các kiểu gian lận chưa từng xuất "
           "hiện. Việc so sánh Autoencoder với hai mô hình có giám sát trên cùng điều kiện giúp trả lời câu hỏi: thông "
           "tin nhãn đóng góp bao nhiêu vào khả năng phát hiện gian lận.")
    R.h3("4.5.2. Kiến trúc và tiền xử lý")
    R.figure("fig_4_2_autoencoder_architecture.png", "Kiến trúc Autoencoder đối xứng sử dụng trong thực nghiệm (cấu hình "
             "gốc).", key="ae_arch")
    R.para(f"Đầu vào gồm {ae_sel['n_inputs']} đặc trưng (bỏ `amt` vì đã có `log_amt`). Mỗi đặc trưng lệch phải được biến "
           "đổi log1p, cắt ngưỡng theo phân vị 0,1%–99,9% và chuẩn hóa StandardScaler; các tham số này fit trên "
           f"{n(ae_sel['train_rows_legit'])} giao dịch hợp lệ của tập huấn luyện. Kiến trúc gốc là mạng đối xứng "
           f"{ae_sel['n_inputs']}–64–32–8–32–64–{ae_sel['n_inputs']} với hàm kích hoạt ReLU, lớp mã ẩn 8 chiều tuyến tính "
           f"và lớp đầu ra tuyến tính (Hình 4.2), tổng cộng {n(ex['ae']['n_params'])} tham số.")
    R.table(["Tham số", "Giá trị", "Ghi chú"], [
        ["Dữ liệu huấn luyện", "Chỉ giao dịch hợp lệ (tập huấn luyện)", "Không cần tái lấy mẫu"],
        ["Kiến trúc gốc", f"{ae_sel['n_inputs']}–64–32–8–32–64–{ae_sel['n_inputs']}", "ReLU ở các lớp ẩn"],
        ["Hàm mất mát", "MSE", "Sai số tái tạo"],
        ["Bộ tối ưu", f"Adam, lr = {ae['lr']:g}, weight_decay = {ae['weight_decay']:g}", "Điều chuẩn L2 nhẹ"],
        ["Kích thước batch", str(ae["batch_size"]), "Tận dụng vector hóa trên CPU"],
        ["Số epoch tối đa / patience", f"{ae['max_epochs']} / {ae['patience']}",
         "Early stopping theo MSE của giao dịch hợp lệ tập xác thực"],
        ["Điều chỉnh tốc độ học", "ReduceLROnPlateau (×0,5, patience 2)", "Giảm lr khi loss xác thực chững lại"],
        ["Điểm bất thường", "MSE tái tạo của từng giao dịch", f"Công thức {R.eq_labels.get('ae_mse', '2.11')}"],
    ], "Cấu hình Autoencoder", [4.2, 6.0, 5.8], font_size=10.5, key="ae_cfg")
    R.h3("4.5.3. Quy trình huấn luyện và tối ưu")
    R.para("Mạng được huấn luyện theo mini-batch, xáo trộn dữ liệu mỗi epoch. Tiêu chí dừng sớm **chỉ dùng giao dịch "
           "hợp lệ** của tập xác thực (không dùng nhãn gian lận) để giữ đúng tinh thần bán giám sát; trọng số của epoch "
           "có loss xác thực thấp nhất được khôi phục. PR-AUC trên tập xác thực được ghi lại mỗi epoch chỉ để theo dõi. "
           "Ba biến thể kiến trúc được thử thêm: mã ẩn 4 chiều, mã ẩn 16 chiều và lớp ẩn rộng 128–64; cấu hình cuối cùng "
           f"được chọn theo PR-AUC xác thực là **{variant_name(sel['ae'])}**, dừng ở epoch tốt nhất "
           f"{ae_sel['best_epoch']} sau {ae_sel['epochs_run']} epoch.")
    R.h3("4.5.4. Ưu điểm, nhược điểm và khả năng ứng dụng")
    R.bullets([
        "**Ưu điểm:** không cần nhãn gian lận; tận dụng lớp đa số; có khả năng phát hiện mẫu hành vi mới; điểm bất "
        "thường có thể kết hợp với mô hình có giám sát.",
        "**Nhược điểm:** “bất thường” không đồng nghĩa “gian lận” nên nhiều cảnh báo nhầm với giao dịch hợp lệ nhưng "
        "hiếm; nhạy với tiền xử lý và kiến trúc; không tận dụng được thông tin nhãn sẵn có.",
        "**Ứng dụng:** phù hợp làm lớp giám sát bổ sung (phát hiện hành vi lạ, cảnh báo mức “cần xem xét”) hoặc khi "
        "chưa có đủ dữ liệu gán nhãn — không phù hợp làm bộ phân loại chính khi đã có nhãn tốt.",
    ])

    # ---------------------------------------------------------------- 4.6 Chọn mô hình & ngưỡng
    R.h2("4.6. Chiến lược lựa chọn biến thể, siêu tham số và ngưỡng quyết định")
    R.para("Để so sánh công bằng và tránh rò rỉ, mọi lựa chọn được thực hiện trên tập xác thực theo trình tự:")
    R.numbered([
        "**Chọn kỹ thuật xử lý mất cân bằng:** với mỗi mô hình, chọn biến thể có PR-AUC xác thực cao nhất. PR-AUC được "
        "ưu tiên vì không phụ thuộc ngưỡng và phản ánh tốt hiệu năng trên lớp thiểu số.",
        "**Tối ưu siêu tham số:** thử một lưới nhỏ quanh cấu hình gốc của biến thể đã chọn, giữ cấu hình có PR-AUC xác "
        "thực cao nhất (Bảng 4.5).",
        "**Chọn ngưỡng quyết định τ:** quét toàn bộ ngưỡng trên đường cong Precision–Recall của tập xác thực, chọn τ làm "
        "**F1-Score lớn nhất**. Cách này áp dụng thống nhất cho cả xác suất (RF, XGBoost) lẫn sai số tái tạo "
        "(Autoencoder) — vốn không có ngưỡng mặc định 0,5.",
        "**Đánh giá:** áp dụng mô hình và ngưỡng đã cố định lên tập kiểm thử đúng một lần.",
    ])
    rows = []
    for fam in ("rf", "xgb", "ae"):
        for row in [x for x in tr.get("tuning", []) if x["family"] == fam]:
            rows.append([MODEL_NAMES[fam], variant_name(row["key"]) if row["config"] != "gốc"
                         else variant_name(row["key"]) + " (gốc)", fl(row["val_pr_auc"]), fl(row["val_roc_auc"]),
                         sec(row["train_s"]), "✔" if row["key"] == sel[fam] else ""])
    if rows:
        hl = {i for i, rr in enumerate(rows) if rr[-1]}
        R.table(["Mô hình", "Cấu hình", "PR-AUC (val)", "ROC-AUC (val)", "T. gian huấn luyện", "Chọn"], rows,
                "Kết quả tối ưu siêu tham số trên tập xác thực", [2.6, 5.6, 2.1, 2.1, 2.6, 1.0], font_size=9.5,
                align=["l", "l", "r", "r", "r", "c"], key="tuning", highlight_rows=hl)
        R.para("Bảng 4.5 cho thấy các mô hình cây khá ổn định trước thay đổi siêu tham số (chênh lệch PR-AUC giữa các cấu "
               "hình nhỏ), trong khi Autoencoder nhạy với kiến trúc hơn nhưng vẫn ở mức thấp hơn hẳn hai mô hình có giám "
               "sát. Ngoài ngưỡng tối ưu F1, Chương 5 còn đánh giá các mô hình theo **ngân sách cảnh báo** (chỉ cảnh báo "
               "k% giao dịch có điểm cao nhất) — tiêu chí gần với vận hành thực tế. Lưu ý: thời gian huấn luyện trong "
               "Bảng 4.5 chỉ mang tính tham khảo, vì một số cấu hình Random Forest được huấn luyện khi máy đồng thời chạy "
               "tác vụ khác; việc lựa chọn chỉ dựa trên PR-AUC xác thực.")

    # ---------------------------------------------------------------- 4.7 Hệ thống
    R.h2("4.7. Thiết kế hệ thống phát hiện gian lận trực tuyến")
    R.h3("4.7.1. Kiến trúc")
    R.figure("fig_4_3_system_architecture.png", "Kiến trúc hệ thống chấm điểm giao dịch trực tuyến.", key="arch")
    R.para("Hệ thống (Hình 4.3) gồm ba thành phần. (1) **Giao diện web** React + TypeScript cho nhân viên chống gian lận: "
           "chấm điểm giao dịch, xem hàng đợi cảnh báo và báo cáo mô hình. (2) **API FastAPI**: kiểm tra dữ liệu đầu vào "
           "bằng Pydantic (ví dụ vĩ độ phải thuộc [−90; 90], số tiền > 0), lấy lịch sử của thẻ từ SQLite, tính đặc trưng "
           "bằng **đúng hàm `build_features` dùng khi huấn luyện** rồi chấm điểm. Việc dùng chung một hàm loại bỏ sai lệch "
           "giữa đặc trưng offline và online (training–serving skew); kiểm thử tự động xác nhận điểm chấm qua API trùng "
           "với điểm tính hàng loạt. (3) **Kho dữ liệu**: SQLite lưu lịch sử giao dịch và thông tin thẻ; tệp "
           "`model_bundle.joblib` chứa mô hình, bộ tiền xử lý và các ngưỡng.")
    R.h3("4.7.2. Giao diện lập trình (API)")
    R.table(["Phương thức", "Endpoint", "Chức năng"], [
        ["GET", "/api/health", "Kiểm tra trạng thái dịch vụ"],
        ["GET", "/api/model", "Báo cáo mô hình, ngưỡng và kết quả đánh giá"],
        ["GET", "/api/categories", "Danh sách loại dịch vụ hợp lệ"],
        ["POST", "/api/score", "Chấm điểm một giao dịch (tùy chọn lưu vào lịch sử)"],
        ["GET", "/api/cards/{cc_num}", "Thông tin và lịch sử gần nhất của thẻ"],
        ["GET", "/api/transactions/{trans_num}", "Chi tiết một giao dịch"],
        ["GET", "/api/alerts", "Danh sách cảnh báo, lọc theo mức rủi ro, phân trang"],
        ["GET", "/api/samples", "Lấy giao dịch mẫu (gian lận/hợp lệ) từ tập kiểm thử"],
    ], "Các endpoint của API", [2.4, 5.6, 8.0], font_size=10.5, key="api")
    R.h3("4.7.3. Phân mức rủi ro và giải thích cảnh báo")
    if sysm:
        s = sysm["system"]
        R.para("Thay vì chỉ trả về nhãn nhị phân, hệ thống phân ba mức rủi ro để phù hợp quy trình vận hành có nguồn lực "
               "kiểm tra hạn chế:")
        R.table(["Mức", "Điều kiện", "Hành động gợi ý"], [
            ["High", f"Điểm XGBoost ≥ τ_high = {fl(s['t_high'], 4)} — ngưỡng của ngân sách cảnh báo "
                     f"{pct(s['alert_budget'], 1)} (ngân sách nhỏ nhất đạt Recall ≥ {pct(s['target_recall'], 0)} trên "
                     "tập xác thực)", "Tạm giữ giao dịch, liên hệ xác minh / khóa thẻ"],
            ["Medium", f"Không thuộc High và điểm bất thường Isolation Forest thuộc top {pct(s['medium_x'], 0)} so với "
                       "tập huấn luyện", "Đưa vào hàng đợi xem xét, không chặn"],
            ["Low", "Còn lại", "Cho qua"],
        ], "Quy tắc phân mức rủi ro của hệ thống triển khai", [2.0, 9.0, 5.0], font_size=10.5, key="risk")
        R.para("Với mỗi cảnh báo High, hệ thống trả về ba đặc trưng có đóng góp SHAP dương lớn nhất (ví dụ “tổng tiền 24h "
               "trước”, “giao dịch ban đêm”); với cảnh báo Medium là các đặc trưng lệch xa nhất so với phân bố huấn luyện. "
               "Nhờ vậy nhân viên có căn cứ để xác minh với khách hàng.")
    R.h3("4.7.4. Giao diện người dùng")
    if (FIG_DIR / "fig_4_4_ui_score.png").exists():
        R.para("Giao diện gồm ba trang tương ứng ba vai trò sử dụng. Trang **Chấm điểm giao dịch** (Hình 4.4) mô phỏng "
               "một giao dịch vừa đến cổng thanh toán: người dùng nạp giao dịch mẫu gian lận/hợp lệ từ tập kiểm thử (kèm "
               "nhãn thật để đối chiếu) hoặc tự nhập; hệ thống hiển thị mức rủi ro, điểm của XGBoost so với ngưỡng High, "
               "điểm bất thường, lý do cảnh báo, các đặc trưng chính và lịch sử gần nhất của thẻ. Trang **Cảnh báo** "
               "(Hình 4.5) là hàng đợi công việc của nhân viên chống gian lận, lọc theo mức rủi ro. Trang **Mô hình & "
               "đánh giá** (Hình 4.6) trình bày ngưỡng, ngân sách cảnh báo và kết quả đánh giá cho người quản lý. Khi "
               "nhập dữ liệu sai (Hình 4.7), giao diện kiểm tra ngay trên trình duyệt và hiển thị thông báo tiếng Việt cụ "
               "thể cho từng ô; nếu dữ liệu sai vẫn đến được API, lỗi 422 của backend cũng được dịch sang câu dễ hiểu.")
    for fname, cap, key in [
        ("fig_4_4_ui_score.png", "Giao diện chấm điểm giao dịch: nhập thông tin giao dịch, kết quả mức rủi ro, điểm "
                                 "của hai mô hình, lý do và lịch sử gần nhất của thẻ.", "ui_score"),
        ("fig_4_5_ui_alerts.png", "Giao diện hàng đợi cảnh báo, lọc theo mức rủi ro.", "ui_alerts"),
        ("fig_4_6_ui_model.png", "Giao diện báo cáo mô hình và kết quả đánh giá.", "ui_model"),
        ("fig_4_7_ui_validation.png", "Kiểm tra dữ liệu đầu vào: thông báo lỗi dễ hiểu khi nhập vĩ độ ngoài khoảng "
                                      "[−90; 90].", "ui_valid"),
    ]:
        if (FIG_DIR / fname).exists():
            R.figure(fname, cap + " (Ảnh chụp màn hình hệ thống đang chạy.)", key=key, width_cm=15.5)
