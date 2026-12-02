"""Phần đầu báo cáo, Chương 1 (Tổng quan) và Chương 2 (Cơ sở lý thuyết)."""
from __future__ import annotations

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

from .common import MODEL_NAMES
from .docx_helpers import (Report, d, f, func, hat, nary, r, rad, sub, subsup, sup, t)
from .report_fmt import fl, n, pct

ABBREVIATIONS = [
    ("AE", "Autoencoder", "Mạng nơ-ron tự mã hóa"),
    ("ADASYN", "Adaptive Synthetic Sampling", "Kỹ thuật sinh mẫu tổng hợp thích nghi"),
    ("API", "Application Programming Interface", "Giao diện lập trình ứng dụng"),
    ("AP", "Average Precision", "Độ chính xác trung bình (ước lượng PR-AUC)"),
    ("AUC", "Area Under the Curve", "Diện tích dưới đường cong"),
    ("CI", "Confidence Interval", "Khoảng tin cậy"),
    ("CNP", "Card-Not-Present", "Giao dịch không xuất trình thẻ vật lý"),
    ("CPU", "Central Processing Unit", "Bộ xử lý trung tâm"),
    ("EDA", "Exploratory Data Analysis", "Phân tích khám phá dữ liệu"),
    ("FN", "False Negative", "Âm tính giả (gian lận bị bỏ sót)"),
    ("FP", "False Positive", "Dương tính giả (cảnh báo nhầm)"),
    ("FPR", "False Positive Rate", "Tỷ lệ dương tính giả"),
    ("IF", "Isolation Forest", "Rừng cô lập"),
    ("IQR", "Interquartile Range", "Khoảng tứ phân vị"),
    ("k-NN", "k-Nearest Neighbors", "k láng giềng gần nhất"),
    ("MCC", "Matthews Correlation Coefficient", "Hệ số tương quan Matthews"),
    ("ML", "Machine Learning", "Học máy"),
    ("MSE", "Mean Squared Error", "Sai số bình phương trung bình"),
    ("PCA", "Principal Component Analysis", "Phân tích thành phần chính"),
    ("PII", "Personally Identifiable Information", "Thông tin định danh cá nhân"),
    ("PR", "Precision–Recall", "Độ chính xác – Độ phủ"),
    ("ReLU", "Rectified Linear Unit", "Hàm kích hoạt tuyến tính chỉnh lưu"),
    ("RF", "Random Forest", "Rừng ngẫu nhiên"),
    ("ROC", "Receiver Operating Characteristic", "Đường cong đặc tính hoạt động"),
    ("SHAP", "SHapley Additive exPlanations", "Giải thích dựa trên giá trị Shapley"),
    ("SMOTE", "Synthetic Minority Over-sampling Technique", "Kỹ thuật sinh mẫu tổng hợp cho lớp thiểu số"),
    ("SMOTE-NC", "SMOTE for Nominal and Continuous", "SMOTE cho dữ liệu hỗn hợp định danh – liên tục"),
    ("TN", "True Negative", "Âm tính thật"),
    ("TP", "True Positive", "Dương tính thật (gian lận bị phát hiện)"),
    ("TPR", "True Positive Rate", "Tỷ lệ dương tính thật (= Recall)"),
    ("XGBoost", "eXtreme Gradient Boosting", "Thuật toán tăng cường gradient mở rộng"),
]


# ===================================================================== bìa & phần đầu
def cover(R: Report, meta: dict) -> None:
    doc = R.doc

    def line(text, size=13, bold=False, space_after=4, italic=False):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.15
        run = p.add_run(text)
        run.bold = bold
        run.italic = italic
        run.font.size = Pt(size)
        return p

    line("ĐẠI HỌC QUỐC GIA THÀNH PHỐ HỒ CHÍ MINH", 14, True, 0)
    line(meta["school"], 14, True, 2)
    line("KHOA " + meta["faculty"], 13, True, 2) if meta.get("faculty") else None
    line("─────── ✦ ───────", 12, False, 60)
    line("BÁO CÁO ĐỒ ÁN MÔN HỌC", 18, True, 6)
    line("TRÍ TUỆ NHÂN TẠO", 18, True, 50)
    line("ĐỀ TÀI SỐ 7", 14, True, 8)
    line("HỆ THỐNG PHÁT HIỆN GIAO DỊCH TÀI CHÍNH", 19, True, 2)
    line("BẤT THƯỜNG VÀ NGHI VẤN GIAN LẬN", 19, True, 8)
    line("(Financial Fraud Detection)", 15, False, 70, italic=True)
    for label, value in [("Giảng viên hướng dẫn", meta["advisor"]), ("Sinh viên thực hiện", meta["student"]),
                         ("Mã số sinh viên", meta["student_id"]), ("Lớp", meta["class"])]:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(3.2)
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(8.2))
        a = p.add_run(f"{label}:\t")
        a.bold = True
        a.font.size = Pt(14)
        b = p.add_run(value)
        b.font.size = Pt(14)
    for _ in range(4):
        doc.add_paragraph()
    line(meta["place_date"], 13, True, 0, italic=False)


def comments_page(R: Report) -> None:
    R.unnumbered_heading("Nhận xét của giảng viên", toc=False)
    from docx.enum.text import WD_TAB_ALIGNMENT, WD_TAB_LEADER
    for _ in range(18):
        p = R.doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(15.9), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        p.add_run("\t")
    p = R.doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p.add_run("TP. Hồ Chí Minh, ngày ..... tháng ..... năm 20....").italic = True
    p = R.doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p.add_run("Giảng viên chấm (ký và ghi rõ họ tên)          ").bold = True


def acknowledgement(R: Report) -> None:
    R.unnumbered_heading("Lời cảm ơn", toc=True)
    R.para("Em xin chân thành cảm ơn giảng viên phụ trách môn Trí tuệ nhân tạo đã tận tình giảng dạy, định hướng "
           "và góp ý trong suốt quá trình học tập và thực hiện đồ án. Những kiến thức nền tảng về học máy, đánh giá "
           "mô hình và phương pháp thực nghiệm được trang bị trong môn học là cơ sở quan trọng để em hoàn thành đề tài "
           "“Hệ thống phát hiện giao dịch tài chính bất thường và nghi vấn gian lận”.")
    R.para("Trong quá trình thực hiện, dù đã cố gắng kiểm chứng mọi kết quả bằng thực nghiệm có thể chạy lại, báo cáo "
           "khó tránh khỏi thiếu sót. Em rất mong nhận được nhận xét, góp ý của Thầy/Cô để đồ án được hoàn thiện hơn.")
    p = R.para("Em xin chân thành cảm ơn!", indent=False, align=WD_ALIGN_PARAGRAPH.RIGHT, italic=True)


def toc_pages(R: Report) -> None:
    R.unnumbered_heading("Mục lục", toc=False)
    R.field(r'TOC \o "1-3" \h \z \u')
    R.unnumbered_heading("Danh mục hình ảnh", toc=True)
    R.field(r'TOC \h \z \t "FigCaption,1"')
    R.unnumbered_heading("Danh mục bảng biểu", toc=True)
    R.field(r'TOC \h \z \t "TabCaption,1"')
    R.para("*Ghi chú: các hình và bảng số liệu trong báo cáo được trích xuất trực tiếp từ kết quả chạy chương trình "
           "(thư mục report/figures và report/results); sơ đồ khối do tác giả thiết kế; ảnh giao diện được chụp từ hệ "
           "thống đang chạy.*", indent=False)


def abbreviations(R: Report) -> None:
    R.unnumbered_heading("Danh mục từ viết tắt", toc=True)
    rows = [[a, b, c] for a, b, c in ABBREVIATIONS]
    # bảng không đánh số (danh mục)
    from .docx_helpers import TEXT_WIDTH_CM  # noqa
    tbl = R.doc.add_table(rows=1 + len(rows), cols=3)
    tbl.style = R.doc.styles["Table Grid"]
    widths = [2.6, 6.4, 7.0]
    for ri, vals in enumerate([["Viết tắt", "Tiếng Anh", "Ý nghĩa tiếng Việt"]] + rows):
        for ci, v in enumerate(vals):
            cell = tbl.rows[ri].cells[ci]
            cell.width = Cm(widths[ci])
            p = cell.paragraphs[0]
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.1
            run = p.add_run(v)
            run.font.size = Pt(11.5)
            run.bold = ri == 0 or ci == 0


# ===================================================================== CHƯƠNG 1
def chapter1(R: Report, D: dict) -> None:
    info, ev = D["info"], D["eval"]
    best, worst = ev["best"], ev["worst"]
    mb, mw = ev["test"][best], ev["test"][worst]
    R.chapter_heading("Tổng quan đề tài")

    R.h2("1.1. Bối cảnh và lý do chọn đề tài")
    R.para("Thanh toán bằng thẻ và các hình thức thanh toán điện tử ngày càng phổ biến, kéo theo số lượng giao dịch cần "
           "xử lý mỗi ngày rất lớn. Song song với đó, gian lận thẻ — sử dụng trái phép thông tin thẻ để mua hàng, rút "
           "tiền hoặc thử thẻ — gây thiệt hại trực tiếp cho tổ chức phát hành thẻ, đơn vị chấp nhận thẻ (merchant) và "
           "làm suy giảm niềm tin của chủ thẻ. Đặc biệt với giao dịch không xuất trình thẻ (Card-Not-Present – CNP) "
           "như mua sắm trực tuyến, kẻ gian chỉ cần có thông tin thẻ là có thể thực hiện giao dịch.")
    R.para("Cách tiếp cận truyền thống dựa trên tập luật do chuyên gia xây dựng (ví dụ: “chặn giao dịch trên X USD lúc "
           "nửa đêm”) dễ triển khai nhưng khó bao quát các mẫu gian lận phức tạp, cần cập nhật thủ công và thường tạo "
           "ra nhiều cảnh báo nhầm. Học máy (Machine Learning – ML) cho phép học tự động các mẫu hành vi từ dữ liệu "
           "lịch sử, kết hợp đồng thời nhiều tín hiệu (số tiền, tần suất, thời điểm, loại dịch vụ, vị trí) và xếp "
           "hạng mức độ rủi ro của từng giao dịch trong thời gian ngắn [13], [15], [27].")
    R.para("Tuy nhiên, bài toán phát hiện gian lận có những đặc thù khiến việc áp dụng học máy không đơn giản: (i) dữ "
           "liệu **mất cân bằng cực độ** — giao dịch gian lận thường chỉ chiếm dưới 1%; (ii) **chi phí sai lầm bất đối "
           "xứng** — bỏ sót gian lận gây mất tiền, còn cảnh báo nhầm gây phiền hà cho khách hàng và tốn nguồn lực kiểm "
           "tra; (iii) hành vi gian lận **thay đổi theo thời gian**, nên đánh giá phải mô phỏng đúng điều kiện triển "
           "khai thực tế và tránh rò rỉ dữ liệu; (iv) quyết định cần **giải thích được** cho nhân viên vận hành. Những "
           "đặc thù này làm cho đề tài vừa có ý nghĩa thực tiễn, vừa là bài toán điển hình để vận dụng kiến thức Trí "
           "tuệ nhân tạo về học có giám sát, học không giám sát, xử lý mất cân bằng và đánh giá mô hình.")

    R.h2("1.2. Phát biểu bài toán")
    R.para("Xét một thẻ *c* với lịch sử giao dịch đã biết. Tại thời điểm *t*, thẻ phát sinh giao dịch mới *x* gồm số "
           "tiền, loại dịch vụ, thời điểm và vị trí merchant. Gọi " "*H*(c, t) là tập các giao dịch của thẻ *c* xảy ra "
           "**trước** thời điểm *t*. Bài toán đặt ra là xác định nhãn *y* ∈ {0, 1}, trong đó *y* = 1 nếu giao dịch là "
           "gian lận và *y* = 0 nếu hợp lệ. Mô hình học một hàm điểm rủi ro *s* = *f*(*x*, *H*(c, t)) và đưa ra quyết "
           "định bằng một ngưỡng τ:")
    R.equation(hat(r("y")) + r("=") + r("𝕀") + d(r("s") + r("≥") + r("τ"), "[", "]") + r(",") + t("   ") +
               r("s") + r("=") + r("f") + d(r("x") + r(",") + r("H") + d(r("c") + r(",") + r("t"))))
    R.para("Như vậy đây là bài toán **phân loại nhị phân** giữa giao dịch hợp lệ và giao dịch bất thường/nghi vấn gian "
           "lận. Đầu vào là thông tin giao dịch cùng lịch sử của thẻ; đầu ra là điểm rủi ro, nhãn dự đoán và — trong hệ "
           "thống triển khai — mức rủi ro (High/Medium/Low) kèm lý do giải thích.")

    R.h2("1.3. Mục tiêu đề tài")
    R.bullets([
        "Phân tích, trực quan hóa và tiền xử lý một bộ dữ liệu giao dịch thẻ công khai quy mô lớn "
        f"({n(info['n_rows'])} giao dịch); trích xuất các đặc trưng tài chính theo hành vi của từng thẻ.",
        "Xây dựng và thực nghiệm ba mô hình **Random Forest**, **XGBoost** và **Autoencoder**; áp dụng và so sánh các "
        "kỹ thuật xử lý mất cân bằng (Class Weights, SMOTE) phù hợp với đặc điểm từng mô hình.",
        "Đánh giá khách quan trên cùng một tập kiểm thử bằng Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix "
        "(bổ sung PR-AUC, MCC, khoảng tin cậy bootstrap, thời gian huấn luyện/dự đoán); xác định mô hình tốt nhất, "
        "thấp nhất và phân tích nguyên nhân.",
        "Đề xuất mô hình phù hợp và tích hợp vào một hệ thống chấm điểm trực tuyến hoàn chỉnh (FastAPI + giao diện web) "
        "có phân mức rủi ro và giải thích lý do cảnh báo.",
    ])

    R.h2("1.4. Phạm vi và giới hạn")
    R.bullets([
        "**Dữ liệu:** bộ dữ liệu tổng hợp Sparkov (Kaggle “Credit Card Transactions Fraud Detection Dataset”) [16], "
        "[17], giai đoạn 01/2019–12/2020. Dữ liệu được sinh bằng mô phỏng nên kết quả phản ánh khả năng học các mẫu "
        "gian lận *trong mô phỏng*, không thay thế được kiểm chứng trên dữ liệu ngân hàng thật.",
        "**Mức phân tích:** từng giao dịch, có sử dụng lịch sử giao dịch trước đó của cùng thẻ; không xét mạng lưới "
        "quan hệ giữa thẻ – merchant.",
        "**Mô hình:** ba mô hình theo yêu cầu đề tài (Random Forest, XGBoost, Autoencoder). Isolation Forest và SHAP "
        "chỉ được dùng như thành phần hỗ trợ trong hệ thống triển khai.",
        "**Đánh giá:** offline trên dữ liệu lịch sử, chia theo thời gian; chưa đánh giá trong môi trường vận hành thực "
        "với phản hồi của nhân viên.",
    ])

    R.h2("1.5. Phương pháp thực hiện")
    R.para("Đề tài được thực hiện theo quy trình khép kín, có thể chạy lại toàn bộ bằng mã nguồn đi kèm (sơ đồ tổng "
           "thể ở Hình 4.1):")
    R.numbered([
        "Thu thập dữ liệu, kiểm tra chất lượng (thiếu, trùng lặp, ngoại lai) và phân tích khám phá (EDA).",
        "Trích xuất đặc trưng hành vi theo thẻ, chỉ dùng thông tin trong quá khứ của mỗi giao dịch.",
        "Chia dữ liệu theo trục thời gian thành tập huấn luyện – xác thực – kiểm thử để tránh rò rỉ dữ liệu.",
        "Huấn luyện các biến thể mô hình (mô hình × kỹ thuật xử lý mất cân bằng); chọn biến thể và ngưỡng quyết định "
        "chỉ dựa trên tập xác thực.",
        "Đánh giá một lần trên tập kiểm thử, so sánh, phân tích đánh đổi Precision–Recall và phân tích lỗi.",
        "Tích hợp mô hình đề xuất vào hệ thống API và giao diện web; minh chứng dự đoán trên giao dịch cụ thể.",
    ])

    R.h2("1.6. Kết quả đạt được")
    R.para(f"Trên tập kiểm thử gồm {n(ev['test_size'])} giao dịch ({n(ev['test_fraud'])} gian lận), mô hình cho kết "
           f"quả tốt nhất là **{MODEL_NAMES[best]}** với F1-Score = {fl(mb['f1'])}, Precision = {fl(mb['precision'])}, "
           f"Recall = {fl(mb['recall'])}, ROC-AUC = {fl(mb['roc_auc'])} và PR-AUC = {fl(mb['pr_auc'])}. Mô hình có "
           f"kết quả thấp nhất là **{MODEL_NAMES[worst]}** (F1-Score = {fl(mw['f1'])}, PR-AUC = {fl(mw['pr_auc'])}). "
           "Mọi số liệu trong báo cáo đều được trích xuất trực tiếp từ các tệp kết quả do chương trình sinh ra "
           "(thư mục `report/results/`), kèm nhật ký thực thi `report/results/run_log.txt`.")

    R.h2("1.7. Bố cục báo cáo")
    R.bullets([
        "**Chương 1 – Tổng quan đề tài:** bối cảnh, bài toán, mục tiêu, phạm vi và phương pháp.",
        "**Chương 2 – Cơ sở lý thuyết:** gian lận thẻ, mất cân bằng dữ liệu, Random Forest, XGBoost, Autoencoder, "
        "chuẩn hóa dữ liệu, độ đo đánh giá và các nghiên cứu liên quan.",
        "**Chương 3 – Phân tích và tiền xử lý dữ liệu:** mô tả bộ dữ liệu, EDA, đặc trưng, ngoại lai, chuẩn hóa, chia "
        "tập và xử lý mất cân bằng.",
        "**Chương 4 – Thiết kế hệ thống và xây dựng mô hình:** quy trình, cấu hình từng mô hình, chiến lược chọn ngưỡng "
        "và kiến trúc hệ thống triển khai.",
        "**Chương 5 – Thực nghiệm, đánh giá và so sánh kết quả:** kết quả, so sánh, phân tích đánh đổi, minh chứng.",
        "**Chương 6 – Kết luận và hướng phát triển.**",
    ])

    R.h2("1.8. Đối chiếu yêu cầu đề tài với nội dung thực hiện")
    R.table(["Yêu cầu của đề tài", "Cách đáp ứng trong đồ án", "Mục"], [
        ["Bộ dữ liệu công khai, tối thiểu 500 mẫu", f"Sparkov (Kaggle), {n(info['n_rows'])} giao dịch", "3.1"],
        ["Đặc trưng: số tiền, tần suất theo khung giờ, khoảng cách địa lý, loại dịch vụ",
         "30 đặc trưng: số tiền và độ lệch theo thẻ; số giao dịch 1h/24h/7 ngày; giờ đêm; khoảng cách, tốc độ di chuyển; "
         "loại dịch vụ (one-hot)", "3.6"],
        ["Xử lý ngoại lai, chuẩn hóa (StandardScaler/MinMaxScaler)",
         "Phân tích ngoại lai IQR (giữ lại), cắt ngưỡng theo phân vị cho Autoencoder; log1p + StandardScaler", "3.8, 3.9"],
        ["Phân loại hợp lệ vs. bất thường", "Phân loại nhị phân, ngưỡng quyết định chọn trên tập xác thực", "4.6"],
        ["Ít nhất 2 thuật toán: RF, XGBoost hoặc Autoencoder", "Cả ba: Random Forest, XGBoost, Autoencoder", "4.3–4.5"],
        ["SMOTE, ADASYN hoặc class weights", "Class weights, SMOTE-NC (chỉ trên tập huấn luyện); so sánh với không xử lý",
         "3.11, 5.2"],
        ["Precision, Recall, F1, ROC-AUC; không dùng Accuracy đơn thuần",
         "Đủ 4 độ đo + Confusion Matrix, PR-AUC, MCC, CI 95%; Accuracy chỉ để tham khảo", "5.4"],
    ], "Đối chiếu yêu cầu đề tài với nội dung thực hiện", [5.0, 8.6, 2.4], font_size=10.5, align=["l", "l", "c"])


# ===================================================================== CHƯƠNG 2
def chapter2(R: Report, D: dict) -> None:
    ev = D["eval"]
    R.chapter_heading("Cơ sở lý thuyết")

    # ---------------------------------------------------------------- 2.1
    R.h2("2.1. Gian lận giao dịch thẻ và đặc thù của bài toán")
    R.h3("2.1.1. Các dạng gian lận thường gặp")
    R.bullets([
        "**Gian lận không xuất trình thẻ (CNP):** dùng thông tin thẻ bị đánh cắp để mua hàng trực tuyến.",
        "**Thẻ bị mất cắp, làm giả:** thực hiện giao dịch tại điểm bán (POS) bằng thẻ vật lý không thuộc chủ thẻ.",
        "**Chiếm quyền tài khoản (account takeover):** kẻ gian kiểm soát tài khoản và thực hiện giao dịch như chủ thẻ.",
        "**Thử thẻ (card testing):** thực hiện các giao dịch nhỏ để kiểm tra thẻ còn hoạt động trước khi tiêu số tiền lớn.",
    ])
    R.para("Điểm chung của các dạng trên là hành vi giao dịch **lệch khỏi thói quen của chính chủ thẻ**: số tiền lớn "
           "bất thường, nhiều giao dịch dồn dập trong thời gian ngắn, giao dịch vào khung giờ ít hoạt động hoặc tại loại "
           "dịch vụ lạ. Vì vậy, đặc trưng tốt cho bài toán thường là các đặc trưng **tổng hợp theo lịch sử thẻ** "
           "(transaction aggregation) thay vì chỉ thông tin của từng giao dịch riêng lẻ [13].")
    R.h3("2.1.2. Đặc thù về dữ liệu và đánh giá")
    R.bullets([
        "**Mất cân bằng lớp:** tỷ lệ gian lận rất thấp làm mô hình có xu hướng thiên về lớp đa số; Accuracy trở nên vô "
        "nghĩa (xem mục 2.8).",
        "**Chi phí bất đối xứng:** chi phí của một gian lận bị bỏ sót (FN) và một cảnh báo nhầm (FP) khác nhau, nên "
        "ngưỡng quyết định cần được chọn có chủ đích chứ không mặc định 0,5.",
        "**Tính thời gian:** đặc trưng và đánh giá phải tôn trọng trật tự thời gian; dùng thông tin “tương lai” khi huấn "
        "luyện là một dạng rò rỉ dữ liệu [22].",
        "**Khả năng giải thích:** nhân viên vận hành cần biết lý do để xác minh với khách hàng.",
    ])

    # ---------------------------------------------------------------- 2.2
    R.h2("2.2. Phân loại có giám sát và phát hiện bất thường")
    R.para("Có hai hướng tiếp cận chính. **Học có giám sát** sử dụng nhãn gian lận/hợp lệ để học trực tiếp ranh giới "
           "phân loại; Random Forest và XGBoost thuộc nhóm này. Ưu điểm là tận dụng được thông tin nhãn nên thường cho "
           "độ chính xác cao với các kiểu gian lận đã biết; nhược điểm là phụ thuộc vào chất lượng và số lượng nhãn. "
           "**Phát hiện bất thường** (bán giám sát/không giám sát) chỉ mô hình hóa hành vi bình thường rồi coi những gì "
           "lệch nhiều là bất thường; Autoencoder huấn luyện trên giao dịch hợp lệ và Isolation Forest thuộc nhóm này. "
           "Hướng này không cần nhãn gian lận và có tiềm năng phát hiện kiểu gian lận mới, nhưng “bất thường” không "
           "đồng nghĩa “gian lận” nên độ chính xác thường thấp hơn.")

    # ---------------------------------------------------------------- 2.3
    R.h2("2.3. Mất cân bằng dữ liệu và các kỹ thuật xử lý")
    R.para("Khi lớp thiểu số chỉ chiếm phần rất nhỏ, hàm mất mát trung bình bị chi phối bởi lớp đa số; mô hình có thể "
           "đạt mất mát thấp mà gần như không học được lớp thiểu số. Có hai nhóm kỹ thuật: can thiệp vào **dữ liệu** "
           "(tái lấy mẫu) và can thiệp vào **thuật toán** (trọng số lớp).")
    R.h3("2.3.1. SMOTE")
    R.para("SMOTE (Synthetic Minority Over-sampling Technique) [1] sinh mẫu thiểu số tổng hợp thay vì nhân bản mẫu có "
           "sẵn. Với mỗi mẫu thiểu số *x*ᵢ, chọn ngẫu nhiên một trong *k* láng giềng gần nhất cùng lớp, ký hiệu "
           "x̂ᵢ, rồi tạo mẫu mới trên đoạn thẳng nối hai điểm:")
    R.equation(sub(r("x"), t("new")) + r("=") + sub(r("x"), r("i")) + r("+") + r("λ") + r("·") +
               d(sub(hat(r("x")), r("i")) + r("−") + sub(r("x"), r("i"))) + r(",") + t("   ") + r("λ") + r("∼") +
               r("U") + d(r("0,1")))
    R.para("Do dựa trên khoảng cách k-NN, SMOTE nhạy với thang đo nên dữ liệu cần được chuẩn hóa trước. Với đặc trưng "
           "định danh (ví dụ loại dịch vụ), nội suy tuyến tính không có ý nghĩa; biến thể **SMOTE-NC** (Nominal and "
           "Continuous) nội suy các đặc trưng liên tục và gán cho đặc trưng định danh giá trị xuất hiện nhiều nhất trong "
           "các láng giềng [1].")
    R.h3("2.3.2. ADASYN")
    R.para("ADASYN [2] mở rộng SMOTE bằng cách sinh nhiều mẫu hơn cho các mẫu thiểu số “khó” — nằm gần ranh giới với "
           "lớp đa số. Với mẫu *x*ᵢ, gọi Δᵢ là số láng giềng thuộc lớp đa số trong *K* láng giềng; tỷ lệ khó và số mẫu "
           "cần sinh là:")
    R.equation(sub(r("r"), r("i")) + r("=") + f(sub(r("Δ"), r("i")), r("K")) + r(",") + t("   ") +
               sub(r("g"), r("i")) + r("=") + f(sub(r("r"), r("i")), nary(r("j"), "", sub(r("r"), r("j")))) + r("×") + r("G"))
    R.para("trong đó *G* là tổng số mẫu cần sinh. ADASYN tập trung vào vùng chồng lấn nên có thể khuếch đại nhiễu và "
           "không hỗ trợ trực tiếp đặc trưng định danh; đây là lý do đồ án chọn SMOTE-NC (mục 3.11).")
    R.h3("2.3.3. Trọng số lớp (Class Weights)")
    R.para("Thay vì thay đổi dữ liệu, ta gán trọng số lớn hơn cho lớp thiểu số trong hàm mất mát. Trọng số “cân bằng” "
           "thường dùng là:")
    R.equation(sub(r("w"), r("c")) + r("=") + f(r("N"), r("C") + r("·") + sub(r("N"), r("c"))))
    R.para("với *N* là tổng số mẫu, *C* là số lớp và *N*c là số mẫu của lớp *c*. Hàm log-loss có trọng số trở thành:")
    inner = (sub(r("y"), r("i")) + func("log", sub(r("p"), r("i"))) + r("+") + d(r("1−") + sub(r("y"), r("i"))) +
             func("log", d(r("1−") + sub(r("p"), r("i")))))
    R.equation(r("L") + r("=") + r("−") + f(r("1"), r("N")) +
               nary(r("i=1"), r("N"), sub(r("w"), sub(r("y"), r("i"))) + d(inner, "[", "]")))
    R.para("Trong XGBoost, tham số `scale_pos_weight` đóng vai trò tương tự: gradient và hessian của mẫu dương được "
           "nhân với hệ số này, giá trị khuyến nghị là tỷ số (số mẫu âm / số mẫu dương) [4].")
    R.h3("2.3.4. Nguyên tắc áp dụng")
    R.para("Mọi kỹ thuật tái lấy mẫu **chỉ được áp dụng trên tập huấn luyện**. Nếu tái lấy mẫu trước khi chia tập, mẫu "
           "tổng hợp được nội suy từ các điểm thuộc tập kiểm thử sẽ làm rò rỉ thông tin và thổi phồng kết quả; ngoài ra "
           "tập xác thực/kiểm thử phải giữ phân bố thật để các độ đo phản ánh đúng điều kiện triển khai [12], [22].")

    # ---------------------------------------------------------------- 2.4
    R.h2("2.4. Cây quyết định và Random Forest")
    R.h3("2.4.1. Cây quyết định")
    R.para("Cây quyết định chia không gian đặc trưng thành các vùng bằng chuỗi điều kiện dạng “đặc trưng ≤ ngưỡng”. Tại "
           "mỗi nút, thuật toán CART chọn phép chia làm giảm nhiều nhất độ vẩn đục Gini:")
    R.equation(r("Gini") + d(r("t")) + r("=") + r("1") + r("−") + nary(r("k=1"), r("K"), sup(sub(r("p"), r("k")), r("2"))))
    R.para("trong đó *p*ₖ là tỷ lệ mẫu lớp *k* tại nút *t*. Cây đơn lẻ dễ diễn giải nhưng phương sai cao, dễ quá khớp.")
    R.h3("2.4.2. Random Forest")
    R.para("Random Forest [3] là tập hợp *B* cây quyết định, mỗi cây được huấn luyện trên một mẫu bootstrap của dữ liệu "
           "(bagging) và tại mỗi nút chỉ xét một tập con ngẫu nhiên các đặc trưng (thường √p đặc trưng). Hai nguồn ngẫu "
           "nhiên này làm giảm tương quan giữa các cây, nhờ đó trung bình của chúng có phương sai thấp hơn nhiều so với "
           "một cây. Xác suất gian lận được ước lượng bằng trung bình dự đoán của các cây:")
    R.equation(hat(r("p")) + d(r("x")) + r("=") + f(r("1"), r("B")) + nary(r("b=1"), r("B"), sub(hat(r("p")), r("b")) + d(r("x"))))
    R.para("Độ quan trọng đặc trưng được tính bằng tổng mức giảm Gini có trọng số tại các nút dùng đặc trưng đó (Mean "
           "Decrease in Impurity). Random Forest không cần chuẩn hóa dữ liệu, ít nhạy với ngoại lai và siêu tham số; "
           "tuy nhiên mô hình lớn, dự đoán chậm hơn mô hình boosting cùng chất lượng, và xác suất đầu ra thường không "
           "được hiệu chỉnh tốt khi dữ liệu mất cân bằng.")

    # ---------------------------------------------------------------- 2.5
    R.h2("2.5. Gradient Boosting và XGBoost")
    R.para("Khác với bagging, boosting xây dựng các cây **tuần tự**: cây sau học phần sai số còn lại của tổ hợp các cây "
           "trước theo hướng gradient âm của hàm mất mát [5]. XGBoost [4] tối ưu hàm mục tiêu có điều chuẩn:")
    R.equation(r("ℒ") + r("=") + nary(r("i"), "", r("l") + d(sub(r("y"), r("i")) + r(",") + sub(hat(r("y")), r("i")))) + r("+") +
               nary(r("k"), "", r("Ω") + d(sub(r("f"), r("k")))) + r(",") + t("   ") + r("Ω") + d(r("f")) + r("=") + r("γT") +
               r("+") + f(r("1"), r("2")) + r("λ") + nary(r("j=1"), r("T"), sup(sub(r("w"), r("j")), r("2"))))
    R.para("với *T* là số lá và *w*ⱼ là giá trị lá. Dùng khai triển Taylor bậc hai của hàm mất mát với gradient *g*ᵢ và "
           "hessian *h*ᵢ, đặt *G*ⱼ = Σ*g*ᵢ, *H*ⱼ = Σ*h*ᵢ trên lá *j*, giá trị lá tối ưu và độ lợi của một phép chia là:")
    R.equation(subsup(r("w"), r("j"), r("*")) + r("=") + r("−") + f(sub(r("G"), r("j")), sub(r("H"), r("j")) + r("+") + r("λ")))
    R.equation(t("Gain") + r("=") + f(r("1"), r("2")) +
               d(f(sup(sub(r("G"), r("L")), r("2")), sub(r("H"), r("L")) + r("+λ")) + r("+") +
                 f(sup(sub(r("G"), r("R")), r("2")), sub(r("H"), r("R")) + r("+λ")) + r("−") +
                 f(sup(d(sub(r("G"), r("L")) + r("+") + sub(r("G"), r("R"))), r("2")),
                   sub(r("H"), r("L")) + r("+") + sub(r("H"), r("R")) + r("+λ")), "[", "]") + r("−") + r("γ"))
    R.para("Các kỹ thuật làm XGBoost hiệu quả gồm: điều chuẩn L2 trên giá trị lá (λ) và phạt số lá (γ), học co "
           "(learning rate η), lấy mẫu con theo dòng (subsample) và theo cột (colsample_bytree), thuật toán tìm điểm "
           "chia dựa trên histogram (`tree_method = hist`) cho dữ liệu lớn, và **early stopping** — dừng thêm cây khi "
           "độ đo trên tập xác thực không cải thiện. XGBoost thường đạt độ chính xác cao trên dữ liệu dạng bảng, xử lý "
           "tốt quan hệ phi tuyến và tương tác đặc trưng; nhược điểm là nhiều siêu tham số và dễ quá khớp nếu không "
           "kiểm soát số cây.")

    # ---------------------------------------------------------------- 2.6
    R.h2("2.6. Mạng nơ-ron và Autoencoder")
    R.para("Autoencoder [6], [7] là mạng nơ-ron học biểu diễn nén của dữ liệu. Bộ mã hóa *f*θ ánh xạ đầu vào *x* ∈ ℝᵈ "
           "sang mã ẩn *z* có số chiều nhỏ hơn (nút cổ chai), bộ giải mã *g*φ tái tạo lại đầu vào:")
    R.equation(r("z") + r("=") + sub(r("f"), r("θ")) + d(r("x")) + r(",") + t("   ") + hat(r("x")) + r("=") +
               sub(r("g"), r("φ")) + d(r("z")))
    R.para("Mỗi lớp ẩn thực hiện phép biến đổi affine theo sau bởi hàm kích hoạt phi tuyến, ở đây là ReLU [28]: "
           "ReLU(*u*) = max(0, *u*). Mạng được huấn luyện để cực tiểu sai số tái tạo bằng thuật toán Adam [21]. Điểm bất "
           "thường của một giao dịch là sai số tái tạo bình phương trung bình:")
    R.equation(r("e") + d(r("x")) + r("=") + f(r("1"), r("d")) + nary(r("j=1"), r("d"),
               sup(d(sub(r("x"), r("j")) + r("−") + sub(hat(r("x")), r("j"))), r("2"))), key="ae_mse")
    R.para("Ý tưởng cốt lõi: nếu Autoencoder **chỉ được huấn luyện trên giao dịch hợp lệ**, nó học được cấu trúc của "
           "hành vi bình thường; giao dịch gian lận khác biệt sẽ khó tái tạo hơn nên có *e*(x) lớn. Cách tiếp cận này "
           "biến sự mất cân bằng thành lợi thế (lớp đa số dồi dào chính là dữ liệu huấn luyện) và không cần nhãn gian "
           "lận [14]. Hạn chế là mạng có thể tổng quát hóa quá tốt — tái tạo được cả giao dịch gian lận — và sai số "
           "tái tạo lớn có thể do những giao dịch hợp lệ nhưng hiếm gặp.")

    # ---------------------------------------------------------------- 2.7
    R.h2("2.7. Ngoại lai và chuẩn hóa dữ liệu")
    R.para("Quy tắc IQR của Tukey [24] coi một giá trị là ngoại lai nếu nằm ngoài khoảng:")
    R.equation(d(sub(r("Q"), r("1")) + r("−") + r("1,5") + r("·") + t("IQR") + r(";") + t("  ") + sub(r("Q"), r("3")) +
                 r("+") + r("1,5") + r("·") + t("IQR"), "[", "]") + r(",") + t("   ") + t("IQR") + r("=") +
               sub(r("Q"), r("3")) + r("−") + sub(r("Q"), r("1")), key="iqr")
    R.para("Trong bài toán gian lận, ngoại lai **không phải nhiễu cần loại bỏ** mà nhiều khi chính là tín hiệu cần "
           "phát hiện; vì vậy ngoại lai được phân tích để hiểu dữ liệu, còn với các mô hình nhạy thang đo thì chỉ cắt "
           "ngưỡng (winsorize) theo phân vị thay vì xóa dòng. Hai phép chuẩn hóa phổ biến là StandardScaler và "
           "MinMaxScaler:")
    R.equation(r("z") + r("=") + f(r("x") + r("−") + r("μ"), r("σ")) + r(",") + t("      ") + sup(r("x"), r("'")) +
               r("=") + f(r("x") + r("−") + sub(r("x"), t("min")), sub(r("x"), t("max")) + r("−") + sub(r("x"), t("min"))))
    R.para("trong đó μ, σ, *x*min, *x*max được ước lượng **chỉ trên tập huấn luyện**. Với phân bố lệch phải mạnh như số "
           "tiền giao dịch, phép biến đổi log(1 + *x*) trước khi chuẩn hóa giúp giảm độ lệch; MinMaxScaler đặc biệt "
           "nhạy với giá trị cực đại nên dễ dồn phần lớn dữ liệu vào một khoảng rất hẹp. Các mô hình cây (Random Forest, "
           "XGBoost) bất biến với phép biến đổi đơn điệu nên không cần chuẩn hóa, còn Autoencoder và SMOTE (dựa trên "
           "khoảng cách) thì bắt buộc.")

    # ---------------------------------------------------------------- 2.8
    R.h2("2.8. Các độ đo đánh giá")
    R.para("Với lớp dương là “gian lận”, ma trận nhầm lẫn gồm bốn ô: TP (gian lận được phát hiện), FN (gian lận bị bỏ "
           "sót), FP (giao dịch hợp lệ bị cảnh báo nhầm) và TN (giao dịch hợp lệ được cho qua). Từ đó:")
    R.equation(t("Precision") + r("=") + f(t("TP"), t("TP") + r("+") + t("FP")) + r(",") + t("      ") + t("Recall") +
               r("=") + f(t("TP"), t("TP") + r("+") + t("FN")))
    R.equation(sub(t("F"), r("1")) + r("=") + f(r("2") + r("·") + t("Precision") + r("·") + t("Recall"),
                                                 t("Precision") + r("+") + t("Recall")))
    R.equation(t("Accuracy") + r("=") + f(t("TP") + r("+") + t("TN"), t("TP") + r("+") + t("TN") + r("+") + t("FP") +
                                          r("+") + t("FN")) + r(",") + t("      ") + t("FPR") + r("=") +
               f(t("FP"), t("FP") + r("+") + t("TN")))
    R.para("**Precision** trả lời “trong các cảnh báo, bao nhiêu là gian lận thật” — liên quan trực tiếp đến chi phí "
           "kiểm tra và trải nghiệm khách hàng. **Recall** trả lời “bắt được bao nhiêu phần trăm gian lận” — liên quan "
           "đến thiệt hại tài chính. **F1-Score** là trung bình điều hòa của hai đại lượng, chỉ cao khi cả hai cùng cao.")
    R.para(f"**Vì sao không dùng Accuracy đơn thuần?** Trên tập kiểm thử của đồ án, một bộ phân loại “ngây thơ” luôn dự "
           f"đoán hợp lệ đạt Accuracy = {pct(1 - ev['test_fraud'] / ev['test_size'])} nhưng Recall = 0 — không phát hiện "
           "được giao dịch gian lận nào. Accuracy bị chi phối bởi lớp đa số nên không phản ánh năng lực phát hiện gian "
           "lận; đồ án chỉ báo cáo Accuracy để tham khảo.")
    R.para("**ROC-AUC** là diện tích dưới đường cong ROC (TPR theo FPR khi thay đổi ngưỡng), bằng xác suất mô hình xếp "
           "một giao dịch gian lận ngẫu nhiên cao hơn một giao dịch hợp lệ ngẫu nhiên; độ đo không phụ thuộc ngưỡng. "
           "Tuy nhiên, khi dữ liệu mất cân bằng mạnh, FPR có mẫu số rất lớn (TN) nên ROC-AUC có thể rất cao dù số cảnh "
           "báo nhầm tuyệt đối vẫn lớn [10], [11]. **PR-AUC** (Average Precision) tóm tắt đường cong Precision–Recall "
           "và nhạy hơn với hiệu năng trên lớp thiểu số; giá trị cơ sở của bộ phân loại ngẫu nhiên bằng tỷ lệ gian lận:")
    R.equation(t("AP") + r("=") + nary(r("n"), "", d(sub(r("R"), r("n")) + r("−") + sub(r("R"), r("n−1"))) +
                                       sub(r("P"), r("n"))))
    R.para("Hệ số **MCC** [23] sử dụng cả bốn ô của ma trận nhầm lẫn và cân bằng tốt khi lớp lệch:")
    R.equation(t("MCC") + r("=") + f(t("TP") + r("·") + t("TN") + r("−") + t("FP") + r("·") + t("FN"),
               rad(d(t("TP") + r("+") + t("FP")) + d(t("TP") + r("+") + t("FN")) + d(t("TN") + r("+") + t("FP")) +
                   d(t("TN") + r("+") + t("FN")))))
    R.para("Để đánh giá độ ổn định của kết quả, đồ án ước lượng **khoảng tin cậy 95% bằng bootstrap** [25]: lấy mẫu có "
           "hoàn lại tập kiểm thử nhiều lần, tính lại độ đo và lấy phân vị 2,5% – 97,5%.")

    # ---------------------------------------------------------------- 2.9
    R.h2("2.9. Rò rỉ dữ liệu và chia tập theo thời gian")
    R.para("Rò rỉ dữ liệu (data leakage) xảy ra khi thông tin không có sẵn tại thời điểm dự đoán lọt vào quá trình huấn "
           "luyện, khiến kết quả đánh giá lạc quan hơn thực tế [22]. Các nguồn rò rỉ thường gặp trong bài toán gian lận: "
           "(i) chia ngẫu nhiên khiến mô hình “nhìn thấy” giao dịch tương lai của cùng thẻ; (ii) đặc trưng tổng hợp "
           "tính trên toàn bộ dữ liệu (kể cả giao dịch sau thời điểm hiện tại); (iii) chuẩn hóa hoặc tái lấy mẫu trước "
           "khi chia tập; (iv) chọn siêu tham số/ngưỡng dựa trên tập kiểm thử. Đồ án phòng tránh cả bốn nguồn bằng cách "
           "chia tập theo thời gian, tính đặc trưng chỉ từ giao dịch trước đó, fit mọi phép biến đổi trên tập huấn "
           "luyện và chỉ dùng tập xác thực để lựa chọn (mục 3.10).")

    # ---------------------------------------------------------------- 2.10
    R.h2("2.10. Isolation Forest và SHAP (thành phần hỗ trợ của hệ thống)")
    R.para("**Isolation Forest** [8] phát hiện bất thường dựa trên nhận xét: điểm bất thường dễ bị “cô lập” bằng ít "
           "phép chia ngẫu nhiên hơn. Với *h*(x) là độ dài đường đi trung bình để cô lập *x* trong các cây ngẫu nhiên và "
           "*c*(*n*) là độ dài trung bình chuẩn hóa, điểm bất thường là:")
    R.equation(r("s") + d(r("x") + r(",") + r("n")) + r("=") + sup(r("2"), r("−") + f(r("E") + d(r("h") + d(r("x"))),
                                                                                       r("c") + d(r("n")))))
    R.para("**SHAP** [9] giải thích một dự đoán bằng cách phân bổ đóng góp của từng đặc trưng theo giá trị Shapley của "
           "lý thuyết trò chơi; với mô hình cây, TreeSHAP tính chính xác trong thời gian đa thức. Hệ thống triển khai dùng "
           "SHAP để chỉ ra ba đặc trưng đẩy điểm gian lận lên nhiều nhất cho mỗi cảnh báo.")

    # ---------------------------------------------------------------- 2.11
    R.h2("2.11. Các nghiên cứu liên quan")
    R.para("Correa Bahnsen và cộng sự [13] cho thấy các đặc trưng tổng hợp theo lịch sử giao dịch của khách hàng (số "
           "giao dịch, tổng tiền trong các cửa sổ thời gian, đặc trưng thời điểm) cải thiện đáng kể hiệu quả phát hiện "
           "gian lận so với chỉ dùng thuộc tính thô. Dal Pozzolo và cộng sự [15] nhấn mạnh đánh giá theo đúng điều kiện "
           "vận hành (độ trễ nhãn, ngân sách cảnh báo, sự thay đổi phân bố) và phân tích ảnh hưởng của undersampling tới "
           "xác suất dự đoán [12]. Về mặt phương pháp đánh giá, Saito và Rehmsmeier [10] chỉ ra đường cong PR giàu thông "
           "tin hơn ROC trên dữ liệu mất cân bằng. Pumsirirat và Yan [14] sử dụng Autoencoder huấn luyện trên giao dịch "
           "hợp lệ để phát hiện gian lận thẻ theo hướng không giám sát. Tổng quan của Lucas và Jurgovsky [27] hệ thống "
           "hóa các thách thức của bài toán: mất cân bằng, thay đổi phân bố theo thời gian và kỹ thuật đặc trưng. Đồ án "
           "kế thừa các hướng trên: đặc trưng tổng hợp theo thẻ, chia tập theo thời gian, ưu tiên PR-AUC/F1 và so sánh "
           "trực tiếp hai họ phương pháp có giám sát (RF, XGBoost) và bán giám sát (Autoencoder) trên cùng điều kiện.")
