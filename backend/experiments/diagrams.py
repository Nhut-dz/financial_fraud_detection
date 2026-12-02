"""Sơ đồ khối (vẽ bằng matplotlib): quy trình tổng thể, kiến trúc hệ thống, kiến trúc Autoencoder."""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .common import savefig, setup_style

PALETTE = {"data": "#dbe9f6", "prep": "#e3f2e1", "model": "#fde8d7", "eval": "#f3e1f5", "app": "#fff4c2", "edge": "#44546a"}


def box(ax, x, y, w, h, text, color, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color,
                                ec=PALETTE["edge"], lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal",
            wrap=True)


def arrow(ax, x1, y1, x2, y2, text=None, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14, lw=1.3,
                                 color=PALETTE["edge"], connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, text, ha="center", fontsize=8, style="italic", color="#333")


def pipeline() -> None:
    fig, ax = plt.subplots(figsize=(14, 7.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.4)
    ax.axis("off")
    # Hàng 1: dữ liệu -> tiền xử lý -> đặc trưng -> chia tập
    y1, h = 5.5, 1.3
    box(ax, 0.2, y1, 2.6, h, "Dữ liệu Sparkov\nfraudTrain.csv + fraudTest.csv\n1.852.394 giao dịch", PALETTE["data"], bold=True)
    box(ax, 3.4, y1, 2.9, h, "Kiểm tra chất lượng\n• thiếu, trùng lặp\n• ngoại lai (IQR) – giữ lại\n• bỏ cột định danh (PII)", PALETTE["prep"])
    box(ax, 6.9, y1, 3.3, h, "Trích xuất đặc trưng theo thẻ\n(chỉ dùng giao dịch TRƯỚC đó)\nsố tiền · tần suất 1h/24h/7d · giờ đêm\nkhoảng cách · tốc độ · loại dịch vụ", PALETTE["prep"])
    box(ax, 10.8, y1, 3.0, h, "Chia theo thời gian\nTrain: 01/2019–03/2020\nValidation: 03–06/2020\nTest: 06–12/2020", PALETTE["prep"])
    for a, b in [(2.8, 3.4), (6.3, 6.9), (10.2, 10.8)]:
        arrow(ax, a, y1 + h / 2, b, y1 + h / 2)
    # Hàng 2: ba nhánh mô hình
    y2 = 2.9
    box(ax, 0.6, y2, 3.6, 1.6, "Random Forest\nKhông xử lý / Class weights /\nSMOTE-NC (chỉ trên train)", PALETTE["model"], bold=True)
    box(ax, 5.2, y2, 3.6, 1.6, "XGBoost\nKhông xử lý / scale_pos_weight /\nSMOTE-NC · early stopping (val)", PALETTE["model"], bold=True)
    box(ax, 9.8, y2, 3.6, 1.6, "Autoencoder\nlog1p + clip + StandardScaler\nhọc tái tạo giao dịch HỢP LỆ", PALETTE["model"], bold=True)
    for xc in (2.4, 7.0, 11.6):
        arrow(ax, 12.3, y1, xc, y2 + 1.6, rad=0.0)
    # Hàng 3: chọn biến thể/ngưỡng trên val -> đánh giá test -> triển khai
    y3 = 0.4
    box(ax, 0.6, y3, 4.0, 1.5, "Chọn trên tập xác thực\n• biến thể theo PR-AUC\n• ngưỡng theo F1 lớn nhất", PALETTE["eval"])
    box(ax, 5.3, y3, 4.0, 1.5, "Đánh giá một lần trên tập kiểm thử\nPrecision · Recall · F1 · ROC-AUC\nPR-AUC · Confusion Matrix · CI 95%", PALETTE["eval"], bold=True)
    box(ax, 10.0, y3, 3.8, 1.5, "Triển khai mô hình tốt nhất\nFastAPI + SQLite lịch sử thẻ\n+ giao diện React", PALETTE["app"], bold=True)
    for xc in (2.4, 7.0, 11.6):
        arrow(ax, xc, y2, 2.6, y3 + 1.5)
    arrow(ax, 4.6, y3 + 0.75, 5.3, y3 + 0.75)
    arrow(ax, 9.3, y3 + 0.75, 10.0, y3 + 0.75)
    ax.set_title("Quy trình tổng thể xây dựng hệ thống phát hiện giao dịch gian lận", fontsize=13, fontweight="bold")
    savefig(fig, "fig_4_1_pipeline")


def architecture() -> None:
    fig, ax = plt.subplots(figsize=(14, 6.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0.9, 6.4)
    ax.axis("off")
    box(ax, 0.2, 2.4, 2.6, 1.6, "Người dùng /\nNhân viên chống\ngian lận\n(trình duyệt)", PALETTE["app"], bold=True)
    box(ax, 3.5, 2.2, 3.0, 2.0, "Giao diện React + TS\n• Chấm điểm giao dịch\n• Hàng đợi cảnh báo\n• Mô hình & đánh giá", PALETTE["app"])
    box(ax, 7.3, 1.2, 3.2, 4.0, "", "#f7f7f7")
    ax.text(8.9, 4.95, "FastAPI (ffd.api)", ha="center", fontsize=10, fontweight="bold")
    box(ax, 7.5, 3.6, 2.8, 0.9, "Kiểm tra đầu vào\n(Pydantic)", PALETTE["prep"], fs=8.5)
    box(ax, 7.5, 2.5, 2.8, 0.9, "Scorer: build_features\n(cùng hàm lúc train)", PALETTE["prep"], fs=8.5)
    box(ax, 7.5, 1.4, 2.8, 0.9, "XGBoost + Isolation Forest\n→ mức rủi ro + lý do", PALETTE["model"], fs=8.5)
    arrow(ax, 8.9, 3.6, 8.9, 3.4)
    arrow(ax, 8.9, 2.5, 8.9, 2.3)
    box(ax, 11.3, 3.6, 2.5, 1.3, "SQLite\nlịch sử giao dịch\n+ thông tin thẻ", PALETTE["data"])
    box(ax, 11.3, 1.4, 2.5, 1.3, "model_bundle.joblib\n(mô hình, ngưỡng,\ntiền xử lý)", PALETTE["data"])
    box(ax, 11.3, 5.2, 2.5, 0.9, "ffd.train / ffd.init_db\n(huấn luyện offline)", PALETTE["eval"], fs=8.5)
    arrow(ax, 2.8, 3.2, 3.5, 3.2, style="<|-|>")
    arrow(ax, 6.5, 3.4, 7.3, 3.4, "HTTP/JSON")
    arrow(ax, 7.3, 2.9, 6.5, 2.9)
    arrow(ax, 10.3, 2.95, 11.3, 4.1, "lịch sử thẻ", style="<|-|>")
    arrow(ax, 11.3, 2.05, 10.3, 1.85)
    arrow(ax, 12.55, 5.2, 12.55, 4.9)
    arrow(ax, 13.6, 5.2, 13.6, 2.7, rad=-0.0)
    ax.set_title("Kiến trúc hệ thống chấm điểm giao dịch trực tuyến", fontsize=13, fontweight="bold")
    savefig(fig, "fig_4_3_system_architecture")


def autoencoder(n_in: int = 29) -> None:
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(-0.1, 4.8)
    ax.axis("off")
    layers = [(n_in, "Đầu vào\n(x)"), (64, "Dense 64\nReLU"), (32, "Dense 32\nReLU"), (8, "Mã ẩn z\n(8 chiều)"),
              (32, "Dense 32\nReLU"), (64, "Dense 64\nReLU"), (n_in, "Đầu ra\n(x̂)")]
    xs = [0.8 + i * 1.85 for i in range(len(layers))]
    for i, ((n, label), x) in enumerate(zip(layers, xs)):
        h = 0.5 + 2.3 * n / 64
        color = PALETTE["data"] if i in (0, 6) else (PALETTE["eval"] if i == 3 else PALETTE["model"])
        ax.add_patch(FancyBboxPatch((x - 0.4, 2.4 - h / 2), 0.8, h, boxstyle="round,pad=0.02", fc=color,
                                    ec=PALETTE["edge"]))
        ax.text(x, 2.4, str(n), ha="center", va="center", fontsize=11, fontweight="bold")
        ax.text(x, 0.75, label, ha="center", va="top", fontsize=8.5)
        if i:
            arrow(ax, xs[i - 1] + 0.42, 2.4, x - 0.42, 2.4)
    ax.annotate("", xy=(xs[3], 4.55), xytext=(xs[0], 4.55), arrowprops=dict(arrowstyle="-", lw=1))
    ax.text((xs[0] + xs[3]) / 2, 4.62, "Bộ mã hóa (Encoder)", ha="center", fontsize=10, fontweight="bold")
    ax.annotate("", xy=(xs[6], 4.55), xytext=(xs[3], 4.55), arrowprops=dict(arrowstyle="-", lw=1))
    ax.text((xs[3] + xs[6]) / 2, 4.62, "Bộ giải mã (Decoder)", ha="center", fontsize=10, fontweight="bold")
    ax.text(12.3, 3.9, "Điểm bất thường\n= MSE(x, x̂)", ha="center", fontsize=9, style="italic",
            bbox=dict(fc="white", ec=PALETTE["edge"]))
    savefig(fig, "fig_4_2_autoencoder_architecture")


def run() -> None:
    setup_style()
    pipeline()
    architecture()
    autoencoder()


if __name__ == "__main__":
    run()
