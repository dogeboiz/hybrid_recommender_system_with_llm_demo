"""
Sinh hình kiến trúc (slide 7) từ bố cục TikZ trong luận văn.

Usage:
  python scripts/make_architecture_figure.py

Xuất ra:
  docs/figures/architecture.png            (nền trắng — dùng cho slide sáng)
  docs/figures/architecture_transparent.png (nền trong suốt — dùng cho slide tối)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "figures"

# Bảng màu theo nhánh: semantic / collaborative / fusion / output / bridge
PALETTE = {
    "semantic": ("#E3F2FD", "#1565C0"),
    "collab": ("#FFF3E0", "#E65100"),
    "fusion": ("#E8F5E9", "#2E7D32"),
    "output": ("#F3E5F5", "#6A1B9A"),
    "bridge": ("#FAFAFA", "#616161"),
}

BOX_H = 1.05
BOX_W = 3.7
LEFT_X = 0.0
RIGHT_X = 5.8
MID_X = 2.9

# (key, x, y, width, label, style)
BOXES = [
    ("meta", LEFT_X, 4.2, BOX_W, "Item metadata\n(title, genres, reviews)", "semantic"),
    ("minilm", LEFT_X, 2.9, BOX_W, "Frozen MiniLM\nencoder", "semantic"),
    ("emb", LEFT_X, 1.6, BOX_W, "Semantic embedding\n$e_i$ (384-d)", "semantic"),
    ("inter", RIGHT_X, 4.2, BOX_W, "User–item\ninteractions", "collab"),
    ("cf", RIGHT_X, 2.9, BOX_W, "MF / LightGCN", "collab"),
    ("q", RIGHT_X, 1.6, BOX_W, "Item factor\n$q_i$ (64-d)", "collab"),
    ("gate", MID_X, 0.2, 5.2, "Gated semantic fusion\n$q'_i = q_i + \\sigma(\\alpha)\\,W e_i$", "fusion"),
    ("topk", MID_X, -1.1, BOX_W, "Top-$K$ ranking", "output"),
    ("faiss", MID_X, -2.3, BOX_W, "FAISS evidence\nretrieval", "output"),
    ("expl", MID_X, -3.5, BOX_W, "Explanation\n(template / GPT-2)", "output"),
    ("cross", -4.9, 1.6, 3.8, "Cross-domain bridge\n(shared MiniLM space)", "bridge"),
]

ARROWS = [
    ("meta", "minilm"),
    ("minilm", "emb"),
    ("inter", "cf"),
    ("cf", "q"),
    ("gate", "topk"),
    ("topk", "faiss"),
    ("faiss", "expl"),
]


def draw(transparent: bool) -> Path:
    fig, ax = plt.subplots(figsize=(15.0, 9.0))
    ax.set_xlim(-7.1, 9.6)
    ax.set_ylim(-4.5, 5.8)
    ax.axis("off")
    ax.set_aspect("equal")

    pos = {}
    for key, x, y, w, label, style in BOXES:
        fill, edge = PALETTE[style]
        ax.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - BOX_H / 2),
                w,
                BOX_H,
                boxstyle="round,pad=0,rounding_size=0.12",
                linewidth=2.0,
                edgecolor=edge,
                facecolor=fill,
                linestyle="--" if style == "bridge" else "-",
                zorder=3,
            )
        )
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=12.5,
            color="#212121",
            zorder=4,
            linespacing=1.45,
        )
        pos[key] = (x, y, w)

    def arrow(p0, p1, color="#37474F", style="-|>"):
        ax.add_patch(
            FancyArrowPatch(
                p0,
                p1,
                arrowstyle=style,
                mutation_scale=20,
                linewidth=2.0,
                color=color,
                shrinkA=0,
                shrinkB=0,
                zorder=2,
            )
        )

    for a, b in ARROWS:
        xa, ya, _ = pos[a]
        xb, yb, _ = pos[b]
        arrow((xa, ya - BOX_H / 2), (xb, yb + BOX_H / 2))

    # Hai nhánh gộp vào gate
    gx, gy, gw = pos["gate"]
    ex, ey, _ = pos["emb"]
    qx, qy, _ = pos["q"]
    arrow((ex, ey - BOX_H / 2), (gx - gw / 2 + 0.45, gy + BOX_H / 2), color="#1565C0")
    arrow((qx, qy - BOX_H / 2), (gx + gw / 2 - 0.45, gy + BOX_H / 2), color="#E65100")

    # Semantic bridge dùng lại chính embedding space
    cx, cy, cw = pos["cross"]
    arrow((ex - BOX_W / 2, ey), (cx + cw / 2, cy), color="#616161", style="<|-|>")

    # Nhãn nhóm
    ax.text(LEFT_X, 5.25, "Semantic path", ha="center", fontsize=15,
            fontweight="bold", color="#1565C0")
    ax.text(RIGHT_X, 5.25, "Collaborative path", ha="center", fontsize=15,
            fontweight="bold", color="#E65100")
    ax.text(
        MID_X + BOX_W / 2 + 0.4,
        -2.3,
        "Explanation block\n(chạy sau ranking,\nkhông thay đổi score)",
        ha="left",
        va="center",
        fontsize=12.5,
        color="#6A1B9A",
        style="italic",
        linespacing=1.5,
    )
    ax.text(
        cx,
        3.2,
        "Prediction và explanation\ndùng chung một frozen encoder",
        ha="center",
        va="center",
        fontsize=12.5,
        color="#455A64",
        style="italic",
        linespacing=1.5,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    name = "architecture_transparent.png" if transparent else "architecture.png"
    dest = OUT_DIR / name
    fig.savefig(
        dest,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.25,
        transparent=transparent,
        facecolor="none" if transparent else "white",
    )
    plt.close(fig)
    return dest


def main() -> int:
    for t in (False, True):
        print(f"Wrote {draw(t)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
