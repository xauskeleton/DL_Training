import os
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _ensure_parent(save_path: str) -> None:
    parent = os.path.dirname(save_path)
    if parent:
        Path(parent).mkdir(parents=True, exist_ok=True)


def plot_vietnews_token_lengths(eda_stats: Dict[str, Any], save_path: str) -> None:
    """Vẽ phân bố độ dài bài báo, tóm tắt và tổng chuỗi theo token trên tập train VietNews."""
    _ensure_parent(save_path)
    raw_art = eda_stats.get("train_raw_article_lengths", [])
    abs_len = eda_stats.get("train_abstract_lengths", [])
    tot_len = eda_stats.get("train_total_seq_lengths", [])
    max_art = eda_stats.get("max_article_tokens", 640)
    max_seq = eda_stats.get("max_seq_length", 1024)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

    if raw_art:
        axes[0].hist(raw_art, bins=35, color="#4363d8", edgecolor="white", alpha=0.88)
        axes[0].axvline(max_art, color="red", linestyle="--", linewidth=1.4, label=f"Cắt ở {max_art} tok")
        axes[0].legend()
    axes[0].set_xlabel("Số token bài báo gốc")
    axes[0].set_ylabel("Số bài báo")
    axes[0].set_title("Độ dài bài báo (Article)")
    axes[0].grid(alpha=0.3)

    if abs_len:
        axes[1].hist(abs_len, bins=30, color="#3cb44b", edgecolor="white", alpha=0.88)
    axes[1].set_xlabel("Số token tóm tắt (Abstract)")
    axes[1].set_ylabel("Số bài báo")
    axes[1].set_title("Độ dài tóm tắt (Abstract)")
    axes[1].grid(alpha=0.3)

    if tot_len:
        axes[2].hist(tot_len, bins=35, color="#f58231", edgecolor="white", alpha=0.88)
        axes[2].axvline(max_seq, color="red", linestyle="--", linewidth=1.4, label=f"max_seq={max_seq}")
        axes[2].legend()
    axes[2].set_xlabel("Tổng token (Prompt đã cắt + Abstract)")
    axes[2].set_ylabel("Số bài báo")
    axes[2].set_title("Tổng độ dài chuỗi huấn luyện")
    axes[2].grid(alpha=0.3)

    fig.suptitle("VietNews Subset — Thống kê độ dài Token (Qwen2.5 Tokenizer)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_loss_curves(
    log_history: List[Dict[str, Any]],
    exp_name: str,
    save_path: str,
) -> None:
    """Vẽ đường Train Loss và Validation Loss theo bước từ `Trainer.state.log_history`."""
    _ensure_parent(save_path)
    train_steps, train_losses = [], []
    eval_steps, eval_losses = [], []

    for row in log_history:
        step = row.get("step")
        if step is None:
            continue
        if "loss" in row:
            train_steps.append(step)
            train_losses.append(float(row["loss"]))
        if "eval_loss" in row:
            eval_steps.append(step)
            eval_losses.append(float(row["eval_loss"]))

    if not train_steps and not eval_steps:
        return

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    if train_steps:
        ax.plot(train_steps, train_losses, label="Train Loss", color="#4363d8", linewidth=1.8)
    if eval_steps:
        ax.plot(
            eval_steps,
            eval_losses,
            marker="o",
            markersize=4.5,
            label="Val Loss",
            color="#e6194B",
            linewidth=2.0,
        )
    ax.set_xlabel("Step")
    ax.set_ylabel("Cross-Entropy Loss (trên phần tóm tắt)")
    ax.set_title(f"{exp_name} — Learning Curve")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_p8_rouge_comparison(summary_rows: List[Dict[str, Any]], save_path: str) -> None:
    """Vẽ biểu đồ cột so sánh ROUGE-1, ROUGE-2, ROUGE-L giữa các cấu hình P8."""
    _ensure_parent(save_path)
    if not summary_rows:
        return

    labels = [r["label"] for r in summary_rows]
    r1 = [float(r.get("rouge1", 0.0)) for r in summary_rows]
    r2 = [float(r.get("rouge2", 0.0)) for r in summary_rows]
    rl = [float(r.get("rougeL", 0.0)) for r in summary_rows]

    x = np.arange(len(labels))
    w = 0.26

    fig, ax = plt.subplots(figsize=(max(9.0, 1.5 * len(labels)), 5.0))
    b1 = ax.bar(x - w, r1, w, label="ROUGE-1", color="#4363d8")
    b2 = ax.bar(x, r2, w, label="ROUGE-2", color="#3cb44b")
    b3 = ax.bar(x + w, rl, w, label="ROUGE-L", color="#f58231")

    for b in list(b1) + list(b2) + list(b3):
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() * 0.5,
            h + 0.5,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_ylabel("ROUGE F1 (%)")
    ax.set_ylim(0, max(r1 + [10.0]) + 10.0)
    ax.set_title("P8 Qwen2.5 + LoRA (VietNews Test) — So sánh ROUGE-1 / ROUGE-2 / ROUGE-L")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_p8_efficiency_tradeoff(summary_rows: List[Dict[str, Any]], save_path: str) -> None:
    """Vẽ biểu đồ đánh đổi ROUGE-L theo tỷ lệ tham số train & Peak VRAM / thời gian train."""
    _ensure_parent(save_path)
    trained = [r for r in summary_rows if r.get("trainable_params", 0) > 0]
    if not trained:
        return

    labels = [r["label"] for r in trained]
    pcts = [float(r.get("trainable_pct", 0.0)) for r in trained]
    rl = [float(r.get("rougeL", 0.0)) for r in trained]
    vrams = [float(r.get("peak_vram_mb", 0.0)) / 1024.0 for r in trained]
    times = [float(r.get("train_time_sec", 0.0)) / 60.0 for r in trained]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    axes[0].scatter(pcts, rl, s=90, color="#4363d8", edgecolors="black", zorder=3)
    for x_v, y_v, lbl in zip(pcts, rl, labels):
        axes[0].annotate(lbl, (x_v, y_v), textcoords="offset points", xytext=(5, 4), fontsize=8)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("% Tham số được train (thang log)")
    axes[0].set_ylabel("Test ROUGE-L (%)")
    axes[0].set_title("ROUGE-L vs Tỷ lệ tham số train")
    axes[0].grid(alpha=0.3)

    x = np.arange(len(labels))
    w = 0.36
    axes[1].bar(x - w / 2, vrams, w, label="Peak VRAM (GB)", color="#e6194B")
    axes[1].bar(x + w / 2, times, w, label="Thời gian train (phút)", color="#3cb44b")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=22, ha="right")
    axes[1].set_ylabel("GB / Phút")
    axes[1].set_title("Chi phí VRAM & Thời gian train")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("LoRA vs Full Fine-tune — Hiệu năng & Chi phí tài nguyên", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
