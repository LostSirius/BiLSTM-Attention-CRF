"""
gui_app.py — BiLSTM-Attention-CRF 中文分词系统 GUI 应用
基于 CustomTkinter 构建，具有学术极简风格的深色模式界面。
"""

import os
import sys
import time
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk
import torch
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from dataset import Vocabulary, ID2TAG, bmes_to_words, TAG2ID, read_corpus, \
    build_vocab_from_data, SegmentationDataset, collate_fn
from model import BiLSTMAttentionCRF, NUM_TAGS
from torch.utils.data import DataLoader


def _get_base_dir():
    """获取资源文件的基准目录，兼容开发环境和 PyInstaller 打包环境"""
    if getattr(sys, '_MEIPASS', None):
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))


def _get_exe_dir():
    """获取 exe 所在目录（用于查找 exe 旁的文件）"""
    if getattr(sys, 'frozen', False):
        return os.path.dirname(os.path.abspath(sys.argv[0]))
    return os.path.dirname(os.path.abspath(__file__))


def _find_resource(relative_path):
    """按优先级查找资源文件：打包内部 → exe 旁边 → 当前脚本旁边"""
    candidates = []
    if getattr(sys, '_MEIPASS', None):
        candidates.append(os.path.join(sys._MEIPASS, relative_path))
    candidates.append(os.path.join(_get_exe_dir(), relative_path))
    candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), relative_path))
    for p in candidates:
        if os.path.exists(p):
            return p
    return None

# ===================== 全局配色方案 =====================

COLORS = {
    "bg_dark": "#0d1117",
    "card_bg": "#161b22",
    "card_border": "#30363d",
    "text_primary": "#e6edf3",
    "text_secondary": "#8b949e",
    "accent": "#58a6ff",
    "accent_hover": "#79c0ff",
    "green": "#3fb950",
    "orange": "#d29922",
    "red": "#f85149",
    "purple": "#bc8cff",
    "tag_B": "#58a6ff",
    "tag_M": "#bc8cff",
    "tag_E": "#3fb950",
    "tag_S": "#d29922",
}

FONT_MONO = ("Consolas", 13)
FONT_MONO_SM = ("Consolas", 11)
FONT_TITLE = ("Microsoft YaHei UI", 16, "bold")
FONT_LABEL = ("Microsoft YaHei UI", 12)
FONT_SMALL = ("Microsoft YaHei UI", 10)


# ===================== 主应用 =====================

class SegmentationApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("BiLSTM-Attention-CRF 中文分词系统")
        self.geometry("1100x820")
        self.minsize(900, 700)
        self.configure(fg_color=COLORS["bg_dark"])

        self.model = None
        self.vocab = None
        self.device = torch.device("cpu")
        self.last_details = None

        self._build_ui()
        self.after(200, self._load_model_async)

    # -------------------- UI 构建 --------------------

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        self._build_header()
        self._build_body()
        self._build_log_panel()

    def _build_header(self):
        header = ctk.CTkFrame(self, fg_color=COLORS["card_bg"], corner_radius=0, height=56)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            header, text="  BiLSTM-Attention-CRF 中文分词系统",
            font=FONT_TITLE, text_color=COLORS["accent"],
        ).grid(row=0, column=0, padx=16, pady=12, sticky="w")

        self.status_label = ctk.CTkLabel(
            header, text="  正在加载模型...", font=FONT_SMALL,
            text_color=COLORS["orange"],
        )
        self.status_label.grid(row=0, column=1, padx=16, pady=12, sticky="e")

    def _build_body(self):
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew", padx=16, pady=(8, 4))
        body.grid_columnconfigure(0, weight=2)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=0)
        body.grid_rowconfigure(1, weight=1)

        self._build_input_card(body)
        self._build_params_card(body)
        self._build_result_card(body)

    def _build_input_card(self, parent):
        card = self._make_card(parent, "文本输入")
        card.grid(row=0, column=0, sticky="nsew", padx=(0, 8), pady=(0, 8))

        self.input_text = ctk.CTkTextbox(
            card, height=100, font=FONT_MONO,
            fg_color="#0d1117", text_color=COLORS["text_primary"],
            border_color=COLORS["card_border"], border_width=1,
            corner_radius=8,
        )
        self.input_text.pack(fill="x", padx=12, pady=(4, 8))
        self.input_text.insert("1.0", "自然语言处理是计算机科学的重要分支")
        self.input_text.bind("<Control-Return>", lambda e: self._on_segment())

        btn_frame = ctk.CTkFrame(card, fg_color="transparent")
        btn_frame.pack(fill="x", padx=12, pady=(0, 8))

        self.seg_btn = ctk.CTkButton(
            btn_frame, text="分 词 (Ctrl+Enter)", font=FONT_LABEL,
            fg_color=COLORS["accent"], hover_color=COLORS["accent_hover"],
            command=self._on_segment, height=36, corner_radius=8,
        )
        self.seg_btn.pack(side="left", padx=(0, 8))

        self.attn_btn = ctk.CTkButton(
            btn_frame, text="Attention 热力图", font=FONT_LABEL,
            fg_color="#30363d", hover_color="#484f58",
            command=self._show_attention_heatmap, height=36, corner_radius=8,
        )
        self.attn_btn.pack(side="left", padx=(0, 8))

        self.eval_btn = ctk.CTkButton(
            btn_frame, text="一键评估 P/R/F1", font=FONT_LABEL,
            fg_color="#30363d", hover_color="#484f58",
            command=self._on_evaluate, height=36, corner_radius=8,
        )
        self.eval_btn.pack(side="left", padx=(0, 8))

        self.file_btn = ctk.CTkButton(
            btn_frame, text="文件批处理", font=FONT_LABEL,
            fg_color="#30363d", hover_color="#484f58",
            command=self._on_file_batch, height=36, corner_radius=8,
        )
        self.file_btn.pack(side="left")

    def _build_params_card(self, parent):
        card = self._make_card(parent, "模型参数监控")
        card.grid(row=0, column=1, sticky="nsew", pady=(0, 8))

        self.params_text = ctk.CTkTextbox(
            card, font=FONT_MONO_SM, height=160,
            fg_color="#0d1117", text_color=COLORS["text_secondary"],
            corner_radius=8,
        )
        self.params_text.pack(fill="both", expand=True, padx=12, pady=(4, 8))
        self.params_text.configure(state="disabled")

    def _build_result_card(self, parent):
        card = self._make_card(parent, "分词结果展示")
        card.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(0, 4))

        legend_frame = ctk.CTkFrame(card, fg_color="transparent")
        legend_frame.pack(fill="x", padx=12, pady=(4, 2))
        for tag, color in [("B-Begin", COLORS["tag_B"]), ("M-Middle", COLORS["tag_M"]),
                           ("E-End", COLORS["tag_E"]), ("S-Single", COLORS["tag_S"])]:
            ctk.CTkLabel(
                legend_frame, text=f"  {tag}  ", font=FONT_SMALL,
                text_color=color,
            ).pack(side="left", padx=4)

        self.timing_label = ctk.CTkLabel(
            legend_frame, text="", font=FONT_SMALL, text_color=COLORS["text_secondary"],
        )
        self.timing_label.pack(side="right", padx=8)

        self.result_text = tk.Text(
            card, height=6, font=FONT_MONO, wrap="word",
            bg="#0d1117", fg=COLORS["text_primary"],
            insertbackground=COLORS["text_primary"],
            relief="flat", bd=0, padx=12, pady=8,
            selectbackground=COLORS["accent"],
        )
        self.result_text.pack(fill="both", expand=True, padx=12, pady=(2, 4))
        self.result_text.tag_configure("tag_B", foreground=COLORS["tag_B"])
        self.result_text.tag_configure("tag_M", foreground=COLORS["tag_M"])
        self.result_text.tag_configure("tag_E", foreground=COLORS["tag_E"])
        self.result_text.tag_configure("tag_S", foreground=COLORS["tag_S"])
        self.result_text.tag_configure("sep", foreground=COLORS["text_secondary"])
        self.result_text.tag_configure("header", foreground=COLORS["accent"])
        self.result_text.tag_configure("viterbi_info", foreground=COLORS["purple"])

        self.progress = ctk.CTkProgressBar(
            card, progress_color=COLORS["accent"], fg_color=COLORS["card_border"],
            height=3, corner_radius=2,
        )
        self.progress.pack(fill="x", padx=12, pady=(0, 8))
        self.progress.set(0)

    def _build_log_panel(self):
        log_frame = ctk.CTkFrame(self, fg_color=COLORS["card_bg"], corner_radius=8, height=120)
        log_frame.grid(row=2, column=0, sticky="ew", padx=16, pady=(4, 12))

        ctk.CTkLabel(
            log_frame, text="  推理日志", font=FONT_SMALL,
            text_color=COLORS["text_secondary"],
        ).pack(anchor="w", padx=12, pady=(6, 0))

        self.log_text = ctk.CTkTextbox(
            log_frame, height=90, font=("Consolas", 10),
            fg_color="#0d1117", text_color="#6e7681",
            corner_radius=6,
        )
        self.log_text.pack(fill="both", expand=True, padx=12, pady=(2, 8))
        self.log_text.configure(state="disabled")

    def _make_card(self, parent, title):
        card = ctk.CTkFrame(
            parent, fg_color=COLORS["card_bg"],
            border_color=COLORS["card_border"], border_width=1,
            corner_radius=12,
        )
        ctk.CTkLabel(
            card, text=f"  {title}", font=FONT_LABEL,
            text_color=COLORS["text_primary"],
        ).pack(anchor="w", padx=12, pady=(10, 2))
        return card

    # -------------------- 日志 --------------------

    def _log(self, msg: str):
        self.log_text.configure(state="normal")
        ts = time.strftime("%H:%M:%S")
        self.log_text.insert("end", f"[{ts}] {msg}\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _toast(self, msg: str, color: str = COLORS["orange"]):
        toast = ctk.CTkFrame(
            self, fg_color=color, corner_radius=8, height=36,
        )
        toast.place(relx=0.5, rely=0.02, anchor="n")
        ctk.CTkLabel(toast, text=f"  {msg}  ", font=FONT_SMALL, text_color="#ffffff").pack(padx=16, pady=6)
        self.after(2500, toast.destroy)

    # -------------------- 模型加载 --------------------

    def _load_model_async(self):
        threading.Thread(target=self._load_model, daemon=True).start()

    def _load_model(self):
        self._log("正在加载模型...")
        self.progress.set(0.2)

        model_dir = self._find_model_dir()
        if model_dir is None:
            self.after(0, lambda: self.status_label.configure(
                text="  未找到模型文件", text_color=COLORS["red"]))
            self._log("错误: 未找到 checkpoints/best_model.pt")
            return

        try:
            vocab_path = os.path.join(model_dir, "vocab.json")
            model_path = os.path.join(model_dir, "best_model.pt")

            self.vocab = Vocabulary.load(vocab_path)
            self.progress.set(0.4)
            self._log(f"词表已加载: {len(self.vocab)} 字符")

            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            config = checkpoint["config"]
            self.progress.set(0.6)

            self.model = BiLSTMAttentionCRF(
                vocab_size=len(self.vocab),
                embedding_dim=config["embedding_dim"],
                hidden_dim=config["hidden_dim"],
                num_layers=config["num_layers"],
                num_heads=config["num_heads"],
                dropout=config["dropout"],
            ).to(self.device)
            self.model.load_state_dict(checkpoint["model_state"])
            self.model.eval()
            self.progress.set(1.0)

            total_params = sum(p.numel() for p in self.model.parameters())
            self._log(f"模型已加载: {total_params:,} 参数")

            self.after(0, lambda: self._update_params_display(config, total_params))
            self.after(0, lambda: self.status_label.configure(
                text="  模型就绪", text_color=COLORS["green"]))

        except Exception as e:
            self._log(f"模型加载失败: {e}")
            self.after(0, lambda: self.status_label.configure(
                text=f"  加载失败: {e}", text_color=COLORS["red"]))

    def _find_model_dir(self):
        ckpt = _find_resource(os.path.join("checkpoints", "best_model.pt"))
        if ckpt:
            return os.path.dirname(ckpt)
        return None

    def _update_params_display(self, config, total_params):
        info = (
            f"架构: BiLSTM-Attention-CRF\n"
            f"标签: BMES (4-tag)\n"
            f"────────────────────\n"
            f"Embedding:  {config['embedding_dim']}d\n"
            f"BiLSTM:     {config['hidden_dim']}d\n"
            f"Attention:  {config['num_heads']} heads\n"
            f"Dropout:    {config['dropout']}\n"
            f"────────────────────\n"
            f"参数量:  {total_params:,}\n"
            f"词表:    {len(self.vocab)} 字\n"
            f"设备:    {self.device}"
        )
        self.params_text.configure(state="normal")
        self.params_text.delete("1.0", "end")
        self.params_text.insert("1.0", info)
        self.params_text.configure(state="disabled")

    # -------------------- 分词推理 --------------------

    def _on_segment(self):
        if self.model is None:
            self._toast("模型尚未加载完成，请稍候...")
            return

        text = self.input_text.get("1.0", "end").strip()
        if not text:
            self._toast("请输入待分词的中文文本")
            return

        if all(c in ' \t\n\r' or not ('\u4e00' <= c <= '\u9fff') and not c.isalnum() for c in text):
            self._toast("输入内容无有效中文字符")
            return

        self.progress.set(0.3)
        threading.Thread(target=self._do_segment, args=(text,), daemon=True).start()

    def _do_segment(self, text: str):
        t0 = time.perf_counter()
        chars = list(text)
        self._log(f"输入序列: {len(chars)} 字符")

        char_ids = [self.vocab.encode(ch) for ch in chars]
        char_ids_t = torch.tensor([char_ids], dtype=torch.long, device=self.device)
        mask = torch.ones(1, len(chars), dtype=torch.float, device=self.device)

        self._log(f"  char_ids: Tensor{list(char_ids_t.shape)}")
        self._log(f"  mask:     Tensor{list(mask.shape)}")

        self.after(0, lambda: self.progress.set(0.5))

        details = self.model.predict_with_details(char_ids_t, mask)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        self._log(f"  emissions: Tensor{list(details['emissions'].shape)}")
        self._log(f"  attn_weights: Tensor{list(details['attn_weights'].shape)}")
        self._log(f"  Viterbi score: {details['score']:.4f}")
        self._log(f"  推理耗时: {elapsed_ms:.2f} ms")

        self.last_details = {**details, "chars": chars}

        tag_names = [ID2TAG[t] for t in details["tags"]]
        words = bmes_to_words(chars, tag_names)

        self.after(0, lambda: self._display_result(
            chars, tag_names, words, details["score"], elapsed_ms))
        self.after(0, lambda: self.progress.set(1.0))

    def _display_result(self, chars, tags, words, viterbi_score, elapsed_ms):
        self.result_text.delete("1.0", "end")

        self.result_text.insert("end", "BMES 标注序列:\n", "header")
        for ch, tag in zip(chars, tags):
            tag_key = f"tag_{tag}"
            self.result_text.insert("end", f"{ch}", tag_key)
            self.result_text.insert("end", f"({tag}) ", tag_key)
        self.result_text.insert("end", "\n\n")

        self.result_text.insert("end", "分词结果:\n", "header")
        for i, w in enumerate(words):
            self.result_text.insert("end", w)
            if i < len(words) - 1:
                self.result_text.insert("end", " / ", "sep")
        self.result_text.insert("end", "\n\n")

        self.result_text.insert("end",
            f"Viterbi 最优路径得分: {viterbi_score:.4f}\n", "viterbi_info")

        self.timing_label.configure(text=f"推理耗时: {elapsed_ms:.2f} ms")

    # -------------------- Attention 热力图 --------------------

    def _show_attention_heatmap(self):
        if self.last_details is None:
            self._toast("请先执行一次分词")
            return

        chars = self.last_details["chars"]
        attn = self.last_details["attn_weights"].numpy()
        n_heads = attn.shape[0]
        seq_len = len(chars)
        attn = attn[:, :seq_len, :seq_len]

        win = ctk.CTkToplevel(self)
        win.title("Self-Attention 权重热力图")
        win.geometry("850x700")
        win.configure(fg_color=COLORS["bg_dark"])

        avg_attn = attn.mean(axis=0)

        cols = min(n_heads, 2)
        rows = (n_heads + 1 + cols) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(9.5, 2.6 * rows))
        fig.patch.set_facecolor(COLORS["bg_dark"])
        fig.suptitle("Self-Attention Weights", color=COLORS["text_primary"],
                     fontsize=14, fontweight="bold")

        all_axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]

        ax0 = all_axes[0]
        im = ax0.imshow(avg_attn, cmap="Blues", aspect="auto")
        ax0.set_title("Average", color=COLORS["text_primary"], fontsize=10)
        self._style_heatmap_axis(ax0, chars, seq_len)

        for h in range(n_heads):
            ax = all_axes[h + 1]
            ax.imshow(attn[h], cmap="Blues", aspect="auto")
            ax.set_title(f"Head {h+1}", color=COLORS["text_primary"], fontsize=10)
            self._style_heatmap_axis(ax, chars, seq_len)

        for i in range(n_heads + 1, len(all_axes)):
            all_axes[i].set_visible(False)

        fig.tight_layout(rect=[0, 0, 1, 0.94])

        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)

    def _style_heatmap_axis(self, ax, chars, seq_len):
        ax.set_facecolor(COLORS["bg_dark"])
        display_chars = chars[:seq_len]
        step = max(1, seq_len // 20)
        ticks = list(range(0, seq_len, step))
        ax.set_xticks(ticks)
        ax.set_xticklabels([display_chars[i] for i in ticks],
                           fontsize=7, color=COLORS["text_secondary"])
        ax.set_yticks(ticks)
        ax.set_yticklabels([display_chars[i] for i in ticks],
                           fontsize=7, color=COLORS["text_secondary"])
        ax.tick_params(colors=COLORS["text_secondary"], length=2)

    # -------------------- 一键评估 --------------------

    def _on_evaluate(self):
        if self.model is None:
            self._toast("模型尚未加载完成")
            return

        test_file = _find_resource(os.path.join("data", "pku_test_gold.utf8"))
        if test_file is None:
            test_file = _find_resource(os.path.join("data", "msr_test_gold.utf8"))

        if test_file is None:
            test_file = filedialog.askopenfilename(
                title="选择测试语料（金标准分词文件）",
                filetypes=[("UTF-8 文本", "*.utf8"), ("文本文件", "*.txt")],
            )
        if not test_file:
            return

        self._toast("正在评估，请稍候...", COLORS["accent"])
        self._log(f"开始评估: {test_file}")
        threading.Thread(target=self._do_evaluate, args=(test_file,), daemon=True).start()

    def _do_evaluate(self, test_file):
        from train import evaluate_f1

        t0 = time.perf_counter()
        test_data = read_corpus(test_file)
        test_dataset = SegmentationDataset(test_data, self.vocab, max_len=200)
        test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, collate_fn=collate_fn)

        self._log(f"测试集: {len(test_data)} 句")
        metrics = evaluate_f1(self.model, test_loader, self.device)
        elapsed = time.perf_counter() - t0
        self._log(f"评估完成: P={metrics['precision']:.4f} R={metrics['recall']:.4f} F1={metrics['f1']:.4f} ({elapsed:.1f}s)")

        self.after(0, lambda: self._show_eval_chart(metrics))

    def _show_eval_chart(self, metrics):
        win = ctk.CTkToplevel(self)
        win.title("分词性能评估 — P / R / F1")
        win.geometry("550x450")
        win.configure(fg_color=COLORS["bg_dark"])

        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor(COLORS["bg_dark"])
        ax.set_facecolor(COLORS["card_bg"])

        labels = ["Precision", "Recall", "F1"]
        values = [metrics["precision"] * 100, metrics["recall"] * 100, metrics["f1"] * 100]
        colors = [COLORS["accent"], COLORS["green"], COLORS["purple"]]

        bars = ax.bar(labels, values, color=colors, width=0.5, edgecolor=COLORS["card_border"])
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f"{val:.2f}%", ha="center", va="bottom",
                    color=COLORS["text_primary"], fontsize=13, fontweight="bold")

        ax.set_ylim(0, 105)
        ax.set_ylabel("Score (%)", color=COLORS["text_secondary"], fontsize=11)
        ax.set_title("PKU Test Set Evaluation", color=COLORS["text_primary"],
                     fontsize=14, fontweight="bold")
        ax.tick_params(colors=COLORS["text_secondary"])
        for spine in ax.spines.values():
            spine.set_color(COLORS["card_border"])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)

    # -------------------- 文件批处理 --------------------

    def _on_file_batch(self):
        if self.model is None:
            self._toast("模型尚未加载完成")
            return

        input_path = filedialog.askopenfilename(
            title="选择待分词文件",
            filetypes=[("文本文件", "*.txt"), ("UTF-8", "*.utf8"), ("所有文件", "*.*")],
        )
        if not input_path:
            return

        output_path = filedialog.asksaveasfilename(
            title="保存分词结果",
            defaultextension=".txt",
            filetypes=[("文本文件", "*.txt")],
            initialfile="segmented_output.txt",
        )
        if not output_path:
            return

        self._toast("正在处理文件...", COLORS["accent"])
        threading.Thread(
            target=self._do_file_batch, args=(input_path, output_path), daemon=True
        ).start()

    def _do_file_batch(self, input_path, output_path):
        t0 = time.perf_counter()
        count = 0

        with open(input_path, "r", encoding="utf-8") as fin, \
             open(output_path, "w", encoding="utf-8") as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    fout.write("\n")
                    continue
                chars = list(line)
                char_ids = [self.vocab.encode(ch) for ch in chars]
                char_ids_t = torch.tensor([char_ids], dtype=torch.long, device=self.device)
                mask = torch.ones(1, len(chars), dtype=torch.float, device=self.device)
                pred = self.model.predict(char_ids_t, mask)[0]
                tag_names = [ID2TAG[t] for t in pred]
                words = bmes_to_words(chars, tag_names)
                fout.write("  ".join(words) + "\n")
                count += 1

        elapsed = time.perf_counter() - t0
        self._log(f"文件处理完成: {count} 句, 耗时 {elapsed:.1f}s -> {output_path}")
        self.after(0, lambda: self._toast(f"完成! {count} 句已保存", COLORS["green"]))


# ===================== 启动入口 =====================

def main():
    app = SegmentationApp()
    app.mainloop()


if __name__ == "__main__":
    main()
