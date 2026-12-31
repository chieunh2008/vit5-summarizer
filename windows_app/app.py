"""
ViT5 Summarizer — Windows Desktop Demo (Python + Tkinter + ONNX Runtime).

Matches the Android (.apk) demo UI and functionality 1:1:
  - Header with title, subtitle, and status badge
  - Automatic first-run ONNX INT8 model download from GitHub Releases (offline afterwards)
  - Input card with live word/char counter, 3 identical Vietnamese sample articles, Paste & Clear
  - Length presets: Ngắn (64) / Vừa (128) / Dài (256)
  - Summarize button with background inference thread
  - Output card with summary, word count, compression %, elapsed time, and Copy button
"""

from __future__ import annotations

import os
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Optional

# Ensure repository root is importable both in source and PyInstaller bundle
if getattr(sys, "frozen", False):
    _ROOT = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
else:
    _ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from vit5_summarizer.downloader import (  # noqa: E402
    DEFAULT_MODEL_DIR,
    ensure_model_files,
    find_existing_model_dir,
)
from vit5_summarizer.model import SummaryResult, ViT5Summarizer  # noqa: E402


# Shared Design System (identical to Android Theme.kt)
BG_COLOR = "#F8FAFC"
SURFACE_COLOR = "#FFFFFF"
BORDER_COLOR = "#E2E8F0"
PRIMARY_COLOR = "#1D4ED8"
PRIMARY_HOVER = "#1E40AF"
PRIMARY_SOFT = "#EFF6FF"
TEXT_PRIMARY = "#0F172A"
TEXT_SECONDARY = "#475569"

READY_TEXT = "#15803D"
READY_BG = "#DCFCE7"
LOADING_TEXT = "#B45309"
LOADING_BG = "#FEF3C7"
ERROR_TEXT = "#B91C1C"
ERROR_BG = "#FEE2E2"

SAMPLE_ARTICLES = [
    (
        "Mẫu 1: Công nghệ AI",
        "VietAI là tổ chức phi lợi nhuận với sứ mệnh ươm mầm tài năng về trí tuệ nhân tạo và xây dựng một cộng đồng các chuyên gia trong lĩnh vực trí tuệ nhân tạo đẳng cấp quốc tế tại Việt Nam. Tổ chức đã đào tạo hàng nghìn kỹ sư AI và công bố nhiều công trình nghiên cứu có giá trị, trong đó có mô hình ngôn ngữ tiếng Việt ViT5 đạt kết quả vượt trội trên các bài toán tóm tắt văn bản và nhận dạng thực thể.",
    ),
    (
        "Mẫu 2: Kinh tế",
        "Theo báo cáo mới nhất từ Tổng cục Thống kê, kim ngạch xuất khẩu hàng hóa của Việt Nam trong quý III tiếp tục tăng trưởng tích cực nhờ sự phục hồi mạnh mẽ của nhóm hàng điện tử, máy tính, linh kiện và nông sản chủ lực. Các chuyên gia kinh tế nhận định nếu duy trì đà cải cách thủ tục hành chính và tận dụng tốt các hiệp định thương mại tự do thế hệ mới, xuất khẩu cả năm có thể vượt mục tiêu đề ra.",
    ),
    (
        "Mẫu 3: Khoa học",
        "Các nhà khoa học vừa công bố kết quả nghiên cứu về một loại vật liệu pin thể rắn mới có mật độ năng lượng cao gấp rưỡi so với pin lithium-ion truyền thống và giảm đáng kể nguy cơ cháy nổ. Công nghệ này cho phép xe điện di chuyển quãng đường dài hơn sau mỗi lần sạc đầy, đồng thời rút ngắn thời gian sạc xuống dưới 15 phút trong điều kiện thử nghiệm.",
    ),
]

LENGTH_PRESETS = [
    ("Ngắn (128)", 128),
    ("Vừa (256)", 256),
    ("Dài (384)", 384),
]


def count_words(text: str) -> int:
    s = text.strip()
    return len(s.split()) if s else 0


class ViT5SummarizerApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("ViT5 Summarizer")
        self.geometry("760x840")
        self.minsize(640, 720)
        self.configure(bg=BG_COLOR)

        self.summarizer: Optional[ViT5Summarizer] = None
        self.model_state: str = "NOT_DOWNLOADED"
        self.selected_max_tokens = tk.IntVar(value=256)
        self.use_beam_search = tk.BooleanVar(value=True)
        self._cancel_download = threading.Event()
        self._worker_busy = False

        self._font_family = "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"
        self._configure_styles()
        self._build_ui()
        self._check_initial_model()

    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Blue.Horizontal.TProgressbar",
            troughcolor=BORDER_COLOR,
            background=PRIMARY_COLOR,
            borderwidth=0,
            thickness=8,
        )

    def _make_card(self, parent: tk.Widget) -> tk.Frame:
        outer = tk.Frame(parent, bg=BORDER_COLOR, padx=1, pady=1)
        inner = tk.Frame(outer, bg=SURFACE_COLOR, padx=14, pady=14)
        inner.pack(fill="both", expand=True)
        return outer, inner

    def _build_ui(self) -> None:
        container = tk.Frame(self, bg=BG_COLOR, padx=18, pady=16)
        container.pack(fill="both", expand=True)

        # 1. Header Bar
        header = tk.Frame(container, bg=BG_COLOR)
        header.pack(fill="x", pady=(0, 12))

        title_col = tk.Frame(header, bg=BG_COLOR)
        title_col.pack(side="left", fill="x", expand=True)

        tk.Label(
            title_col,
            text="ViT5 Summarizer",
            font=(self._font_family, 18, "bold"),
            fg=TEXT_PRIMARY,
            bg=BG_COLOR,
            anchor="w",
        ).pack(anchor="w")
        tk.Label(
            title_col,
            text="Tóm tắt văn bản tiếng Việt • Offline ONNX",
            font=(self._font_family, 10),
            fg=TEXT_SECONDARY,
            bg=BG_COLOR,
            anchor="w",
        ).pack(anchor="w")

        self.status_pill = tk.Label(
            header,
            text="Chưa tải model",
            font=(self._font_family, 9, "bold"),
            fg=LOADING_TEXT,
            bg=LOADING_BG,
            padx=12,
            pady=5,
        )
        self.status_pill.pack(side="right", anchor="center")

        # 2. Model Status / Download Card (dynamically shown/hidden)
        self.model_card_outer, self.model_card = self._make_card(container)
        self.model_msg_label = tk.Label(
            self.model_card,
            text="Cần tải model ViT5 ONNX INT8 (~430 MB) ở lần chạy đầu tiên để sử dụng hoàn toàn offline.",
            font=(self._font_family, 10),
            fg=TEXT_SECONDARY,
            bg=SURFACE_COLOR,
            wraplength=680,
            justify="left",
            anchor="w",
        )
        self.model_msg_label.pack(fill="x", anchor="w")

        self.progress_bar = ttk.Progressbar(
            self.model_card,
            style="Blue.Horizontal.TProgressbar",
            orient="horizontal",
            mode="determinate",
            maximum=100,
        )

        self.model_btn_row = tk.Frame(self.model_card, bg=SURFACE_COLOR)
        self.model_btn_row.pack(fill="x", pady=(10, 0))

        self.download_btn = tk.Button(
            self.model_btn_row,
            text="Tải model ngay",
            font=(self._font_family, 10, "bold"),
            fg="#FFFFFF",
            bg=PRIMARY_COLOR,
            activebackground=PRIMARY_HOVER,
            activeforeground="#FFFFFF",
            relief="flat",
            padx=14,
            pady=6,
            cursor="hand2",
            command=self._start_download,
        )
        self.download_btn.pack(side="left")

        self.cancel_dl_btn = tk.Button(
            self.model_btn_row,
            text="Hủy tải",
            font=(self._font_family, 10),
            fg=TEXT_PRIMARY,
            bg=SURFACE_COLOR,
            relief="solid",
            bd=1,
            padx=12,
            pady=5,
            cursor="hand2",
            command=self._cancel_download_clicked,
        )

        # 3. Input Card
        input_outer, input_card = self._make_card(container)
        input_outer.pack(fill="both", expand=True, pady=(0, 12))

        in_header = tk.Frame(input_card, bg=SURFACE_COLOR)
        in_header.pack(fill="x", pady=(0, 8))

        tk.Label(
            in_header,
            text="Văn bản gốc",
            font=(self._font_family, 11, "bold"),
            fg=TEXT_PRIMARY,
            bg=SURFACE_COLOR,
        ).pack(side="left")

        self.input_counter = tk.Label(
            in_header,
            text="0 từ • 0 ký tự",
            font=(self._font_family, 9),
            fg=TEXT_SECONDARY,
            bg=SURFACE_COLOR,
        )
        self.input_counter.pack(side="right")

        # Sample Chips Row
        chips_row = tk.Frame(input_card, bg=SURFACE_COLOR)
        chips_row.pack(fill="x", pady=(0, 8))
        for label, sample_text in SAMPLE_ARTICLES:
            btn = tk.Button(
                chips_row,
                text=label,
                font=(self._font_family, 9),
                fg=PRIMARY_COLOR,
                bg=PRIMARY_SOFT,
                activebackground="#DBEAFE",
                activeforeground=PRIMARY_HOVER,
                relief="flat",
                padx=10,
                pady=4,
                cursor="hand2",
                command=lambda t=sample_text: self._set_input_text(t),
            )
            btn.pack(side="left", padx=(0, 8))

        # Input Text Box
        text_frame = tk.Frame(input_card, bg=BORDER_COLOR, padx=1, pady=1)
        text_frame.pack(fill="both", expand=True)

        self.input_box = tk.Text(
            text_frame,
            height=7,
            wrap="word",
            font=(self._font_family, 10),
            fg=TEXT_PRIMARY,
            bg="#FFFFFF",
            relief="flat",
            padx=10,
            pady=8,
            insertbackground=PRIMARY_COLOR,
        )
        in_scroll = ttk.Scrollbar(text_frame, orient="vertical", command=self.input_box.yview)
        self.input_box.configure(yscrollcommand=in_scroll.set)
        in_scroll.pack(side="right", fill="y")
        self.input_box.pack(side="left", fill="both", expand=True)
        self.input_box.bind("<KeyRelease>", lambda _e: self._on_input_changed())

        in_actions = tk.Frame(input_card, bg=SURFACE_COLOR)
        in_actions.pack(fill="x", pady=(8, 0))

        tk.Button(
            in_actions,
            text="Dán",
            font=(self._font_family, 9),
            fg=TEXT_PRIMARY,
            bg=SURFACE_COLOR,
            relief="solid",
            bd=1,
            padx=12,
            pady=4,
            cursor="hand2",
            command=self._paste_input,
        ).pack(side="left", padx=(0, 8))

        tk.Button(
            in_actions,
            text="Xóa",
            font=(self._font_family, 9),
            fg=TEXT_PRIMARY,
            bg=SURFACE_COLOR,
            relief="solid",
            bd=1,
            padx=12,
            pady=4,
            cursor="hand2",
            command=self._clear_all,
        ).pack(side="left")

        # 4. Options & Summarize Button Card
        opt_outer, opt_card = self._make_card(container)
        opt_outer.pack(fill="x", pady=(0, 12))

        tk.Label(
            opt_card,
            text="Độ dài tóm tắt tối đa",
            font=(self._font_family, 9, "bold"),
            fg=TEXT_SECONDARY,
            bg=SURFACE_COLOR,
            anchor="w",
        ).pack(fill="x", pady=(0, 6))

        presets_row = tk.Frame(opt_card, bg=SURFACE_COLOR)
        presets_row.pack(fill="x", pady=(0, 10))

        self._preset_buttons = {}
        for label, val in LENGTH_PRESETS:
            b = tk.Button(
                presets_row,
                text=label,
                font=(self._font_family, 10),
                relief="solid",
                bd=1,
                pady=6,
                cursor="hand2",
                command=lambda v=val: self._select_preset(v),
            )
            b.pack(side="left", fill="x", expand=True, padx=(0, 8))
            self._preset_buttons[val] = b
        self._refresh_preset_styles()

        beam_row = tk.Frame(opt_card, bg=SURFACE_COLOR)
        beam_row.pack(fill="x", pady=(0, 8))
        tk.Checkbutton(
            beam_row,
            text="Beam Search (num_beams=4 — chính xác hơn, hỗ trợ tự động chia đoạn >1024 token)",
            variable=self.use_beam_search,
            font=(self._font_family, 9),
            fg=TEXT_SECONDARY,
            bg=SURFACE_COLOR,
            activebackground=SURFACE_COLOR,
            selectcolor=SURFACE_COLOR,
            cursor="hand2",
        ).pack(side="left")

        self.summarize_btn = tk.Button(
            opt_card,
            text="Tóm tắt văn bản",
            font=(self._font_family, 11, "bold"),
            fg="#FFFFFF",
            bg=PRIMARY_COLOR,
            activebackground=PRIMARY_HOVER,
            activeforeground="#FFFFFF",
            disabledforeground="#CBD5E1",
            relief="flat",
            pady=10,
            cursor="hand2",
            command=self._run_summarize,
            state="disabled",
        )
        self.summarize_btn.pack(fill="x")

        # 5. Output Card
        out_outer, out_card = self._make_card(container)
        out_outer.pack(fill="both", expand=True)

        out_header = tk.Frame(out_card, bg=SURFACE_COLOR)
        out_header.pack(fill="x", pady=(0, 8))

        tk.Label(
            out_header,
            text="Kết quả tóm tắt",
            font=(self._font_family, 11, "bold"),
            fg=TEXT_PRIMARY,
            bg=SURFACE_COLOR,
        ).pack(side="left")

        self.output_stats = tk.Label(
            out_header,
            text="",
            font=(self._font_family, 9, "bold"),
            fg=PRIMARY_COLOR,
            bg=SURFACE_COLOR,
        )
        self.output_stats.pack(side="right")

        out_frame = tk.Frame(out_card, bg=BORDER_COLOR, padx=1, pady=1)
        out_frame.pack(fill="both", expand=True)

        self.output_box = tk.Text(
            out_frame,
            height=6,
            wrap="word",
            font=(self._font_family, 10),
            fg=TEXT_SECONDARY,
            bg=BG_COLOR,
            relief="flat",
            padx=10,
            pady=8,
        )
        out_scroll = ttk.Scrollbar(out_frame, orient="vertical", command=self.output_box.yview)
        self.output_box.configure(yscrollcommand=out_scroll.set)
        out_scroll.pack(side="right", fill="y")
        self.output_box.pack(side="left", fill="both", expand=True)
        self._set_output_text("Bản tóm tắt sẽ hiển thị tại đây.", is_placeholder=True)

        out_actions = tk.Frame(out_card, bg=SURFACE_COLOR)
        out_actions.pack(fill="x", pady=(8, 0))

        self.copy_btn = tk.Button(
            out_actions,
            text="Sao chép kết quả",
            font=(self._font_family, 9),
            fg=TEXT_PRIMARY,
            bg=SURFACE_COLOR,
            relief="solid",
            bd=1,
            padx=12,
            pady=4,
            cursor="hand2",
            state="disabled",
            command=self._copy_output,
        )
        self.copy_btn.pack(side="left")

    # ---- State & UI Helpers ----

    def _set_status(self, state: str, message: Optional[str] = None) -> None:
        self.model_state = state
        pill_map = {
            "READY": ("Sẵn sàng", READY_BG, READY_TEXT),
            "NOT_DOWNLOADED": ("Chưa tải model", LOADING_BG, LOADING_TEXT),
            "DOWNLOADING": ("Đang tải...", LOADING_BG, LOADING_TEXT),
            "LOADING": ("Đang nạp...", LOADING_BG, LOADING_TEXT),
            "SUMMARIZING": ("Đang tóm tắt...", PRIMARY_SOFT, PRIMARY_COLOR),
            "ERROR": ("Lỗi", ERROR_BG, ERROR_TEXT),
        }
        label, bg, fg = pill_map[state]
        self.status_pill.configure(text=label, bg=bg, fg=fg)

        if state in ("READY", "SUMMARIZING"):
            self.model_card_outer.pack_forget()
        else:
            # Show model card right below header
            self.model_card_outer.pack(fill="x", pady=(0, 12), before=self._first_content_card())

        if message is not None:
            fg_msg = ERROR_TEXT if state == "ERROR" else TEXT_SECONDARY
            self.model_msg_label.configure(text=message, fg=fg_msg)

        if state == "DOWNLOADING":
            self.progress_bar.pack(fill="x", pady=(8, 0))
            self.download_btn.pack_forget()
            self.cancel_dl_btn.pack(side="left")
        elif state == "LOADING":
            self.progress_bar.configure(mode="indeterminate")
            self.progress_bar.pack(fill="x", pady=(8, 0))
            self.progress_bar.start(12)
            self.download_btn.pack_forget()
            self.cancel_dl_btn.pack_forget()
        else:
            self.progress_bar.stop()
            self.progress_bar.configure(mode="determinate")
            self.progress_bar.pack_forget()
            self.cancel_dl_btn.pack_forget()
            if state in ("NOT_DOWNLOADED", "ERROR"):
                self.download_btn.configure(
                    text="Thử lại" if state == "ERROR" else "Tải model ngay"
                )
                self.download_btn.pack(side="left")

        self._update_summarize_button()

    def _first_content_card(self) -> tk.Widget:
        # Pack model card before the input card (index 1 in container after header)
        children = self.model_card_outer.master.winfo_children()
        for child in children:
            if child is not self.model_card_outer and child is not children[0]:
                return child
        return children[-1]

    def _refresh_preset_styles(self) -> None:
        current = self.selected_max_tokens.get()
        for val, btn in self._preset_buttons.items():
            if val == current:
                btn.configure(
                    bg=PRIMARY_SOFT,
                    fg=PRIMARY_COLOR,
                    font=(self._font_family, 10, "bold"),
                )
            else:
                btn.configure(
                    bg=SURFACE_COLOR,
                    fg=TEXT_PRIMARY,
                    font=(self._font_family, 10),
                )

    def _select_preset(self, val: int) -> None:
        self.selected_max_tokens.set(val)
        self._refresh_preset_styles()

    def _on_input_changed(self) -> None:
        text = self.input_box.get("1.0", "end-1c")
        self.input_counter.configure(text=f"{count_words(text)} từ • {len(text)} ký tự")
        self._update_summarize_button()

    def _update_summarize_button(self) -> None:
        text = self.input_box.get("1.0", "end-1c").strip()
        if self.model_state == "SUMMARIZING":
            self.summarize_btn.configure(text="Đang tóm tắt...", state="disabled", bg=PRIMARY_HOVER)
        elif self.model_state == "READY" and text:
            self.summarize_btn.configure(text="Tóm tắt văn bản", state="normal", bg=PRIMARY_COLOR)
        else:
            self.summarize_btn.configure(text="Tóm tắt văn bản", state="disabled", bg="#94A3B8")

    def _set_input_text(self, text: str) -> None:
        self.input_box.delete("1.0", "end")
        self.input_box.insert("1.0", text)
        self._on_input_changed()

    def _set_output_text(self, text: str, is_placeholder: bool = False) -> None:
        self.output_box.configure(state="normal")
        self.output_box.delete("1.0", "end")
        self.output_box.insert("1.0", text)
        self.output_box.configure(
            fg=TEXT_SECONDARY if is_placeholder else TEXT_PRIMARY,
            state="disabled",
        )
        self.copy_btn.configure(
            text="Sao chép kết quả",
            state="disabled" if is_placeholder else "normal",
        )

    def _paste_input(self) -> None:
        try:
            pasted = self.clipboard_get()
            if pasted:
                self._set_input_text(pasted)
        except tk.TclError:
            pass

    def _clear_all(self) -> None:
        self.input_box.delete("1.0", "end")
        self.output_stats.configure(text="")
        self._set_output_text("Bản tóm tắt sẽ hiển thị tại đây.", is_placeholder=True)
        self._on_input_changed()

    def _copy_output(self) -> None:
        text = self.output_box.get("1.0", "end-1c").strip()
        if not text:
            return
        self.clipboard_clear()
        self.clipboard_append(text)
        self.copy_btn.configure(text="Đã sao chép!")

    # ---- Model Lifecycle ----

    def _check_initial_model(self) -> None:
        existing = find_existing_model_dir()
        if existing is not None:
            self._load_model_async(existing)
        else:
            self._set_status(
                "NOT_DOWNLOADED",
                "Cần tải model ViT5 ONNX INT8 (~250 MB) ở lần chạy đầu tiên để sử dụng hoàn toàn offline.",
            )

    def _start_download(self) -> None:
        if self._worker_busy:
            return
        self._worker_busy = True
        self._cancel_download.clear()
        self._set_status("DOWNLOADING", "Đang kết nối tới GitHub Releases...")

        def worker() -> None:
            try:
                def on_prog(fname: str, done: int, total: int, idx: int, count: int) -> None:
                    done_mb = done / (1024 * 1024)
                    if total > 0:
                        total_mb = total / (1024 * 1024)
                        pct = min(100.0, done * 100.0 / total)
                        msg = f"Đang tải ({idx}/{count}): {fname} — {done_mb:.1f} / {total_mb:.1f} MB"
                    else:
                        pct = 0.0
                        msg = f"Đang tải ({idx}/{count}): {fname} — {done_mb:.1f} MB"
                    self.after(0, lambda m=msg, p=pct: self._update_download_ui(m, p))

                model_dir = ensure_model_files(
                    model_dir=DEFAULT_MODEL_DIR,
                    progress_cb=on_prog,
                    cancel_check=self._cancel_download.is_set,
                )
                self.after(0, lambda: self._set_status("LOADING", "Đang nạp model ViT5 ONNX..."))
                engine = ViT5Summarizer(model_dir)
                self.summarizer = engine
                self.after(0, lambda: self._set_status("READY"))
            except InterruptedError:
                self.after(
                    0,
                    lambda: self._set_status(
                        "NOT_DOWNLOADED",
                        "Đã hủy tải model. Nhấn 'Tải model ngay' để tải lại.",
                    ),
                )
            except Exception as exc:
                err = f"Lỗi tải/nạp model: {exc}"
                self.after(0, lambda e=err: self._set_status("ERROR", e))
            finally:
                self._worker_busy = False

        threading.Thread(target=worker, daemon=True).start()

    def _update_download_ui(self, msg: str, pct: float) -> None:
        if self.model_state == "DOWNLOADING":
            self.model_msg_label.configure(text=msg, fg=TEXT_PRIMARY)
            self.progress_bar["value"] = pct

    def _cancel_download_clicked(self) -> None:
        self._cancel_download.set()

    def _load_model_async(self, model_dir: Path) -> None:
        if self._worker_busy:
            return
        self._worker_busy = True
        self._set_status("LOADING", "Đang nạp model ViT5 ONNX...")

        def worker() -> None:
            try:
                engine = ViT5Summarizer(model_dir)
                self.summarizer = engine
                self.after(0, lambda: self._set_status("READY"))
            except Exception as exc:
                err = f"Không thể nạp model: {exc}"
                self.after(0, lambda e=err: self._set_status("ERROR", e))
            finally:
                self._worker_busy = False

        threading.Thread(target=worker, daemon=True).start()

    def _run_summarize(self) -> None:
        if self._worker_busy or self.summarizer is None:
            return
        text = self.input_box.get("1.0", "end-1c").strip()
        if not text:
            return

        self._worker_busy = True
        max_tokens = self.selected_max_tokens.get()
        num_beams = 4 if self.use_beam_search.get() else 1
        in_words = count_words(text)
        self._set_status("SUMMARIZING")

        def worker() -> None:
            try:
                res: SummaryResult = self.summarizer.summarize(
                    text,
                    max_new_tokens=max_tokens,
                    max_input_tokens=1024,
                    num_beams=num_beams,
                )
                self.after(0, lambda r=res: self._on_summarize_done(r, in_words))
            except Exception as exc:
                err = f"Lỗi khi tóm tắt: {exc}"
                self.after(0, lambda e=err: self._set_status("ERROR", e))
            finally:
                self._worker_busy = False

        threading.Thread(target=worker, daemon=True).start()

    def _on_summarize_done(self, res: SummaryResult, in_words: int) -> None:
        out_words = count_words(res.summary)
        ratio = max(0.0, min(99.0, (1.0 - out_words / in_words) * 100.0)) if in_words > 0 else 0.0
        chunk_info = f" • {res.chunks_processed} đoạn" if res.chunks_processed > 1 else ""
        self.output_stats.configure(
            text=f"{out_words} từ • Rút gọn {ratio:.0f}%{chunk_info} • {res.elapsed_seconds:.2f}s"
        )
        display_text = res.summary
        if res.warning:
            display_text = f"[{res.warning}]\n\n{res.summary}"
        self._set_output_text(display_text, is_placeholder=False)
        self._set_status("READY")


def main() -> None:
    app = ViT5SummarizerApp()
    app.mainloop()


if __name__ == "__main__":
    main()
