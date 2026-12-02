"""Look up English and Chinese vocabulary from a photo of one item."""

import argparse
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

from PIL import ImageTk

from stationery_model import Classifier, FINAL_MODEL, PILOT_MODEL, WORDS, open_image


BACKGROUND = "#EEF2FF"
INK = "#1E1B4B"
MUTED = "#475569"
ACCENT = "#4F46E5"


class VocabularyWindow:
    def __init__(self, root, classifier):
        self.root = root
        self.classifier = classifier
        self.answer = None
        self.preview_image = None
        root.title("Đồ dùng học tập · Anh–Trung")
        root.geometry("840x500")
        root.minsize(700, 460)
        root.configure(background=BACKGROUND)

        style = ttk.Style(root)
        style.configure("Action.TButton", padding=(18, 11), font=("Segoe UI", 11, "bold"))
        style.configure("Status.TLabel", background=BACKGROUND, foreground=MUTED, font=("Segoe UI", 11))

        header = tk.Frame(root, bg=BACKGROUND, padx=24, pady=18)
        header.pack(fill="x")
        tk.Label(header, text="Đồ dùng học tập", font=("Segoe UI", 26, "bold"), bg=BACKGROUND, fg=ACCENT).pack(anchor="w")
        tk.Label(header, text="Chọn ảnh có một đồ vật. Thử đoán từ rồi mở đáp án.", font=("Segoe UI", 11),
                 bg=BACKGROUND, fg=MUTED).pack(anchor="w", pady=(3, 0))

        content = tk.Frame(root, bg=BACKGROUND)
        content.pack(expand=True, fill="both", padx=24)
        content.columnconfigure(0, weight=1, uniform="card")
        content.columnconfigure(1, weight=1, uniform="card")
        content.rowconfigure(0, weight=1)

        self.preview = tk.Label(content, text="Chưa có ảnh", font=("Segoe UI", 13), bg="#FFFFFF", fg=MUTED)
        self.preview.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        answer_card = tk.Frame(content, bg="#FFFFFF", padx=20, pady=16)
        answer_card.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        self.words = {}
        for language, font in (("Tiếng Việt", ("Segoe UI", 17, "bold")),
                               ("English", ("Segoe UI", 17, "bold")),
                               ("中文 · Pinyin", ("Microsoft YaHei UI", 15))):
            tk.Label(answer_card, text=language, font=("Segoe UI", 10), bg="#FFFFFF", fg=MUTED).pack(anchor="w")
            value = tk.StringVar(value="—")
            self.words[language] = value
            tk.Label(answer_card, textvariable=value, font=font, bg="#FFFFFF", fg=INK).pack(anchor="w", pady=(0, 10))

        actions = tk.Frame(root, bg=BACKGROUND)
        actions.pack(fill="x", padx=24, pady=(14, 18))
        open_button = ttk.Button(actions, text="Chọn ảnh…", command=self.choose, style="Action.TButton")
        open_button.pack(side="left")
        self.reveal_button = ttk.Button(actions, text="Hiện đáp án", command=self.reveal, style="Action.TButton")
        self.reveal_button.pack(side="left", padx=8)
        self.reveal_button.state(["disabled"])
        self.status = tk.StringVar(value="Bút bi, bút chì, tẩy hoặc ba lô")
        ttk.Label(actions, textvariable=self.status, style="Status.TLabel", wraplength=340).pack(side="left", padx=8)
        root.bind("<Control-o>", lambda _event: self.choose())
        open_button.focus_set()

    def choose(self):
        filename = filedialog.askopenfilename(title="Chọn ảnh đồ dùng học tập",
                                              filetypes=[("Ảnh", "*.jpg *.jpeg *.png *.webp")])
        if filename:
            self.load(Path(filename))

    def load(self, path):
        self.answer = None
        self.reveal_button.state(["disabled"])
        for value in self.words.values():
            value.set("—")
        try:
            image = open_image(path)
            label, confidence = self.classifier.predict(image)
        except (OSError, ValueError, SyntaxError) as exc:
            self.preview.configure(image="", text="Chưa có ảnh")
            self.preview_image = None
            self.status.set(f"Không đọc được ảnh. Hãy chọn ảnh khác. ({type(exc).__name__})")
            return

        image.thumbnail((310, 248))
        self.preview_image = ImageTk.PhotoImage(image)
        self.preview.configure(image=self.preview_image, text="")
        if confidence < self.classifier.threshold:
            self.status.set("Chưa chắc đồ vật là gì. Thử chụp gần và rõ hơn.")
            return
        self.answer = WORDS[label]
        self.reveal_button.state(["!disabled"])
        self.status.set("Đã nhận diện. Hãy đoán từ rồi mở đáp án.")

    def reveal(self):
        if self.answer:
            vi, en, zh, pinyin = self.answer
            self.words["Tiếng Việt"].set(vi)
            self.words["English"].set(en)
            self.words["中文 · Pinyin"].set(f"{zh}  {pinyin}")
            self.status.set("Chọn ảnh khác để luyện thêm.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=FINAL_MODEL if FINAL_MODEL.is_file() else PILOT_MODEL)
    parser.add_argument("--image", type=Path, help="Chạy một ảnh trong terminal")
    args = parser.parse_args()
    try:
        classifier = Classifier(args.model)
        if args.image:
            label, confidence = classifier.predict(open_image(args.image))
            if confidence < classifier.threshold:
                print(f"Chưa chắc đồ vật là gì. Điểm dự đoán {confidence:.1%}.")
            else:
                vi, en, zh, pinyin = WORDS[label]
                print(f"{vi} | {en} | {zh} ({pinyin}) | Điểm dự đoán {confidence:.1%}")
            return
        root = tk.Tk()
    except (OSError, ValueError, tk.TclError) as exc:
        parser.exit(1, f"Không mở được model, ảnh hoặc cửa sổ: {exc}\n")
    VocabularyWindow(root, classifier)
    root.mainloop()


if __name__ == "__main__":
    main()
