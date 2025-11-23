import tkinter as tk
from tkinter import ttk

from gui_ki_tu import DrawingApp
from gui_chuoi import DrawingStringApp

class MainGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("EMNIST Nhận Diện Chữ Viết tay - Trang Chủ")
        self.geometry("1000x700")
        self.configure(bg="#EFEFEF")

        # --- STYLE NOTEBOOK ---
        style = ttk.Style()
        style.theme_use('clam')  # Chọn theme cơ bản dễ tùy chỉnh
        style.configure('TNotebook', background='#2C3E50', borderwidth=0)
        style.configure('TNotebook.Tab', background='#34495E', foreground='white',
                        padding=[20, 10], font=('Helvetica', 12, 'bold'))
        style.map('TNotebook.Tab',
                  background=[('selected', '#1ABC9C')],
                  foreground=[('selected', 'white')])

        # --- Notebook Tabs ---
        notebook = ttk.Notebook(self, style='TNotebook')
        notebook.pack(fill="both", expand=True)

        # Tab ký tự
        frame_char = tk.Frame(notebook, bg="#fafafa")
        notebook.add(frame_char, text="Nhận diện ký tự")
        self.char_gui = DrawingApp(frame_char)
        self.char_gui.pack(fill="both", expand=True)

        # Tab chuỗi
        frame_string = tk.Frame(notebook, bg="#fafafa")
        notebook.add(frame_string, text="Nhận diện chuỗi")
        self.string_gui = DrawingStringApp(frame_string)
        self.string_gui.pack(fill="both", expand=True)


if __name__ == "__main__":
    app = MainGUI()
    app.mainloop()
