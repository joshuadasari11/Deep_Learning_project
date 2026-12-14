"""
DocVQA Demo App - runs on your own laptop
-----------------------------------------
Upload a picture, PDF or Word file, then:
  * Ask a question -> our trained LayoutLMv3 finds the answer on the page (with a red box)
                      if it is not confident, a small language model (Qwen2.5) answers instead
  * Summarize      -> the language model writes a short summary of the whole document

Start it with:   python app.py
Then open:       http://127.0.0.1:7860   (it opens by itself)
"""
import os
import shutil
import subprocess
import tempfile
import time

import fitz                      # PyMuPDF: reads PDF files
import gradio as gr
import pytesseract               # OCR: reads words from pictures
import torch
from PIL import Image, ImageDraw
from transformers import (AutoModelForCausalLM, AutoProcessor, AutoTokenizer,
                          LayoutLMv3ForQuestionAnswering)

# ======================= SETTINGS (change if needed) =======================
APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(APP_DIR, "layoutlmv3_docvqa_best")   # the unzipped trained model
LLM_NAME = "Qwen/Qwen2.5-1.5B-Instruct"                        # writes summaries / open answers
LLM_SMALL = "Qwen/Qwen2.5-0.5B-Instruct"                       # used if the big one does not fit
TESSERACT_EXE = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
SOFFICE_EXE = r"C:\Program Files\LibreOffice\program\soffice.exe"
MAX_PAGES = 20           # bigger files: only the first 20 pages are read
CONFIDENT = 0.30         # our model's answer is used when it is at least 30% sure
RENDER_DPI = 150         # picture quality for PDF pages
WIN_WORDS, WIN_STRIDE = 300, 200   # long pages are read in overlapping pieces of 300 words
IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
# ===========================================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float16 if DEVICE.type == "cuda" else torch.float32
if os.path.exists(TESSERACT_EXE):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_EXE

print(f"Device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
print("Loading our trained LayoutLMv3 model ...")
qa_proc = AutoProcessor.from_pretrained(MODEL_DIR, apply_ocr=False)
qa_model = LayoutLMv3ForQuestionAnswering.from_pretrained(MODEL_DIR).to(DEVICE, DTYPE).eval()
print("Ready.")

_llm = {}   # the language model is loaded only the first time it is needed


# ---------------------------------------------------------------- reading files
def _scale(v, size):
    return int(min(max(v / size, 0.0), 1.0) * 1000)


def ocr_page(img):
    """Read words + pixel boxes from a picture with Tesseract."""
    data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
    words, boxes = [], []
    for t, l, tp, w, h, conf in zip(data["text"], data["left"], data["top"],
                                     data["width"], data["height"], data["conf"]):
        t = str(t).strip()
        if t and float(conf) >= 0:
            words.append(t)
            boxes.append((l, tp, l + w, tp + h))
    return words, boxes


def make_page(img, words, boxes, method):
    W, H = img.size
    norm = [[_scale(b[0], W), _scale(b[1], H), _scale(b[2], W), _scale(b[3], H)] for b in boxes]
    return {"image": img, "words": words, "boxes_px": boxes, "boxes_norm": norm, "method": method}


def read_pdf(path):
    pages = []
    doc = fitz.open(path)
    zoom = RENDER_DPI / 72
    for i, page in enumerate(doc):
        if i >= MAX_PAGES:
            break
        pix = page.get_pixmap(dpi=RENDER_DPI)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        pdf_words = page.get_text("words", sort=True)      # built-in text (computer-made PDF)
        if len(pdf_words) >= 3:
            words = [w[4] for w in pdf_words]
            boxes = [(w[0] * zoom, w[1] * zoom, w[2] * zoom, w[3] * zoom) for w in pdf_words]
            pages.append(make_page(img, words, boxes, "built-in text"))
        else:                                               # scanned page -> OCR
            words, boxes = ocr_page(img)
            pages.append(make_page(img, words, boxes, "OCR"))
    total = len(doc)
    doc.close()
    return pages, total


def word_to_pdf(path, out_dir):
    if not os.path.exists(SOFFICE_EXE):
        raise gr.Error("LibreOffice is not installed, so Word files can't be read. "
                       "Install it, or save the Word file as PDF and upload that.")
    subprocess.run([SOFFICE_EXE, "--headless", "--convert-to", "pdf", "--outdir", out_dir, path],
                   check=True, capture_output=True, timeout=180)
    pdf = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0] + ".pdf")
    if not os.path.exists(pdf):
        raise gr.Error("Converting the Word file to PDF failed.")
    return pdf


def load_document(file):
    if file is None:
        return None, "Upload a file to start.", None
    path = file if isinstance(file, str) else file.name
    ext = os.path.splitext(path)[1].lower()
    t0 = time.time()
    if ext in IMAGE_TYPES:
        if shutil.which(pytesseract.pytesseract.tesseract_cmd) is None and not os.path.exists(TESSERACT_EXE):
            raise gr.Error("Tesseract OCR is not installed. See the setup steps.")
        img = Image.open(path).convert("RGB")
        words, boxes = ocr_page(img)
        pages, total = [make_page(img, words, boxes, "OCR")], 1
    elif ext == ".pdf":
        pages, total = read_pdf(path)
    elif ext in (".docx", ".doc"):
        with tempfile.TemporaryDirectory() as tmp:
            pages, total = read_pdf(word_to_pdf(path, tmp))
    else:
        raise gr.Error(f"File type {ext} is not supported. Use an image, PDF or Word file.")

    n_ocr = sum(p["method"] == "OCR" for p in pages)
    msg = (f"Read **{len(pages)} page(s)** in {time.time() - t0:.1f} s "
           f"({len(pages) - n_ocr} with built-in text, {n_ocr} with OCR).")
    if total > len(pages):
        msg += f" The file has {total} pages; only the first {MAX_PAGES} were read."
    if not any(p["words"] for p in pages):
        msg += " No text was found. Try a clearer picture."
    return pages, msg, pages[0]["image"] if pages else None


# ------------------------------------------------- our trained model: find answer
@torch.no_grad()
def best_answer_in_page(page, question, top_k=20, max_ans_tokens=30):
    words, norm = page["words"], page["boxes_norm"]
    if not words:
        return None
    starts = [0]
    while starts[-1] + WIN_WORDS < len(words):
        starts.append(starts[-1] + WIN_STRIDE)
    best = None
    for st in starts:
        w, b = words[st:st + WIN_WORDS], norm[st:st + WIN_WORDS]
        enc = qa_proc(page["image"], question, w, boxes=b, truncation="only_second",
                      max_length=512, return_tensors="pt")
        wid = [x if (s == 1 and x is not None) else -1
               for x, s in zip(enc.word_ids(0), enc.sequence_ids(0))]
        inputs = {k: enc[k].to(DEVICE) for k in ["input_ids", "attention_mask", "bbox"]}
        inputs["pixel_values"] = enc["pixel_values"].to(DEVICE, DTYPE)
        out = qa_model(**inputs)
        n = len(wid)                                 # keep only text scores (not picture squares)
        mask = torch.tensor([x >= 0 for x in wid])
        s_log = out.start_logits[0, :n].float().cpu().masked_fill(~mask, -1e4)
        e_log = out.end_logits[0, :n].float().cpu().masked_fill(~mask, -1e4)
        ps, pe = torch.softmax(s_log, 0), torch.softmax(e_log, 0)
        for s in torch.topk(s_log, min(top_k, n)).indices.tolist():
            for e in torch.topk(e_log, min(top_k, n)).indices.tolist():
                if s <= e < s + max_ans_tokens and wid[s] >= 0 and wid[e] >= 0:
                    conf = (ps[s] * pe[e]).item()
                    if best is None or conf > best["conf"]:
                        w0, w1 = st + wid[s], st + wid[e]
                        best = {"answer": " ".join(words[w0:w1 + 1]), "conf": conf, "w0": w0, "w1": w1}
    return best


def highlight(page, w0, w1):
    img = page["image"].copy()
    sel = page["boxes_px"][w0:w1 + 1]
    box = [min(b[0] for b in sel) - 6, min(b[1] for b in sel) - 6,
           max(b[2] for b in sel) + 6, max(b[3] for b in sel) + 6]
    ImageDraw.Draw(img).rectangle(box, outline="red", width=6)
    return img


# ----------------------------------------------- language model: write answers
def get_llm():
    if "model" in _llm:
        return _llm["tok"], _llm["model"]
    for name in (LLM_NAME, LLM_SMALL):
        try:
            print(f"Loading language model {name} (first time downloads it) ...")
            tok = AutoTokenizer.from_pretrained(name)
            try:
                model = AutoModelForCausalLM.from_pretrained(name, dtype=DTYPE)
            except TypeError:
                model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=DTYPE)
            model = model.to(DEVICE).eval()
            _llm.update(tok=tok, model=model, name=name)
            return tok, model
        except torch.cuda.OutOfMemoryError:
            print(f"{name} does not fit in GPU memory, trying a smaller one ...")
            torch.cuda.empty_cache()
    raise gr.Error("The language model does not fit in memory. Close other programs and try again.")


@torch.no_grad()
def llm_chat(system, user, max_new_tokens=300):
    tok, model = get_llm()
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(DEVICE)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def page_text(page, limit=4000):
    return " ".join(page["words"])[:limit]


# ------------------------------------------------------------------ app actions
def summarize(pages):
    if not pages:
        raise gr.Error("Upload and read a document first.")
    t0 = time.time()
    chunks, cur = [], ""
    for i, p in enumerate(pages, 1):                       # group pages into ~5000-character parts
        part = f"[Page {i}] {page_text(p)}\n"
        if cur and len(cur) + len(part) > 5000:
            chunks.append(cur); cur = ""
        cur += part
    if cur:
        chunks.append(cur)
    if not any(p["words"] for p in pages):
        return "No text was found in this document, so it can't be summarized."

    notes = [llm_chat("You summarize parts of a document. Use only the given text.",
                      f"Summarize this part in 3-5 short bullet points. Keep names, dates and amounts.\n\n{c}",
                      max_new_tokens=200) for c in chunks]
    if len(notes) == 1:
        summary = notes[0]
    else:
        summary = llm_chat("You combine notes into one clear summary. Use only the given notes.",
                           "Write one sentence saying what kind of document this is, then 4-6 bullet "
                           "points with the key facts.\n\n" + "\n\n".join(notes), max_new_tokens=300)
    return (f"### Summary\n\n{summary}\n\n---\n*Written by the helper language model "
            f"({_llm.get('name', LLM_NAME)}) in {time.time() - t0:.0f} s. Check important facts against the document.*")


def ask(pages, question):
    if not pages:
        raise gr.Error("Upload and read a document first.")
    if not question or not question.strip():
        raise gr.Error("Type a question first.")
    if "summar" in question.lower():
        return summarize(pages), gr.update()

    found = []
    for i, p in enumerate(pages):
        r = best_answer_in_page(p, question)
        if r:
            found.append((r["conf"], i, r))
    if not found:
        return "No text was found in this document.", None
    found.sort(key=lambda x: x[0], reverse=True)
    conf, i, r = found[0]

    if conf >= CONFIDENT:
        md = (f"### {r['answer']}\n\nFound on **page {i + 1}** by our trained LayoutLMv3 model "
              f"(confidence {conf:.0%}). The red box shows where it is.")
        return md, highlight(pages[i], r["w0"], r["w1"])

    top_pages = [j for _, j, _ in found[:3]]               # pages our model thought were most relevant
    context = "\n".join(f"[Page {j + 1}] {page_text(pages[j], 2000)}" for j in sorted(top_pages))
    answer = llm_chat("You answer questions about a document. Use only the document text. "
                      "If the answer is not in the text, say you could not find it. "
                      "Answer in 1-3 sentences.",
                      f"Document:\n{context}\n\nQuestion: {question}", max_new_tokens=150)
    md = (f"### {answer}\n\n*Written by the helper language model ({_llm.get('name', LLM_NAME)}), "
          f"because our model was not confident (its best guess was \"{r['answer']}\" on page {i + 1}, "
          f"{conf:.0%} sure). Check this answer against the document.*")
    return md, highlight(pages[i], r["w0"], r["w1"])


# ---------------------------------------------------------------------- the page
with gr.Blocks(title="Document Question Answering", theme=gr.themes.Soft(primary_hue="indigo")) as demo:
    gr.Markdown("# Document Question Answering\n"
                "Upload a picture, PDF or Word file. Ask a question about it, or get a summary.")
    pages_state = gr.State(None)
    with gr.Row():
        with gr.Column(scale=1):
            file_in = gr.File(label="Document (image, PDF or Word)", type="filepath",
                              file_types=list(IMAGE_TYPES) + [".pdf", ".docx", ".doc"])
            read_btn = gr.Button("Read document", variant="primary")
            status = gr.Markdown("Upload a file to start.")
            preview = gr.Image(label="Page", interactive=False)
        with gr.Column(scale=1):
            question = gr.Textbox(label="Your question", placeholder="What is the date of this letter?")
            with gr.Row():
                ask_btn = gr.Button("Get answer", variant="primary")
                sum_btn = gr.Button("Summarize document")
            gr.Examples([["What is the date?"], ["Who is this letter from?"],
                         ["What is the total amount?"], ["What is this document about?"]],
                        inputs=question, label="Example questions")
            answer_md = gr.Markdown()

    read_btn.click(load_document, inputs=file_in, outputs=[pages_state, status, preview])
    file_in.upload(load_document, inputs=file_in, outputs=[pages_state, status, preview])
    ask_btn.click(ask, inputs=[pages_state, question], outputs=[answer_md, preview])
    question.submit(ask, inputs=[pages_state, question], outputs=[answer_md, preview])
    sum_btn.click(summarize, inputs=pages_state, outputs=answer_md)

if __name__ == "__main__":
    demo.launch(inbrowser=True)
