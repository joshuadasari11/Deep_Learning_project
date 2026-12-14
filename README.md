# Document Visual Question Answering with LayoutLMv3

Ask a question about a scanned document page and get the answer, highlighted on the page.

This project fine-tunes Microsoft's **LayoutLMv3** on the **DocVQA** dataset. The model reads the words on a page, their positions and the page image together, and points at the words that answer the question. It also includes a desktop demo app that works with images, PDFs and Word files.

| Input | Question | Answer |
|---|---|---|
| A scanned 1993 business letter | "What is the date mentioned in this letter?" | `1/8/93` |

## Results

Validation set: 5,929 questions about documents the model never saw during training (split by document, 0 shared pages).

| Method | ANLS | Exact match |
|---|---|---|
| Text-only baseline (`deepset/roberta-base-squad2`, no fine-tuning) | 0.503 | 0.411 |
| **LayoutLMv3-base, fine-tuned (ours)** | **0.779** | **0.687** |
| Exact-match reference (always answering with the labeled span) | 0.821 | 0.836 |

- Our model answered **1,889** questions the baseline got wrong; the baseline beat it on only **250**. Most gains are on forms and tables, where answers sit next to their labels.
- Easiest question types: names (0.848), titles (0.840), dates (0.825). Hardest: "how many" (0.636), because counts are often not written on the page.
- Of the 0.221 ANLS lost, 0.116 comes from model mistakes, 0.085 from OCR spelling differences, and 0.020 from answers beyond the 512-token limit.

![Results chart](results/results_chart.png)

## How it works

1. **Split** the 39,463 questions by source document into 33,534 training and 5,929 validation questions.
2. **Read OCR:** take each word and its bounding box from the dataset's OCR files and scale the boxes to 0–1000.
3. **Label answers:** find each answer among the page words (found for 84% of questions); those 28,192 training questions are used for training.
4. **Fine-tune LayoutLMv3:** question + page words (up to 512 tokens), a box per token, and the page image (196 patches + 1). The model predicts where the answer starts and ends; only the 512 text positions are scored.
5. **Evaluate** with ANLS (the official DocVQA metric) and exact match.

### Training settings

| Setting | Value |
|---|---|
| Base model | `microsoft/layoutlmv3-base` |
| Epochs | 2 |
| Batch size | 8 × 2 gradient accumulation = 16 |
| Optimizer | AdamW, lr 3e-5, weight decay 0.01 |
| Schedule | 10% linear warm-up, then linear decay |
| Precision | fp16 mixed precision |
| Hardware | Kaggle, NVIDIA Tesla T4 (16 GB) |
| Training time | 120 minutes |

## Demo app

`app/app.py` is a Gradio app that runs locally with the trained model.

- Upload a **picture, PDF or Word file** (up to 20 pages).
- **Ask a question:** our model searches every page and returns the answer, its page number and a red box on the page. Long pages are read in overlapping windows.
- If our model is less than 30% confident, or you ask for a **summary**, a small helper language model (`Qwen/Qwen2.5-1.5B-Instruct`, or the 0.5B version if GPU memory is short) answers instead. The app always shows which model answered.

| File type | How it is read |
|---|---|
| PNG, JPG, TIFF, BMP, WEBP | Tesseract OCR |
| PDF made on a computer | Words and positions taken directly from the PDF |
| Scanned PDF | Each page rendered to an image, then OCR |
| Word (.docx, .doc) | Converted to PDF with LibreOffice, then as above |

## Repository structure

```
.
├── README.md
├── .gitignore
├── notebook/
│   └── docvqa_layoutlmv3.ipynb     # data prep, baseline, training, evaluation, error analysis
├── app/
│   ├── app.py                      # the demo app
│   └── requirements.txt
└── results/
    ├── results_chart.png           # baseline vs LayoutLMv3 vs reference
    └── error_examples.png          # mistakes: correct answer (green) vs prediction (red)
```

The trained model (469 MB) is **not** stored in this repository because GitHub does not accept files over 100 MB. Download it from: **[add your link here]**

## Running the demo

Tested on Windows 11 with an NVIDIA RTX 3050 and 8 GB RAM.

1. Install **Python 3.11**, **Tesseract OCR** (Windows installer from UB Mannheim, default folder), and **LibreOffice** (only for Word files).
2. Download the trained model and unzip it into `app/layoutlmv3_docvqa_best/` (so that `config.json` is directly inside it).
3. Install the libraries:

```bash
cd app
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install transformers==<the version used for training>
```

4. Start the app:

```bash
python app.py
```

The browser opens at `http://127.0.0.1:7860`. The first summary downloads the helper language model (about 3 GB); after that the app works offline.

## Reproducing the training

1. Open the notebook on Kaggle with the **docvqa_train** dataset attached, **GPU T4** as the accelerator, and **Internet** on.
2. Run all cells in order. Answer labeling takes about 10 minutes the first time; training takes about 2 hours.
3. The best model is saved to `/kaggle/working/layoutlmv3_docvqa_best` and zipped for download.

## Limitations

- The model can only return words written on the page, so it cannot count, calculate or answer yes/no questions.
- Answers beyond the 512-token window are missed in the reported evaluation (2.1% of validation questions).
- Results depend on OCR quality; the demo uses Tesseract, while training used the dataset's Microsoft OCR.
- Our validation set is a split of the DocVQA training data, so scores are not directly comparable with the official leaderboard.
- Trained only on English typed and printed business documents.

## Future work

- Fuzzy answer matching when labeling, to use near-matches such as OCR misspellings for training.
- Overlapping windows for long pages during training and evaluation.
- More epochs or `layoutlmv3-large`; an OCR-free model (Donut, Pix2Struct) for counting questions.

## Licenses and credits

- **DocVQA** dataset: Mathew, Karatzas and Jawahar, WACV 2021. Documents from the UCSF Industry Documents Library.
- **LayoutLMv3** (Huang et al., ACM MM 2022): weights released under **CC BY-NC-SA 4.0**, so this project and the trained model are for research and education only, not commercial use.
- **RoBERTa** baseline: `deepset/roberta-base-squad2`.
- **Qwen2.5** helper model: Qwen Team.
- Built with PyTorch, Hugging Face Transformers, Gradio, PyMuPDF and Tesseract.

## Team

[Add team member names]

[Add course name and institution]
