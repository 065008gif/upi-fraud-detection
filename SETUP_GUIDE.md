# 🛡️ UPI Fraud Detection — ANN Dashboard
## Complete VS Code Setup Guide (Beginner Friendly)

---

## 📋 WHAT YOU NEED BEFORE STARTING
- Your Kaggle dataset CSV downloaded to your computer
- VS Code installed (download from https://code.visualstudio.com/)
- Python installed (download from https://www.python.org/downloads/ — choose Python 3.10 or 3.11)

---

## 🪟 STEP 1 — Open Your Project Folder in VS Code

1. Create a new folder anywhere on your computer, e.g.:
   - `C:\Users\YourName\Desktop\upi-fraud-dashboard\`
2. Copy the files **app.py** and **requirements.txt** into that folder
3. Open VS Code
4. Click **File → Open Folder** → select the folder you just created
5. You should see `app.py` and `requirements.txt` in the left panel (Explorer)

---

## 💻 STEP 2 — Open the Terminal in VS Code

1. In VS Code, press: **Ctrl + `` ` ``** (that's Ctrl + backtick)
   OR go to **Terminal → New Terminal** from the top menu
2. A terminal (black window) appears at the bottom of VS Code
3. Make sure it says your folder path, like: `C:\Users\YourName\Desktop\upi-fraud-dashboard>`

---

## 🐍 STEP 3 — Create a Virtual Environment

Type this in the terminal (press Enter after each line):

```bash
python -m venv venv
```

Then activate it:

**On Windows:**
```bash
venv\Scripts\activate
```

**On Mac/Linux:**
```bash
source venv/bin/activate
```

✅ You'll know it worked when you see `(venv)` at the start of the terminal line.

---

## 📦 STEP 4 — Install All Libraries

With `(venv)` active, type:

```bash
pip install -r requirements.txt
```

⏳ This will take 3–10 minutes. TensorFlow is large. Just wait — you'll see a lot of text scrolling.

---

## 📂 STEP 5 — Add Your Dataset

1. Find your downloaded Kaggle CSV file (it's named something like `PS_20174392719_1491204439457_log.csv`)
2. Copy/paste that CSV file into your project folder (same folder as `app.py`)
3. Your folder should now look like:
   ```
   upi-fraud-dashboard/
   ├── app.py
   ├── requirements.txt
   ├── PS_20174392719_1491204439457_log.csv   ← your dataset here
   └── venv/
   ```

---

## 🚀 STEP 6 — Run the Dashboard

In the terminal (make sure `(venv)` is still active), type:

```bash
streamlit run app.py
```

✅ Your browser will automatically open at **http://localhost:8501**
You'll see the dashboard! 🎉

---

## 🎮 HOW TO USE THE DASHBOARD

### Step A — Load Data
1. Click the **"📊 Data Explorer"** tab
2. In the sidebar, the CSV path field should already say the filename — if your CSV is in the same folder, just leave it as is
   - If it's somewhere else, paste the FULL path, e.g.: `C:\Users\YourName\Downloads\PS_20174392719_1491204439457_log.csv`
3. Click **"🔍 Load & Explore Data"**
4. Explore the charts!

### Step B — Design Your ANN
1. Click the **"🧠 Architecture"** tab to see your network design
2. In the **left sidebar**, change hyperparameters:
   - **Hidden Layers**: How many layers (1–6)
   - **Neurons per layer**: Size of each layer
   - **Activation**: relu, tanh, sigmoid, elu, selu
   - **Batch Normalization**: Helps training stability
   - **Dropout Rate**: Prevents overfitting
   - **Optimizer**: adam, rmsprop, sgd, adamax
   - **Learning Rate**: How fast the model learns
   - **Epochs**: Training iterations
   - **Batch Size**: Samples per update
   - **Fraud Class Weight**: Higher = model focuses more on detecting fraud

### Step C — Train
1. Click the **"⚡ Train & Monitor"** tab
2. Press **"⚡ TRAIN MODEL"** in the sidebar
3. Watch the live training progress bar and loss/accuracy curves update in real time!

### Step D — Evaluate
1. After training, click **"📈 Results & Metrics"**
2. See: Accuracy, ROC-AUC, Confusion Matrix, ROC Curve, Precision-Recall Curve
3. Check **Fraud Recall** — this tells you how many actual frauds the model caught

---

## 🔑 KEY METRICS TO WATCH (Fraud Detection)

| Metric | What it means | Good value |
|--------|--------------|------------|
| **Fraud Recall** | % of real frauds caught | > 70% |
| **Fraud Precision** | % of flagged = actual fraud | > 60% |
| **ROC-AUC** | Overall discrimination ability | > 0.90 |
| **F1-Score (Fraud)** | Balance of precision & recall | > 0.65 |

> ⚠️ **Important**: Because fraud is rare (~1%), even a model that predicts "no fraud" always gets 99% accuracy. Focus on **Recall** and **AUC**, not Accuracy!

---

## 🧪 SUGGESTED HYPERPARAMETER EXPERIMENTS

| Experiment | Settings |
|-----------|---------|
| **Baseline** | 3 layers [128,64,32], relu, adam, lr=0.001, 20 epochs |
| **Deep** | 5 layers [256,128,64,32,16], relu, adam, lr=0.001 |
| **Regularized** | 3 layers, dropout=0.5, batchnorm=ON |
| **High fraud weight** | class_weight=50, recall should go up |
| **Different optimizer** | Try rmsprop or adamax |

---

## 🛑 TROUBLESHOOTING

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |
| File not found error | Paste the FULL path to your CSV in the sidebar |
| Port already in use | Run `streamlit run app.py --server.port 8502` |
| TensorFlow warnings | Normal — just ignore them |
| Dashboard very slow | Reduce epochs to 10 and batch_size to 256 |
| `(venv)` not showing | Run `venv\Scripts\activate` again |

---

## 📁 FINAL FOLDER STRUCTURE
```
upi-fraud-dashboard/
├── app.py                                      ← main dashboard
├── requirements.txt                            ← library list
├── PS_20174392719_1491204439457_log.csv        ← your dataset
├── SETUP_GUIDE.md                              ← this file
└── venv/                                       ← Python environment (don't touch)
```

---

*Built with ❤️ using Streamlit, TensorFlow, and Plotly*
