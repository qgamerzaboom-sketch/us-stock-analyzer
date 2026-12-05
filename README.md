# 📈 US Stock Analyzer

เว็บแอปวิเคราะห์หุ้นสหรัฐฯ แบบครบวงจร พัฒนาด้วย **Python + Streamlit + Plotly + yfinance + Google Gemini AI**

## ฟีเจอร์หลัก
1. **📊 กราฟเทคนิค & ข้อมูลหุ้น**: กราฟแท่งเทียนพร้อมอินดิเคเตอร์ EMA 20/50/200, Volume (ย่อหน่วย K/M/B), RSI (14), MACD (12, 26, 9), เป้าหมายราคานักวิเคราะห์ (Low/Mean/High), วันประกาศงบถัดไป, ข่าวล่าสุด 5 ข่าว และ **AI วิเคราะห์หุ้นด้วย Gemini**
2. **📑 งบการเงินย้อนหลัง (Financials)**: รายปี/รายไตรมาส ครบทั้ง Revenue, Net Income, Net Margin, EPS, P/E ย้อนหลัง, Free Cash Flow และ Debt-to-Equity พร้อมส่งออก CSV/Excel
3. **🔎 Watchlist Scanner**: สแกนหุ้นในลิสต์ประจำทั้งหมดในตารางเดียว (ราคา, %Change, Volume, RSI, แนวโน้ม EMA, % จาก 52W High) พร้อมไฮไลต์สี
4. **💼 พอร์ตและบริหารความเสี่ยง (Portfolio & Risk)**: บันทึกหุ้นที่ถือลง `portfolio.csv` อัตโนมัติ พร้อมคำนวณกำไร/ขาดทุน, กราฟ Pie Chart สัดส่วนพอร์ต และเครื่องมือคำนวณ Position Sizing & Risk/Reward Ratio
5. **🧪 ทดสอบกลยุทธ์ (Backtester)**: จำลองกลยุทธ์ EMA Crossover, RSI Mean Reversion และ MACD Crossover พร้อม Equity Curve เทียบ Buy & Hold, จุดซื้อ/ขาย และ Trade Log
6. **📐 Correlation & Monte Carlo**: Correlation Heatmap ย้อนหลัง 1 ปี วิเคราะห์ความเสี่ยงกระจุกตัว และ Monte Carlo Simulation (Geometric Brownian Motion) 1–5 ปี
7. **📓 บันทึกการเทรด (Trading Journal)**: จดบันทึกการซื้อ-ขาย เหตุผล และบทเรียนลง `trading_journal.csv` พร้อมตัวกรองค้นหาและปุ่มส่งออก CSV/Excel (`.xlsx`)

---

## โครงสร้างไฟล์โปรเจกต์
```text
us-stock-analyzer/
├── app.py                   # ไฟล์หลักของเว็บแอป Streamlit
├── data_service.py          # ดึงข้อมูลราคา, อินดิเคเตอร์, งบการเงิน, ข่าว และ Watchlist Scanner
├── charts.py                # สร้างกราฟ Plotly ทั้งหมด
├── portfolio_service.py     # จัดการพอร์ต (portfolio.csv) และดึงราคาล่าสุด
├── backtest_service.py      # เครื่องมือจำลองกลยุทธ์ย้อนหลัง (Backtester)
├── quant_service.py         # คำนวณ Correlation Matrix และ Monte Carlo (GBM)
├── ai_service.py            # เชื่อมต่อ Google Gemini API (google-genai)
├── journal_service.py       # จัดการ Trading Journal (trading_journal.csv) และส่งออก CSV/Excel
├── requirements.txt         # รายการไลบรารีสำหรับติดตั้งบน Linux / Windows / macOS
├── .gitignore               # ไฟล์ที่ไม่อัปโหลดขึ้น GitHub (.venv, secrets, ข้อมูลส่วนตัว)
└── .streamlit/
    └── config.toml          # ตั้งค่าธีม Dark Mode
```

---

## วิธีรันบนเครื่องตัวเอง (Local)

```bash
# 1. สร้างและเปิดใช้งาน virtual environment
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

# 2. ติดตั้งไลบรารีที่จำเป็น
pip install -r requirements.txt

# 3. (ไม่บังคับ) ตั้งค่า Gemini API Key ผ่าน Environment Variable
# Windows PowerShell:
$env:GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
# macOS / Linux:
export GEMINI_API_KEY="YOUR_GEMINI_API_KEY"

# 4. รันเว็บแอป
streamlit run app.py
```

---

## ขั้นตอนการอัปโหลดโค้ดขึ้น GitHub

1. สมัครหรือเข้าสู่ระบบที่ [GitHub](https://github.com)
2. คลิกปุ่ม **`+` (มุมขวาบน) → New repository**
   - ตั้งชื่อ เช่น `us-stock-analyzer`
   - เลือก **Public** (หรือ Private ก็ได้ Streamlit Cloud รองรับทั้งคู่)
   - **ไม่ต้อง** ติ๊กเลือก Add a README หรือ .gitignore (เพราะเรามีในโฟลเดอร์แล้ว)
   - กด **Create repository**
3. เปิด Terminal / PowerShell ในโฟลเดอร์โปรเจกต์ แล้วรันคำสั่งต่อไปนี้ทีละบรรทัด:

```bash
git init
git add .
git commit -m "Initial commit: US Stock Analyzer"
git branch -M main
git remote add origin https://github.com/<USERNAME_ของคุณ>/us-stock-analyzer.git
git push -u origin main
```

> **ตรวจสอบความปลอดภัย:** ไฟล์ `.gitignore` ได้กัน `.venv/`, `.env`, `.streamlit/secrets.toml`, `portfolio.csv` และ `trading_journal.csv` ออกไว้ให้แล้ว เพื่อไม่ให้ข้อมูลส่วนตัวหรือ API Key หลุดขึ้น GitHub

---

## ขั้นตอนการ Deploy ขึ้น Streamlit Community Cloud

1. ไปที่ [Streamlit Community Cloud](https://share.streamlit.io) และเข้าสู่ระบบด้วยบัญชี **GitHub** ของคุณ
2. กดปุ่ม **Create app** (หรือ **New app**) → เลือก **Deploy a public app from GitHub** (หรือ **Yup, I have an app**)
3. กรอกข้อมูล Repository:
   - **Repository**: เลือก `<USERNAME_ของคุณ>/us-stock-analyzer`
   - **Branch**: `main`
   - **Main file path**: `app.py`
4. กด **Advanced settings...** (หรือไปตั้งค่าภายหลังก็ได้)
   - เลือก Python version เป็น **3.11** หรือ **3.12** (แนะนำให้ใช้เวอร์ชันเสถียรบน Linux)
   - ในช่อง **Secrets** วางรหัส Gemini API Key ในรูปแบบ TOML ดังนี้:
     ```toml
     GEMINI_API_KEY = "AIzaSyXXXXXXXXXXXXXXXXXXXXXXXXXXXX"
     ```
5. กด **Deploy!** แล้วรอระบบติดตั้งไลบรารีจาก `requirements.txt` ประมาณ 1–3 นาที เว็บแอปก็จะพร้อมใช้งานผ่านลิงก์ `https://<ชื่อแอป>.streamlit.app` ทันที

---

## วิธีตั้งค่าหรือแก้ไข `GEMINI_API_KEY` ภายหลังบน Streamlit Cloud

1. เข้าหน้า Dashboard ของ [share.streamlit.io](https://share.streamlit.io)
2. กดปุ่มจุดสามจุด **`⋮`** ด้านขวาของแอป `us-stock-analyzer` → เลือก **Settings**
3. ไปที่แท็บ **Secrets**
4. วางหรือแก้ไขข้อความต่อไปนี้ (ต้องมีเครื่องหมายคำพูดครอบ Key):
   ```toml
   GEMINI_API_KEY = "ใส่_API_KEY_ของคุณที่นี่"
   ```
5. กด **Save** แอปจะรีสตาร์ตอัตโนมัติ และในแถบ Sidebar จะขึ้นสถานะ `🟢 พร้อมใช้งาน AI (Key จาก: st.secrets)` ทันทีโดยไม่ต้องกรอก Key ซ้ำทุกครั้ง

> ขอรับ Gemini API Key ฟรีได้ที่ [Google AI Studio](https://aistudio.google.com/apikey)

---

## ข้อควรทราบเมื่อใช้งานบน Streamlit Community Cloud

- ระบบไฟล์บน Streamlit Community Cloud เป็นแบบชั่วคราว (ephemeral) หากแอปเข้าสู่โหมดหลับหรือรีสตาร์ต ไฟล์ `portfolio.csv` และ `trading_journal.csv` ที่บันทึกไว้บนคลาวด์อาจถูกรีเซ็ตได้
- แนะนำให้กดปุ่ม **📥 ดาวน์โหลด CSV** หรือ **📊 ดาวน์โหลด Excel (.xlsx)** เพื่อสำรองข้อมูลพอร์ตและ Trading Journal เก็บไว้เป็นระยะครับ
- ข้อมูลและบทวิเคราะห์จาก AI ในแอปนี้มีไว้เพื่อการศึกษาเท่านั้น **ไม่ใช่คำแนะนำการลงทุน (Not Financial Advice)**
