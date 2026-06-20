# 📊 Benefits Case Analyst — AI-Powered Streamlit App

An interactive analytics app that uses **Groq LLM** to analyse employee benefits case management data and answer business questions in natural language — with auto-generated charts.

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add your Groq API key
Edit `.env`:
```
GROQ_API_KEY=your_actual_groq_api_key_here
```
Get a free key at → https://console.groq.com

### 3. Run the app
```bash
streamlit run app.py
```

---

## 🧠 Features

| Feature | Details |
|---|---|
| **File Upload** | Upload any CSV or Excel file — app auto-adapts |
| **KPI Cards** | Total cases, SLA miss rate, escalation rate, avg aging, open cases |
| **Overview Dashboard** | Volume trends, SLA split, agent perf, queue load, priority funnel, resolution breakdown, aging histogram, top clients |
| **Escalation Deep Dive** | By queue, priority, and client escalation rate |
| **Agent Performance** | Scatter plot (volume vs SLA), aging by agent, sortable table |
| **SLA Analysis** | Miss rate by order type, aging boxplots, monthly trend |
| **AI Chat** | Ask natural language questions → LLM answers + auto chart |
| **AI Auto-Insights** | One-click generation of 6 key business insights |
| **Global Filters** | Filter by client, queue, status, priority — all charts update |

---

## 💬 Example AI Questions

- *"Which agent has the highest SLA miss rate?"*
- *"Which clients are escalating the most?"*
- *"What is the trend of case volume over time?"*
- *"Which order types are missing SLA the most?"*
- *"Which queue has the worst aging days?"*

---

## 📁 Project Structure

```
benefits_analyst/
├── app.py              ← Main Streamlit application
├── requirements.txt    ← Python dependencies
├── .env                ← Your Groq API key (never commit this)
└── README.md
```

---

## 🔑 Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | Your Groq API key |

---

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **Charts**: Plotly
- **Data**: Pandas
- **LLM**: Groq (`llama-3.3-70b-versatile`)
- **Env**: python-dotenv
