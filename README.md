# agenticPlot

An agentic AI project that uses LangChain and an NVIDIA LLM API to let users upload tabular data (CSV, Excel, JSON, Parquet) and generate plots from natural-language prompts. The app uses Streamlit for a quick frontend and matplotlib/seaborn for plotting.

## Features
- Upload CSV, Excel, JSON, Parquet files
- Natural language plotting requests (e.g., "Plot sales by month as a bar chart")
- Uses a small LangChain-based agent that calls an NVIDIA LLM API to convert NL to a plot spec
- Renders plots with matplotlib/seaborn and returns an image

## Setup
1. Create a virtual environment and activate it (PowerShell):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Copy `.env.sample` to `.env` and set your NVIDIA LLM API endpoint and key.

4. Run the Streamlit app:

```powershell
streamlit run src\agentic_plot\app_streamlit.py
```

## Notes
- The `NvidiaLLM` wrapper expects an environment variable `NVIDIA_API_KEY` and `NVIDIA_API_URL` in `.env`.
- The project includes a simple JSON-based spec format for plotting. The LLM is asked to emit a JSON object with `x`, `y`, `kind`, and optional `color`, `agg` and `title` fields.

## Extending
- Add more plot kinds
- Add caching and larger-file streaming
- Replace Streamlit with Gradio or a custom frontend
