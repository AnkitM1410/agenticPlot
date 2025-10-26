import streamlit as st
import pandas as pd
from io import BytesIO
from dotenv import load_dotenv
import os

from data_loader import load_table, summarize_dataframe
from llm_nvidia import NvidiaLLM
from agent import PlotAgent
from plotter import generate_plot_image

load_dotenv()

st.set_page_config(page_title="agenticPlot", layout="wide")

st.title("agenticPlot — Natural Language Plotting")

uploaded = st.file_uploader("Upload a table (CSV, Excel, JSON, Parquet)", type=['csv','xlsx','xls','json','parquet'])

if uploaded is not None:
    try:
        # Streamlit gives a BytesIO-like object
        df, fmt = load_table(uploaded, uploaded.name)
        st.success(f"Loaded {uploaded.name} as {fmt}, shape={df.shape}")
        st.dataframe(summarize_dataframe(df, n=10))

        # show columns
        cols = df.columns.tolist()
        st.sidebar.header("Data columns")
        st.sidebar.write(cols)

        st.header("Describe the plot you want")
        user_request = st.text_area("Natural language instruction", value="Plot sales by month as a bar chart showing total sales.")

        if st.button("Generate plot"):
            # Build agent
            llm = NvidiaLLM()
            agent = PlotAgent(llm=llm)
            with st.spinner("Asking LLM to create plot spec..."):
                try:
                    spec = agent.parse_plot_spec(user_request, cols)
                    st.write("Spec:", spec)
                except Exception as e:
                    st.error(f"Failed to parse spec: {e}")
                    spec = {"kind": "line"}

            with st.spinner("Rendering plot..."):
                try:
                    img_bytes = generate_plot_image(df, spec)
                    st.image(img_bytes, use_container_width=True)
                except Exception as e:
                    st.error(f"Failed to render plot: {e}")
    except Exception as e:
        st.error(f"Failed to load file: {e}")
else:
    st.info("Upload a sample file to get started. Try a CSV with numeric columns and a date or category column.")
