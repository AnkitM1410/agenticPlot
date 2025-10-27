import streamlit as st
import pandas as pd
from io import BytesIO
from dotenv import load_dotenv
import os
import time

from data_loader import load_table, summarize_dataframe
from llm_nvidia import NvidiaLLM
from agent import PlotAgent
from plotter import generate_plot_image, execute_generated_code

load_dotenv()

st.set_page_config(page_title="agenticPlot", layout="wide")

st.title("agenticPlot — Natural Language Plotting")

uploaded = st.file_uploader("Upload a table (CSV, Excel, JSON, Parquet)", type=['csv','xlsx','xls','json','parquet'])

if uploaded is not None:
    try:
        # Save uploaded file into project-local user_data directory so generated code can reference it by relative path
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        user_data_dir = os.path.join(base_dir, 'user_data')
        outputs_dir = os.path.join(base_dir, 'outputs')
        os.makedirs(user_data_dir, exist_ok=True)
        os.makedirs(outputs_dir, exist_ok=True)

        # Streamlit gives a BytesIO-like object
        saved_path = os.path.join(user_data_dir, uploaded.name)
        with open(saved_path, 'wb') as f:
            f.write(uploaded.getvalue())

        df, fmt = load_table(saved_path, uploaded.name)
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
                    # We'll ask the LLM to generate executable Python code that will read the data from the
                    # relative path 'user_data/<filename>' and write the plot PNG to 'outputs/<file>.png'.
                    data_rel_path = os.path.join('user_data', uploaded.name)
                    output_name = f"plot_{int(time.time())}.png"
                    output_rel_path = os.path.join('outputs', output_name)

                    code = agent.parse_plot_code(user_request, cols, data_rel_path, output_rel_path)
                    st.subheader("Generated code")
                    st.code(code, language='python')
                except Exception as e:
                    st.error(f"Failed to generate code: {e}")
                    code = None

            with st.spinner("Rendering plot..."):
                try:
                    if code:
                        img_bytes, logs = execute_generated_code(code, data_rel_path, output_rel_path)
                        if img_bytes:
                            st.image(img_bytes, use_container_width=True)
                        if logs:
                            st.subheader("Execution logs")
                            st.text(logs)
                    else:
                        # fallback to original spec-driven plotting (if any)
                        st.error("No generated code available to execute.")
                except Exception as e:
                    st.error(f"Failed to run generated code: {e}")
    except Exception as e:
        st.error(f"Failed to load file: {e}")
else:
    st.info("Upload a sample file to get started. Try a CSV with numeric columns and a date or category column.")
