import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import io
from typing import Dict, Union, List
import pandas as pd
import os
import sys
import traceback
from typing import Tuple


def generate_plot_image(df: pd.DataFrame, spec: Dict) -> bytes:
    """Generate a matplotlib/seaborn plot from a spec and return PNG bytes.

    Extended spec format (JSON-like dict):
    {
      "kind": str,  # Type of plot to create. Supported types:
                    # Basic: "line", "bar", "scatter", "hist", "box"
                    # Additional: "pie", "donut", "area", "violin", "heatmap", "kde"
                    # Multiple: "bar+line" (combination plots)
      "x": str,     # Column for x-axis (optional for pie/donut/hist)
      "y": str,     # Column for y-axis (optional for hist)
      "values": str,  # Values for pie/donut charts
      "labels": str,  # Labels for pie/donut/categorical charts
      "color": str,   # Column for color/hue variation
      "agg": str,     # Aggregation: "sum", "mean", "count", "median", "min", "max"
      "subplots": List[str],  # For multiple plots (e.g., ["sales", "profit"])
      "orientation": str,  # "v" (vertical) or "h" (horizontal)
      "style": str,   # Plot style: "whitegrid", "darkgrid", "white", etc.
      "title": str,   # Plot title
      "palette": str, # Color palette name
      "stacked": bool,  # For bar/area charts
      "percentage": bool,  # For pie/bar charts (normalize to 100%)
      "smooth": bool,    # Add trendline for scatter plots
      "size": str,      # Column for point/bubble size in scatter plots
    }
    """
    kind = spec.get("kind", "line")
    x = spec.get("x")
    y = spec.get("y")
    color = spec.get("color")
    title = spec.get("title")

    plt.close('all')
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.set(style="whitegrid")

    # Basic aggregation handling
    if spec.get("agg") and x and y:
        if spec["agg"] == "sum":
            df_plot = df.groupby(x)[y].sum().reset_index()
            x = df_plot.columns[0]
            y = df_plot.columns[1]
        elif spec["agg"] == "mean":
            df_plot = df.groupby(x)[y].mean().reset_index()
            x = df_plot.columns[0]
            y = df_plot.columns[1]
        elif spec["agg"] == "count":
            df_plot = df.groupby(x).size().reset_index(name='count')
            x = df_plot.columns[0]
            y = 'count'
        else:
            df_plot = df
    else:
        df_plot = df

    # Set style
    style = spec.get("style", "whitegrid")
    sns.set_style(style)
    
    # Set color palette if specified
    if spec.get("palette"):
        sns.set_palette(spec["palette"])
    
    # Handle orientation
    orientation = spec.get("orientation", "v")
    orient_map = {"v": "y", "h": "x"}
    orient = orient_map.get(orientation, "y")

    # Create plot types
    try:
        if kind == "pie" or kind == "donut":
            # Get category column (labels) and value column
            category_col = spec.get("labels") or x
            value_col = spec.get("values") or y

            if category_col:
                # If only category is provided, count occurrences
                if not value_col:
                    data = df_plot[category_col].value_counts()
                # If both category and value are provided, sum values by category
                else:
                    data = df_plot.groupby(category_col)[value_col].sum()

                # Convert to percentages if requested
                if spec.get("percentage", True):  # Default to percentage for pie charts
                    data = data / data.sum() * 100
                    fmt = '%1.1f%%'
                else:
                    fmt = '%1.0f'

                # Create the pie chart
                patches, texts, autotexts = ax.pie(
                    data,
                    labels=data.index,
                    autopct=fmt,
                    pctdistance=0.75,
                    startangle=90  # Start at top
                )

                # Make it a donut if requested
                if kind == "donut":
                    centre_circle = plt.Circle((0,0), 0.60, fc='white')
                    ax.add_artist(centre_circle)

                # Style the text
                plt.setp(autotexts, size=8, weight="bold")
                plt.setp(texts, size=9)
                ax.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle
        
        elif kind == "bar":
            if spec.get("stacked", False) and color:
                df_pivot = df_plot.pivot(index=x, columns=color, values=y)
                df_pivot.plot(kind='bar', stacked=True, ax=ax)
            else:
                sns.barplot(data=df_plot, x=x, y=y, hue=color, ax=ax)

        elif kind == "line":
            sns.lineplot(data=df_plot, x=x, y=y, hue=color, ax=ax)
            if spec.get("smooth", False):
                # Add trend line
                z = np.polyfit(df_plot[x].astype(float), df_plot[y].astype(float), 1)
                p = np.poly1d(z)
                ax.plot(df_plot[x], p(df_plot[x].astype(float)), "r--", alpha=0.8)

        elif kind == "scatter":
            if spec.get("size"):
                sizes = df_plot[spec["size"]] * 100  # Scale the sizes
                sns.scatterplot(data=df_plot, x=x, y=y, hue=color, size=spec["size"], sizes=(20, 200), ax=ax)
            else:
                sns.scatterplot(data=df_plot, x=x, y=y, hue=color, ax=ax)
            if spec.get("smooth", False):
                sns.regplot(data=df_plot, x=x, y=y, scatter=False, ax=ax, color='red', line_kws={'linestyle': '--'})

        elif kind == "area":
            if spec.get("stacked", False) and color:
                df_pivot = df_plot.pivot(index=x, columns=color, values=y)
                df_pivot.plot(kind='area', stacked=True, ax=ax)
            else:
                df_plot.plot(x=x, y=y, kind='area', ax=ax)

        elif kind == "hist":
            target = x or y
            sns.histplot(data=df_plot, x=target, hue=color, ax=ax, kde=spec.get("smooth", False))

        elif kind == "box":
            sns.boxplot(data=df_plot, x=x, y=y, hue=color, ax=ax)

        elif kind == "violin":
            sns.violinplot(data=df_plot, x=x, y=y, hue=color, ax=ax)

        elif kind == "kde":
            sns.kdeplot(data=df_plot, x=x, y=y, hue=color, ax=ax)

        elif kind == "heatmap":
            if x and y:
                pivot_table = pd.pivot_table(
                    df_plot, 
                    values=spec.get("values", df_plot.columns[0]),
                    index=y,
                    columns=x,
                    aggfunc=spec.get("agg", "mean")
                )
                sns.heatmap(pivot_table, ax=ax, annot=True, fmt=".2f", cmap=spec.get("palette", "YlOrRd"))

        elif "+" in kind:
            # Combination plots (e.g., "bar+line")
            kinds = kind.split("+")
            if len(kinds) == 2 and kinds[0] == "bar" and kinds[1] == "line":
                # Create bar plot
                sns.barplot(data=df_plot, x=x, y=y, ax=ax, alpha=0.5)
                # Add line plot on secondary y-axis
                ax2 = ax.twinx()
                if spec.get("subplots") and len(spec["subplots"]) > 1:
                    sns.lineplot(data=df_plot, x=x, y=spec["subplots"][1], ax=ax2, color='red')
                    ax2.set_ylabel(spec["subplots"][1])
        
        else:
            # fallback: try line
            sns.lineplot(data=df_plot, x=x, y=y, hue=color, ax=ax)
    except Exception as e:
        # If plotting failed, put error text into the image
        ax.clear()
        ax.text(0.5, 0.5, f"Plotting error: {e}", ha='center', va='center')

    if title:
        ax.set_title(title)

    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format='png')
    buf.seek(0)
    return buf.read()


def execute_generated_code(code: str, data_rel_path: str, output_rel_path: str) -> Tuple[bytes, str]:
    """Execute LLM-generated plotting code safely-ish and return (image_bytes, combined_stdout_stderr).

    The code is executed with pre-imported pandas, matplotlib, seaborn and numpy available as pd, plt, sns, np.
    Two variables are provided in globals: DATA_PATH and OUTPUT_PATH (strings, relative paths).

    The function captures stdout/stderr and returns them along with the PNG bytes written to OUTPUT_PATH.
    If execution fails or the output file is not produced, an informative PNG containing the error will be returned.
    """
    # Get repository root (parent of src/)
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    
    # Ensure output directory exists (relative to repo root)
    out_dir = os.path.join(repo_root, os.path.dirname(output_rel_path))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    # Save current directory to restore it later
    old_cwd = os.getcwd()
    
    # Change to repo root so relative paths work
    os.chdir(repo_root)
    
    # Prepare globals for exec
    exec_globals = {
        "pd": pd,
        "plt": plt,
        "sns": sns,
        "np": np,
        "DATA_PATH": data_rel_path,
        "OUTPUT_PATH": output_rel_path,
        "__name__": "__main__",
    }

    # Limit builtins a little by providing common safe builtins only
    safe_builtins = {
        'True': True, 'False': False, 'None': None,
        'len': len, 'range': range, 'min': min, 'max': max, 'sum': sum,
        'print': print, 'enumerate': enumerate, 'zip': zip, 'map': map, 'list': list, 'dict': dict,
        '__import__': __import__, 'dir': dir, 'getattr': getattr, 'hasattr': hasattr,
        'isinstance': isinstance, 'int': int, 'float': float, 'str': str, 'bool': bool,
        'tuple': tuple, 'set': set, 'abs': abs, 'round': round, 'sorted': sorted,
    }
    exec_globals['__builtins__'] = safe_builtins

    old_stdout = sys.stdout
    old_stderr = sys.stderr
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    try:
        sys.stdout = out_buf
        sys.stderr = err_buf
        # Execute the provided code
        compiled = compile(code, '<generated_code>', 'exec')
        exec(compiled, exec_globals)
    except Exception:
        # Capture traceback
        traceback.print_exc(file=err_buf)
    finally:
        # Restore original stdout/stderr
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        # Restore original working directory
        os.chdir(old_cwd)

    combined = out_buf.getvalue() + "\n" + err_buf.getvalue()

    # If OUTPUT_PATH was created, read its bytes
    if os.path.exists(output_rel_path):
        try:
            with open(output_rel_path, 'rb') as f:
                img = f.read()
            return img, combined
        except Exception as e:
            # Could not read the generated file
            combined += f"\nFailed to read output file: {e}\n"

    # If we reach here, create an error image with the logs
    try:
        plt.close('all')
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.01, 0.99, 'Execution logs and errors:', va='top', ha='left', fontsize=10, family='monospace')
        wrapped = combined if combined else 'No output produced.'
        ax.text(0.01, 0.85, wrapped, va='top', ha='left', fontsize=8, family='monospace')
        ax.axis('off')
        buf = io.BytesIO()
        fig.tight_layout()
        fig.savefig(buf, format='png')
        buf.seek(0)
        return buf.read(), combined
    except Exception as e:
        # As a last resort return empty bytes and the combined logs
        combined += f"\nAdditionally failed to create error image: {e}\n"
        return b"", combined
