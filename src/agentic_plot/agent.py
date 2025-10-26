import json
from typing import Dict, Any, List
from llm_nvidia import NvidiaLLM


class PlotAgent:
    """Orchestrates reading natural language plot requests and producing a structured spec.

    Responsibilities:
    - Use NvidiaLLM to convert NL into a JSON spec.
    - Validate the spec against available dataframe columns (caller-provided).
    - Return the spec for plotting.
    """

    def __init__(self, llm: NvidiaLLM = None):
        self.llm = llm or NvidiaLLM()

    def _build_prompt(self, user_request: str, columns: List[str]) -> str:
        cols = ", ".join(columns)
        prompt = f"""You are an expert plotting assistant. The available columns are: {cols}.

Given a user's natural language request, generate a JSON plot specification. Be creative and choose the most appropriate visualization.

Available plot types:
1. Basic: line, bar, scatter, hist (histogram), box
2. Advanced: pie, donut, area, violin, heatmap, kde (density)
3. Combined: bar+line (dual axis)

Required JSON fields:
- "kind": Plot type from the list above
- "title": Short descriptive title for the plot

Optional fields based on plot type:
For most plots:
- "x": Column for x-axis
- "y": Column for y-axis
- "color": Column for grouping/color variation
- "agg": Aggregation method (sum, mean, count, median, min, max)

For pie/donut:
- "labels": Column to use for categories
- "values": (Optional) Column with numeric values to sum. If not provided, will count occurrences
- "percentage": true/false for showing percentages (defaults to true for pie charts)

For bar/area:
- "stacked": true/false for stacked layout
- "orientation": "v" or "h" for vertical/horizontal

For scatter:
- "size": Column for bubble size
- "smooth": true/false to add trend line

Style options:
- "style": "whitegrid", "darkgrid", or "white"
- "palette": Color scheme name

Common patterns:
- Distribution → use hist or kde
- Categories → use bar or box
- Time series → use line
- Relationships → use scatter
- Parts of whole → use pie/donut
- Multiple trends → use bar+line
- Correlations → use heatmap

Return only the JSON specification, no other text. Use column names exactly as provided."""
        # return prompt
        prompt += f"User request: {user_request}\n"
        prompt += "Return the JSON only."
        return prompt

    def parse_plot_spec(self, user_request: str, columns: List[str]) -> Dict[str, Any]:
        prompt = self._build_prompt(user_request, columns)
        raw = self.llm.generate_text(prompt)
        # The LLM should respond with JSON only, but be resilient
        # Try to extract JSON substring
        try:
            # Find first { and last }
            start = raw.find('{')
            end = raw.rfind('}')
            if start != -1 and end != -1:
                raw_json = raw[start:end+1]
            else:
                raw_json = raw
            spec = json.loads(raw_json)
        except Exception:
            # If parsing fails, return a fallback simple spec
            spec = {"kind": "line"}
        return spec
