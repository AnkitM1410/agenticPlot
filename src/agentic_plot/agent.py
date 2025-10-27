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

    def _build_code_prompt(self, user_request: str, columns: List[str], data_rel_path: str, output_rel_path: str) -> str:
        cols = ", ".join(columns)
        prompt = f"""You are an expert plotting assistant that MUST produce executable Python source code ONLY. NO explanation, NO commentary, NO extra text.
        The response must be valid Python source that, when executed, reads data from the repo-relative path provided and writes a PNG to the specified output path.

        Execution environment notes:
        - The uploaded data file is available at the relative path: {data_rel_path}
        - The generated code should write the plot PNG to the relative path: {output_rel_path}
        - The runner will provide variables DATA_PATH and OUTPUT_PATH if you reference them, but you may also read from the relative path string directly.

        Hard requirements (must follow exactly):
        1) Return ONLY Python code. The response must contain no prose. Do not include markdown fences (```), do not include plain-text explanation. If you cannot produce working code, return a single-line Python comment starting with `# ERROR:` followed by a short reason.
        2) Use only pandas, matplotlib, seaborn, numpy (you may import them). Do not attempt network access or file access outside the repo.
        3) Ensure the code writes the final PNG to OUTPUT_PATH (or to the explicit relative path given). Overwrite if exists.
        4) Be defensive: handle missing columns gracefully and write an image containing an error message if needed.
        5) Keep the code concise and do not print long logs.

        Available columns: {cols}

        User request: {user_request}

        Return just the Python source code now.
        """
        return prompt

    def parse_plot_code(self, user_request: str, columns: List[str], data_rel_path: str, output_rel_path: str) -> str:
        """Ask the LLM to generate executable Python code for plotting.

        Returns raw Python source code as a string.
        """
        prompt = self._build_code_prompt(user_request, columns, data_rel_path, output_rel_path)
        raw = self.llm.generate_text(prompt)

        def extract_code_from_text(text: str) -> str:
            """Robustly extract Python source from arbitrary LLM output.

            Strategy (in order):
            1. If triple-backtick code blocks exist, pick the block most like Python (contains 'import' or 'def' or 'plt').
            2. Otherwise, if '```' not present, search for the first occurrence of a Python file-like header (lines starting with 'import' or 'from'). Return from that line to the end or until two consecutive blank lines.
            3. As a last resort, return the longest contiguous chunk that contains 'import' or 'def'.
            4. Strip leading/trailing non-code lines.
            """
            import re

            if not text:
                return ''

            # 1) Extract triple-backtick blocks
            code_blocks = []
            if '```' in text:
                parts = text.split('```')
                # parts alternates: before, code, after, code, ... -> code blocks are odd-indexed
                for i, part in enumerate(parts):
                    if i % 2 == 1:
                        code_blocks.append(part)
            # Filter and score blocks
            def score_block(b: str) -> int:
                score = 0
                score += b.count('import ')
                score += b.count('def ')
                score += b.count('plt.')
                score += b.count('pd.')
                score += b.count('sns.')
                return score

            if code_blocks:
                scored = sorted(code_blocks, key=lambda b: score_block(b), reverse=True)
                best = scored[0].strip()
                # If the block starts with a language hint like 'python\n', remove it
                best_lines = best.split('\n')
                if best_lines and best_lines[0].strip().lower().startswith('python'):
                    best = '\n'.join(best_lines[1:])
                return best

            # 2) No code fences — try to find code-like start
            lines = text.splitlines()
            start_idx = None
            for i, ln in enumerate(lines):
                if re.match(r"^\s*(import |from )", ln):
                    start_idx = i
                    break
            if start_idx is not None:
                # take until end or until two consecutive blank lines
                end_idx = len(lines)
                for j in range(start_idx + 1, len(lines) - 1):
                    if lines[j].strip() == '' and lines[j+1].strip() == '':
                        end_idx = j
                        break
                candidate = '\n'.join(lines[start_idx:end_idx]).strip()
                return candidate

            # 3) Last resort: return the longest chunk containing 'import' or 'def'
            chunks = re.split(r"\n\s*\n", text)
            candidates = [c for c in chunks if ('import ' in c or 'def ' in c or 'plt.' in c)]
            if candidates:
                candidates.sort(key=lambda c: len(c), reverse=True)
                return candidates[0].strip()

            # 4) Nothing found, return entire text but warn later
            return text.strip()

        raw_code = extract_code_from_text(raw)

        # Final cleanup: strip leading/trailing whitespace and remove stray triple ticks
        raw_code = raw_code.strip()
        raw_code = raw_code.strip('`\n')

        return raw_code 
