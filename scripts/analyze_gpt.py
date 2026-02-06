from openai import OpenAI
from tqdm import tqdm
import os
import re
import json
import time
from typing import List, Tuple

SYSTEM_PROMPT = """You are given a block of texts: a list of text snippets that belong together.
Your job: detect in-block regularities / dependencies across the snippets (topic, repeated entities,
shared phrasing, stylistic pattern, common domain, etc.). Reflect it in your answer.

Be strict:
- If there is no clear shared pattern across multiple snippets, reply exactly: "nothing interesting"
- Do NOT invent patterns.

Output (Markdown):
- 1–3 sentences: what the block is about / what's common.
- Then bullets:
  - Repeating cues (words/entities/phrases):
  - Style/domain notes:
  - Confidence: low/medium/high
"""

def analyze_block_openai(client: OpenAI, block_lines: List[str], model: str = "gpt-5.2") -> str:
    prompt = (
        "Analyze this block (a list of snippets). Look for dependencies/regularities within the block.\n\n"
        f"{json.dumps(block_lines, ensure_ascii=False, indent=2)}"
    )

    resp = client.responses.create(
        model=model,
        input=prompt,
        instructions=SYSTEM_PROMPT,
        temperature=0.2,
        max_output_tokens=450,
    )
    return resp.output_text.strip()


def parse_feature_lines(block: str) -> List[Tuple[float, str]]:
    out = []
    for line in block.splitlines():
        if not line.lstrip().startswith("- **"):
            continue
        m = re.match(r'^\s*-\s*\*\*(?P<score>-?\d+(?:\.\d+)?)\*\*\s*[—-]\s*(?P<text>.+?)\s*$', line)
        if not m:
            continue
        score = float(m.group("score"))
        text = m.group("text")
        text = re.sub(r'\s*@-@\s*', '-', text)
        text = re.sub(r'\s*@,@\s*', ',', text)
        text = re.sub(r'\s+', ' ', text).strip()
        out.append((score, text))
    return out


def parse_file(file_name: str) -> List[List[Tuple[float, str]]]:
    content = open(file_name, "r", encoding="utf-8").read()

    pattern = r"(?m)^##\s*Feature\s+\d+\s*$"
    blocks = re.split(pattern, content)
    blocks = [c.strip() for c in blocks[1:] if c.strip()]

    return [parse_feature_lines(b) for b in blocks]


def block_to_lines_only(block: List[Tuple[float, str]], top_n: int = 12) -> List[str]:
    """
    Keep block structure, remove weights.
    Optional: pick top_n by weight to reduce tokens; model never sees weights.
    """
    if not block:
        return []
    picked = sorted(block, key=lambda x: x[0], reverse=True)[:top_n]
    return [txt for _, txt in picked]


def append_md(path: str, text: str):
    with open(path, "a", encoding="utf-8") as f:
        f.write(text if text.endswith("\n") else text + "\n")
        f.flush()


def call_with_retries(fn, *args, max_tries=6, base_sleep=1.0, **kwargs):
    for i in range(max_tries):
        try:
            return fn(*args, **kwargs)
        except Exception:
            if i == max_tries - 1:
                raise
            time.sleep(base_sleep * (2 ** i))


if __name__ == "__main__":
    client = OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY"),
    )

    file_name = "runs/layer_7/feature_report_step_600.md"
    out_file = "runs/layer_7/feature_report_step_600_analysis.md"

    blocks = parse_file(file_name)

    open(out_file, "w", encoding="utf-8").write("# In-block regularities\n\n")

    for feature_id, block in enumerate(tqdm(blocks, desc="Analyzing blocks")):
        lines = block_to_lines_only(block, top_n=12) 
        if not lines:
            analysis = "nothing interesting"
        else:
            analysis = call_with_retries(analyze_block_openai, client, lines, model="gpt-5.2")

        append_md(out_file, f"## Feature {feature_id}\n")
        append_md(out_file, analysis + "\n")

    print(f"Saved: {out_file}")