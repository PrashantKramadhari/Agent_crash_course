import json
import os
from pathlib import Path
from typing import Any
from openai import OpenAI

# Configuration for LLM
BASE_URL = os.getenv('LLM_BASE_URL', "http://localhost:11434/v1") 
MODEL_NAME = os.getenv('LLM_MODEL_NAME', 'mistral-nemo:12b')

openai_client = OpenAI(
    api_key="ollama",
    base_url=BASE_URL
)

def llm(prompt, model=MODEL_NAME):
    """Call the LLM with the provided prompt."""
    messages = [{"role": "user", "content": prompt}]
    response = openai_client.chat.completions.create(
        model=model,
        messages=messages
    )
    return response.choices[0].message.content


EVALUATION_PROMPT = """
Use this checklist to evaluate the quality of an AI agent's answer (<ANSWER>) to a user question (<QUESTION>).\
We also include the entire log (<LOG>) for analysis.\
\
For each item, check if the condition is met.\
\
Checklist:\

- instructions_follow: The agent followed the user's instructions (in <INSTRUCTIONS>)\
- instructions_avoid: The agent avoided doing things it was told not to do\
- answer_relevant: The response directly addresses the user's question\
- answer_clear: The answer is clear and correct\
- answer_citations: The response includes proper citations or sources when required\
- completeness: The response is complete and covers all key aspects of the request\
- tool_call_search: Is the search tool invoked?\
\
Output a JSON object with keys `checklist` (list of {"check_name","justification","check_pass"}) and `summary` (short string).\
""".strip()


USER_PROMPT_FORMAT = """
<INSTRUCTIONS>{instructions}</INSTRUCTIONS>
<QUESTION>{question}</QUESTION>
<ANSWER>{answer}</ANSWER>
<LOG>{log}</LOG>
""".strip()


def _safe_read(path: Path) -> Any:
    with path.open('r', encoding='utf-8') as fh:
        return json.load(fh)


def evaluate_log(log_path: str, model: str | None = None) -> dict:
    """Evaluate a saved interaction log using the configured LLM.

    Returns a dict with raw text in `raw` and parsed JSON in `result` when available.
    """
    p = Path(log_path)
    record = _safe_read(p)

    instructions = record.get('system_prompt', '')

    messages = record.get('messages', [])
    question = ''
    answer = ''

    if messages:
        try:
            # attempt to extract first and last message content in a few known shapes
            first = messages[0]
            last = messages[-1]
            # messages may be list of dicts with 'parts' containing content
            if isinstance(first, dict):
                question = (first.get('parts') or [{}])[0].get('content', '') if first.get('parts') else first.get('content','')
            if isinstance(last, dict):
                answer = (last.get('parts') or [{}])[0].get('content', '') if last.get('parts') else last.get('content','')
        except Exception:
            question = ''
            answer = ''

    log_str = json.dumps(messages)

    user_prompt = USER_PROMPT_FORMAT.format(
        instructions=instructions,
        question=question,
        answer=answer,
        log=log_str
    )

    # call llm with model only when provided; otherwise rely on llm default
    if model:
        raw = llm(f"{EVALUATION_PROMPT}\n\n" + user_prompt, model=model)
    else:
        raw = llm(f"{EVALUATION_PROMPT}\n\n" + user_prompt)

    result = None
    try:
        result = json.loads(raw)
    except Exception:
        # best-effort parse: try to find a JSON blob in the response
        import re

        m = re.search(r"\{[\s\S]*\}", raw)
        if m:
            try:
                result = json.loads(m.group(0))
            except Exception:
                result = None

    return {"raw": raw, "result": result}
