import re
import os
from openai import OpenAI

# Configuration for LLM
# Defaulting to local Llama 3.1 via Ollama
BASE_URL = os.getenv('LLM_BASE_URL', "http://localhost:11434/v1") 
MODEL_NAME = os.getenv('LLM_MODEL_NAME', 'llama3.1')

openai_client = OpenAI(
    api_key= "ollama", # Ollama doesn't need a real key
    base_url=BASE_URL
)

def llm(prompt, model=MODEL_NAME):
    """
    Call the LLM with the provided prompt.
    Supports both OpenAI and local models via base_url.
    """
    messages = [
        {"role": "user", "content": prompt}
    ]

    # Use chat completions as it's the standard for both OpenAI and local servers
    response = openai_client.chat.completions.create(
        model=model,
        messages=messages
    )

    return response.choices[0].message.content

PROMPT_TEMPLATE = """
Split the provided document into logical sections
that make sense for a Q&A system.

Each section should be self-contained and cover
a specific topic or concept.

<DOCUMENT>
{document}
</DOCUMENT>

Use this format:

## Section Name

Section content with all relevant details

---

## Another Section Name

Another section content

---
""".strip()

def sliding_window(seq, size, step):
    if size <= 0 or step <= 0:
        raise ValueError("size and step must be positive")

    n = len(seq)
    result = []
    for i in range(0, n, step):
        chunk = seq[i:i+size]
        result.append({'start': i, 'chunk': chunk})
        if i + size >= n:
            break

    return result

def split_markdown_by_level(text, level=2):
    """
    Split markdown text by a specific header level.
    
    :param text: Markdown text as a string
    :param level: Header level to split on
    :return: List of sections as strings
    """
    # This regex matches markdown headers
    # For level 2, it matches lines starting with "## "
    header_pattern = r'^(#{' + str(level) + r'} )(.+)$'
    pattern = re.compile(header_pattern, re.MULTILINE)

    # Split and keep the headers
    parts = pattern.split(text)
    
    sections = []
    for i in range(1, len(parts), 3):
        # We step by 3 because regex.split() with
        # capturing groups returns:
        # [before_match, group1, group2, after_match, ...]
        # here group1 is "## ", group2 is the header text
        header = parts[i] + parts[i+1]  # "## " + "Title"
        header = header.strip()

        # Get the content after this header
        content = ""
        if i+2 < len(parts):
            content = parts[i+2].strip()

        if content:
            section = f'{header}\n\n{content}'
        else:
            section = header
        sections.append(section)
    
    return sections

def intelligent_chunking(text):
    prompt = PROMPT_TEMPLATE.format(document=text)
    response = llm(prompt)
    sections = response.split('---')
    sections = [s.strip() for s in sections if s.strip()]
    return sections

def chunk_documents(documents, chunking_fn, content_key='content', use_tqdm=False, **kwargs):
    """
    Generic function to process documents with a chunking strategy.
    """
    from tqdm import tqdm
    results = []
    iterator = tqdm(documents) if use_tqdm else documents
    
    for doc in iterator:
        doc_copy = doc.copy()
        content = doc_copy.pop('content', '')
        chunks = chunking_fn(content, **kwargs)
        
        for chunk in chunks:
            chunk_doc = doc_copy.copy()
            if isinstance(chunk, dict):
                chunk_doc.update(chunk)
            else:
                chunk_doc[content_key] = chunk
            results.append(chunk_doc)
            
    return results
