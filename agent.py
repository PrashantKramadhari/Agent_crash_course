from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIModel
from pydantic_ai.providers.openai import OpenAIProvider
from openai import AsyncOpenAI
from search import text_search, vector_search, hybrid_search
import os

# Configure the model for the Agent
# Defaulting to local Llama 3.1 via Ollama
local_base_url = os.getenv('LLM_BASE_URL', "http://localhost:11434/v1")
model_name = os.getenv('LLM_MODEL_NAME', 'llama3.1')

if local_base_url:
    client = AsyncOpenAI(base_url=local_base_url, api_key='ollama')
    provider = OpenAIProvider(openai_client=client)
    model = OpenAIModel(model_name, provider=provider)
else:
    model = model_name

##Option 1
# system_prompt = """
# You are a helpful assistant for a course. 

# Always search for relevant information before answering. 
# If the first search doesn't give you enough information, try different search terms.

# Make multiple searches if needed to provide comprehensive answers.
# """

#Option 2
system_prompt = f"""
You are a helpful assistant for a  course. 

Use the search tool to find relevant information from the course materials before answering questions.

If you can find specific information through search, use it to provide accurate answers.
If the search doesn't return relevant results, let the user know and provide general guidance.
"""

# #Option 3
# system_prompt = """
# You are a helpful assistant for a course.  

# Use the search tool to find relevant information from the course materials before answering questions.  

# If you can find specific information through search, use it to provide accurate answers.

# Always include references by citing the filename of the source material you used.  
# When citing the reference, replace "faq-main" by the full path to the GitHub repository: "https://github.com/DataTalksClub/faq/blob/main/"
# Format: [LINK TITLE](FULL_GITHUB_LINK)

# If the search doesn't return relevant results, let the user know and provide general guidance.  
# """

# Global agent instance that will be configured
agent = None

def create_agent(search_tools=None):
    """
    Create an agent with specified search tools.
    
    Args:
        search_tools: List of search tool functions. Defaults to [text_search, vector_search, hybrid_search]
    """
    global agent
    
    if search_tools is None:
        search_tools = [text_search, vector_search, hybrid_search]
    
    agent = Agent(
        model=model,
        system_prompt=system_prompt,
        tools=search_tools,
    )
    
    return agent
