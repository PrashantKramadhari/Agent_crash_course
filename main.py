import asyncio
import os
from ingestion import read_repo_data
from chunking import (
    split_markdown_by_level, 
    sliding_window,
    chunk_documents
)
from search import initialize_search, text_search, vector_search, hybrid_search
from agent import create_agent, agent
import log

def run_interactive_loop(agent_instance):
    print("Starting interactive agent loop...")
    while True:
        try:
            question = input("Your question: ")
            if question.strip().lower() == 'stop':
                print("Goodbye!")
                break

            print("Processing your question...")
            # Run the async agent.run method
            response = asyncio.run(agent_instance.run(user_prompt=question))
            
            # Log the interaction
            log.log_interaction_to_file(agent_instance, response.new_messages())

            print("\nResponse:\n", response.output)
            print("\n" + "="*50 + "\n")
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"An error occurred: {e}")

def main():
    print("Hello from course!")
    
    print("Choose dataset to ingest:")
    print("1. DataTalksClub (FAQ) - Default")
    print("2. Evidently AI (Docs)")
    
    choice = input("Enter selection (1/2): ").strip()
    
    # Dataset configurations
    datasets = {
        '1': {
            'name': 'DataTalksClub',
            'repo': ('DataTalksClub', 'faq'),
            'chunking': {
                'strategy': sliding_window,
                'kwargs': {'size': 500, 'step': 100}
            },
            'filter_pattern': 'data-engineering',
            'search_tools': [text_search]
        },
        '2': {
            'name': 'Evidently AI',
            'repo': ('evidentlyai', 'docs'),
            'chunking': {
                'strategy': split_markdown_by_level,
                'kwargs': {'content_key': 'section', 'level': 2}
            },
            'filter_pattern': None,
            'search_tools': [hybrid_search]
        }
    }

    selection = datasets.get(choice, datasets['1'])
    
    # 1. Ingestion
    print(f"Ingesting {selection['name']} data...")
    docs = read_repo_data(*selection['repo'])
    print(f"Loaded {len(docs)} documents")
    
    # 2. Chunking (if configured)
    documents_to_index = docs
    if selection['chunking']:
        print("Chunking documents...")
        documents_to_index = chunk_documents(
            docs, 
            selection['chunking']['strategy'], 
            **selection['chunking']['kwargs']
        )
        print(f"Created {len(documents_to_index)} chunks")
    
    # 3. Search Initialization
    initialize_search(documents_to_index, filter_pattern=selection['filter_pattern'])
    
    # 4. Agent Configuration
    print(f"Configuring agent with {len(selection['search_tools'])} search tool(s)...")
    agent_instance = create_agent(search_tools=selection['search_tools'])

    # Start the interactive loop
    run_interactive_loop(agent_instance)

if __name__ == "__main__":
    main()
