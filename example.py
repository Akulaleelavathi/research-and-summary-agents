"""Example usage of the Multi-Agent Research Assistant."""

import asyncio
from agents.orchestrator import ResearchOrchestrator
from config import settings


async def example_usage():
    """Example of using the research assistant."""
    
    # Initialize orchestrator
    orchestrator = ResearchOrchestrator(
        enable_memory=True,
        enable_safety=True
    )
    
    # Example queries
    queries = [
        "Latest developments in AI and machine learning",
        "Current trends in renewable energy",
    ]
    
    for query in queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print('='*60)
        
        result = await orchestrator.research(query)
        
        print(f"\nSummary:\n{result.get('summary', 'N/A')}")
        print(f"\nSources: {len(result.get('sources', []))}")
        
        # Show conversation history
        history = orchestrator.get_conversation_history()
        print(f"\nConversation history entries: {len(history)}")


if __name__ == "__main__":
    # Make sure to set OPENAI_API_KEY in .env
    if not settings.openai_api_key:
        print("Error: Please set OPENAI_API_KEY in .env file")
    else:
        asyncio.run(example_usage())

