"""Web search tool for research agent."""

from typing import List, Dict, Optional
from duckduckgo_search import DDGS
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field
import logging

logger = logging.getLogger(__name__)


class WebSearchInput(BaseModel):
    """Input schema for web search."""
    query: str = Field(description="The search query to execute")
    max_results: int = Field(default=5, description="Maximum number of results to return")


class WebSearchTool:
    """Intelligent web search tool with result validation."""
    
    def __init__(self, max_results: int = 5):
        self.max_results = max_results
        self.ddgs = DDGS()
    
    def search(self, query: str, max_results: Optional[int] = None) -> List[Dict[str, str]]:
        """
        Perform web search and return structured results.
        
        Args:
            query: Search query
            max_results: Maximum number of results (defaults to instance max_results)
            
        Returns:
            List of search results with title, snippet, and url
        """
        try:
            max_results = max_results or self.max_results
            logger.info(f"Searching web for: {query}")
            
            # Perform search
            results = list(self.ddgs.text(
                query,
                max_results=max_results,
                safesearch='moderate'
            ))
            
            # Structure results
            structured_results = []
            for result in results:
                structured_results.append({
                    "title": result.get("title", ""),
                    "snippet": result.get("body", ""),
                    "url": result.get("href", "")
                })
            
            logger.info(f"Found {len(structured_results)} results")
            return structured_results
            
        except Exception as e:
            logger.error(f"Web search error: {str(e)}")
            return []
    
    def get_langchain_tool(self):
        """Get LangChain tool wrapper."""
        def web_search_tool_func(query: str, max_results: int = 5) -> str:
            """Search the web for current information. Use this for research queries."""
            results = self.search(query, max_results)
            # Format results as string for the agent
            formatted = []
            for i, result in enumerate(results, 1):
                formatted.append(f"{i}. {result['title']}\n   {result['snippet']}\n   URL: {result['url']}")
            return "\n\n".join(formatted) if formatted else "No results found."
        
        return StructuredTool.from_function(
            func=web_search_tool_func,
            name="web_search",
            description="Search the web for current information. Use this for research queries.",
            args_schema=WebSearchInput
        )

