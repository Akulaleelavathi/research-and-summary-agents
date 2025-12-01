"""Research Agent - Performs web research and information gathering."""

from typing import List, Dict, Optional, Any
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain.agents import AgentExecutor, create_openai_tools_agent
from tools.web_search import WebSearchTool
from tools.safety import SafetyGuardrails
from memory.conversation_memory import ConversationMemory
from config import settings
import logging
import json

logger = logging.getLogger(__name__)


class ResearchAgent:
    """Intelligent research agent with web search capabilities."""
    
    def __init__(
        self,
        api_key: str,
        model: str = None,
        memory: Optional[ConversationMemory] = None,
        safety: Optional[SafetyGuardrails] = None
    ):
        self.api_key = api_key
        self.model = model or settings.openai_model
        self.memory = memory
        self.safety = safety
        
        # Initialize LLM
        self.llm = ChatOpenAI(
            api_key=api_key,
            model=self.model,
            temperature=settings.research_agent_temperature
        )
        
        # Initialize tools
        self.web_search_tool = WebSearchTool(max_results=5)
        
        # Create agent
        self.agent = self._create_agent()
    
    def _create_agent(self):
        """Create the research agent with tools."""
        tools = [self.web_search_tool.get_langchain_tool()]
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a research agent specialized in gathering information from the web.

Your responsibilities:
1. Understand the user's research query
2. Formulate effective search queries
3. Search the web for relevant information
4. Extract and synthesize findings
5. Present findings in a structured format

Guidelines:
- Use multiple search queries if needed to get comprehensive information
- Verify information from multiple sources when possible
- Focus on recent and authoritative sources
- Organize findings logically
- Cite sources with URLs

Return your findings in a clear, structured format."""),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ])
        
        agent = create_openai_tools_agent(self.llm, tools, prompt)
        return AgentExecutor(agent=agent, tools=tools, verbose=True)
    
    async def research(self, query: str, context: Optional[str] = None) -> Dict[str, Any]:
        """
        Perform research on a given query.
        
        Args:
            query: Research query
            context: Optional context from memory
            
        Returns:
            Dict with 'findings' (str) and 'sources' (List[Dict])
        """
        try:
            # Safety check
            if self.safety:
                safety_check = self.safety.validate_query(query)
                if not safety_check["safe"]:
                    return {
                        "findings": f"Query blocked by safety filter: {safety_check['reason']}",
                        "sources": [],
                        "error": "Safety violation"
                    }
            
            # Build input with context
            input_text = query
            if context:
                input_text = f"Context from previous conversations:\n{context}\n\nUser query: {query}"
            
            # Get chat history if memory available
            chat_history = []
            if self.memory:
                recent = self.memory.get_recent_history(n=2)
                for conv in recent:
                    chat_history.append(("human", conv["user_query"]))
                    chat_history.append(("ai", conv["agent_response"][:500]))
            
            # Execute research
            logger.info(f"Research agent processing query: {query}")
            result = await self.agent.ainvoke({
                "input": input_text,
                "chat_history": chat_history
            })
            
            # Extract findings
            findings = result.get("output", "")
            
            # Extract sources from search results (simplified - in production, parse from agent output)
            sources = []
            search_results = self.web_search_tool.search(query, max_results=5)
            for result in search_results:
                sources.append({
                    "title": result["title"],
                    "url": result["url"],
                    "snippet": result["snippet"][:200]
                })
            
            return {
                "findings": findings,
                "sources": sources,
                "query": query
            }
            
        except Exception as e:
            logger.error(f"Research agent error: {str(e)}")
            return {
                "findings": f"Error during research: {str(e)}",
                "sources": [],
                "error": str(e)
            }

