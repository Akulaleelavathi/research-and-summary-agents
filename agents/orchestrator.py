"""Multi-Agent Orchestrator - Coordinates research and summary agents."""

from typing import Dict, Optional, List, Any, TypedDict
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from agents.research_agent import ResearchAgent
from agents.summary_agent import SummaryAgent
from tools.safety import SafetyGuardrails
from memory.conversation_memory import ConversationMemory
from config import settings
import logging

logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    """State for the multi-agent workflow."""
    query: str
    research_findings: Optional[str]
    research_sources: Optional[List[Dict]]
    summary: Optional[str]
    error: Optional[str]
    metadata: Dict[str, Any]


class ResearchOrchestrator:
    """Orchestrates research and summary agents using LangGraph."""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        enable_memory: bool = True,
        enable_safety: bool = True
    ):
        self.api_key = api_key or settings.openai_api_key
        if not self.api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY in .env")
        
        # Initialize components
        self.memory = ConversationMemory(
            api_key=self.api_key,
            persist_directory=settings.memory_persist_directory,
            embedding_model=settings.embedding_model,
            max_history=settings.max_conversation_history
        ) if enable_memory else None
        
        self.safety = SafetyGuardrails(
            api_key=self.api_key,
            model=settings.openai_model
        ) if enable_safety and settings.enable_safety_filters else None
        
        # Initialize agents
        self.research_agent = ResearchAgent(
            api_key=self.api_key,
            memory=self.memory,
            safety=self.safety
        )
        
        self.summary_agent = SummaryAgent(
            api_key=self.api_key,
            safety=self.safety
        )
        
        # Build workflow graph
        self.workflow = self._build_workflow()
        self.app = self.workflow.compile(checkpointer=MemorySaver())
    
    def _build_workflow(self) -> StateGraph:
        """Build the LangGraph workflow."""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("research", self._research_node)
        workflow.add_node("summarize", self._summarize_node)
        
        # Define edges
        workflow.set_entry_point("research")
        workflow.add_edge("research", "summarize")
        workflow.add_edge("summarize", END)
        
        return workflow
    
    async def _research_node(self, state: AgentState) -> Dict:
        """Research node - executes research agent."""
        try:
            logger.info(f"Research node processing: {state.query}")
            
            # Get context from memory if available
            context = None
            if self.memory:
                context = self.memory.get_context_for_query(state.query)
            
            # Execute research
            research_result = await self.research_agent.research(
                query=state.query,
                context=context
            )
            
            return {
                "research_findings": research_result.get("findings"),
                "research_sources": research_result.get("sources", []),
                "error": research_result.get("error")
            }
        except Exception as e:
            logger.error(f"Research node error: {str(e)}")
            return {"error": str(e)}
    
    async def _summarize_node(self, state: AgentState) -> Dict:
        """Summary node - executes summary agent."""
        try:
            logger.info("Summary node processing research findings")
            
            if state.error:
                return {"summary": f"Could not generate summary due to error: {state.error}"}
            
            # Prepare research data
            research_data = {
                "findings": state.research_findings,
                "sources": state.research_sources or [],
                "query": state.query
            }
            
            # Generate summary
            summary_result = await self.summary_agent.summarize(research_data)
            
            return {
                "summary": summary_result.get("summary"),
                "metadata": {
                    "source_count": summary_result.get("source_count", 0),
                    "word_count": summary_result.get("word_count", 0)
                },
                "error": summary_result.get("error")
            }
        except Exception as e:
            logger.error(f"Summary node error: {str(e)}")
            return {"error": str(e)}
    
    async def research(self, query: str, config: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Execute the full research and summarization workflow.
        
        Args:
            query: Research query
            config: Optional LangGraph config
            
        Returns:
            Complete research result with summary
        """
        try:
            # Create initial state
            initial_state: AgentState = {
                "query": query,
                "research_findings": None,
                "research_sources": None,
                "summary": None,
                "error": None,
                "metadata": {}
            }
            
            # Execute workflow
            config = config or {"configurable": {"thread_id": "default"}}
            final_state = await self.app.ainvoke(initial_state, config)
            
            # Store in memory if available
            if self.memory and final_state.get("summary"):
                self.memory.add_conversation(
                    user_query=query,
                    agent_response=final_state.get("summary", ""),
                    metadata=final_state.get("metadata", {})
                )
            
            return {
                "query": query,
                "summary": final_state.get("summary", ""),
                "research_findings": final_state.get("research_findings", ""),
                "sources": final_state.get("research_sources", []),
                "metadata": final_state.get("metadata", {}),
                "error": final_state.get("error")
            }
        except Exception as e:
            logger.error(f"Orchestrator error: {str(e)}")
            return {
                "query": query,
                "summary": f"Error: {str(e)}",
                "error": str(e)
            }
    
    def get_conversation_history(self) -> List[Dict]:
        """Get conversation history from memory."""
        if self.memory:
            return self.memory.get_recent_history()
        return []

