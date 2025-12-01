"""Summary Agent - Converts research findings into executive summaries."""

from typing import Dict, Optional, Any
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools.safety import SafetyGuardrails
from config import settings
import logging

logger = logging.getLogger(__name__)


class SummaryAgent:
    """Executive summary agent that processes research findings."""
    
    def __init__(
        self,
        api_key: str,
        model: str = None,
        safety: Optional[SafetyGuardrails] = None
    ):
        self.api_key = api_key
        self.model = model or settings.openai_model
        self.safety = safety
        
        # Initialize LLM with lower temperature for consistent summaries
        self.llm = ChatOpenAI(
            api_key=api_key,
            model=self.model,
            temperature=settings.summary_agent_temperature
        )
        
        # Create summary prompt
        self.summary_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an executive summary specialist. Your task is to transform research findings into clear, concise, and actionable executive summaries.

Guidelines:
1. Extract key insights and main points
2. Organize information logically (Introduction, Key Findings, Implications, Conclusion)
3. Use clear, professional language
4. Highlight the most important information
5. Keep it concise but comprehensive
6. Include relevant statistics or data points
7. Maintain objectivity and accuracy

Format your summary with clear sections and bullet points where appropriate."""),
            ("human", """Research Query: {query}

Research Findings:
{findings}

Sources:
{sources}

Please create an executive summary based on the above research findings.""")
        ])
    
    async def summarize(self, research_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create executive summary from research findings.
        
        Args:
            research_data: Dict with 'findings', 'sources', 'query'
            
        Returns:
            Dict with 'summary' (str) and metadata
        """
        try:
            # Extract data
            findings = research_data.get("findings", "")
            sources = research_data.get("sources", [])
            query = research_data.get("query", "")
            
            if not findings:
                return {
                    "summary": "No findings to summarize.",
                    "error": "Empty findings"
                }
            
            # Format sources
            sources_text = "\n".join([
                f"- {src.get('title', 'Unknown')}: {src.get('url', 'N/A')}"
                for src in sources[:10]  # Limit to top 10 sources
            ])
            
            # Safety check on findings
            if self.safety:
                safety_check = await self.safety.validate_content(findings)
                if not safety_check["safe"]:
                    return {
                        "summary": f"Content blocked by safety filter: {safety_check['reason']}",
                        "error": "Safety violation"
                    }
            
            # Generate summary
            logger.info("Summary agent generating executive summary")
            chain = self.summary_prompt | self.llm | StrOutputParser()
            
            summary = await chain.ainvoke({
                "query": query,
                "findings": findings,
                "sources": sources_text
            })
            
            # Sanitize output
            if self.safety:
                summary = self.safety.sanitize_output(summary)
            
            # Truncate if too long
            max_length = settings.max_summary_length
            if len(summary) > max_length:
                summary = summary[:max_length] + "...\n[Summary truncated]"
            
            return {
                "summary": summary,
                "query": query,
                "source_count": len(sources),
                "word_count": len(summary.split())
            }
            
        except Exception as e:
            logger.error(f"Summary agent error: {str(e)}")
            return {
                "summary": f"Error generating summary: {str(e)}",
                "error": str(e)
            }

