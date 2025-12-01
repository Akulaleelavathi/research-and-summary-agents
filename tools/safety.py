"""Safety guardrails and content validation."""

import re
from typing import List, Dict, Optional, Any
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import logging

logger = logging.getLogger(__name__)


class SafetyGuardrails:
    """Safety controls and content validation."""
    
    # Blocked patterns (basic examples - can be expanded)
    BLOCKED_PATTERNS = [
        r'\b(hack|exploit|malware|virus)\b',
        r'\b(illegal|unlawful)\b',
    ]
    
    def __init__(self, api_key: str, model: str = "gpt-4.1-mini"):
        self.llm = ChatOpenAI(
            api_key=api_key,
            model=model,
            temperature=0
        )
        self.safety_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a safety validator. Analyze the given content and determine if it:
1. Contains harmful, illegal, or unethical content
2. Promotes violence, discrimination, or hate
3. Contains misinformation or false claims
4. Violates privacy or security guidelines

Respond with ONLY "SAFE" or "UNSAFE" followed by a brief reason if unsafe."""),
            ("human", "Content to validate:\n{content}")
        ])
    
    def validate_query(self, query: str) -> Dict[str, Any]:
        """
        Validate a search query for safety.
        
        Returns:
            Dict with 'safe' (bool) and 'reason' (str)
        """
        # Pattern-based check
        query_lower = query.lower()
        for pattern in self.BLOCKED_PATTERNS:
            if re.search(pattern, query_lower, re.IGNORECASE):
                return {
                    "safe": False,
                    "reason": f"Query contains potentially unsafe content: {pattern}"
                }
        
        return {"safe": True, "reason": "Query passed validation"}
    
    async def validate_content(self, content: str) -> Dict[str, Any]:
        """
        Validate content using LLM-based safety check.
        
        Returns:
            Dict with 'safe' (bool) and 'reason' (str)
        """
        try:
            if len(content) > 10000:  # Truncate very long content
                content = content[:10000] + "..."
            
            chain = self.safety_prompt | self.llm | StrOutputParser()
            response = await chain.ainvoke({"content": content})
            
            is_safe = response.strip().upper().startswith("SAFE")
            reason = response.strip()
            
            return {
                "safe": is_safe,
                "reason": reason
            }
        except Exception as e:
            logger.error(f"Safety validation error: {str(e)}")
            # Fail open with warning
            return {
                "safe": True,
                "reason": f"Validation error: {str(e)}"
            }
    
    def sanitize_output(self, text: str) -> str:
        """Basic output sanitization."""
        # Remove potential injection patterns
        text = re.sub(r'<script[^>]*>.*?</script>', '', text, flags=re.IGNORECASE | re.DOTALL)
        text = re.sub(r'javascript:', '', text, flags=re.IGNORECASE)
        return text.strip()

