"""Conversation memory with RAG capabilities."""

from typing import List, Dict, Optional
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.schema import Document
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import logging

logger = logging.getLogger(__name__)


class ConversationMemory:
    """Manages conversation history with RAG for context retrieval."""
    
    def __init__(
        self,
        api_key: str,
        persist_directory: str = "./chroma_db",
        embedding_model: str = "text-embedding-3-small",
        max_history: int = 10
    ):
        self.api_key = api_key
        self.persist_directory = persist_directory
        self.max_history = max_history
        self.conversation_history: List[Dict] = []
        
        # Initialize embeddings and vector store
        self.embeddings = OpenAIEmbeddings(
            api_key=api_key,
            model=embedding_model
        )
        
        self.vector_store = Chroma(
            persist_directory=persist_directory,
            embedding_function=self.embeddings
        )
    
    def add_conversation(self, user_query: str, agent_response: str, metadata: Optional[Dict] = None):
        """Add a conversation turn to memory."""
        conversation = {
            "user_query": user_query,
            "agent_response": agent_response,
            "metadata": metadata or {}
        }
        
        self.conversation_history.append(conversation)
        
        # Keep only recent history
        if len(self.conversation_history) > self.max_history:
            self.conversation_history = self.conversation_history[-self.max_history:]
        
        # Store in vector DB for RAG
        try:
            doc = Document(
                page_content=f"User: {user_query}\nAssistant: {agent_response}",
                metadata=metadata or {}
            )
            self.vector_store.add_documents([doc])
        except Exception as e:
            logger.warning(f"Failed to store in vector DB: {str(e)}")
    
    def get_recent_history(self, n: Optional[int] = None) -> List[Dict]:
        """Get recent conversation history."""
        n = n or self.max_history
        return self.conversation_history[-n:]
    
    def search_similar_conversations(self, query: str, k: int = 3) -> List[Document]:
        """Search for similar past conversations using RAG."""
        try:
            results = self.vector_store.similarity_search(query, k=k)
            return results
        except Exception as e:
            logger.warning(f"RAG search error: {str(e)}")
            return []
    
    def get_context_for_query(self, query: str) -> str:
        """Get relevant context from memory for a query."""
        # Get recent history
        recent = self.get_recent_history(n=3)
        
        # Get similar conversations
        similar = self.search_similar_conversations(query, k=2)
        
        context_parts = []
        
        if recent:
            context_parts.append("Recent conversation history:")
            for conv in recent:
                context_parts.append(f"Q: {conv['user_query']}")
                context_parts.append(f"A: {conv['agent_response'][:200]}...")
        
        if similar:
            context_parts.append("\nSimilar past conversations:")
            for doc in similar:
                context_parts.append(doc.page_content[:300] + "...")
        
        return "\n".join(context_parts) if context_parts else "No relevant context found."

