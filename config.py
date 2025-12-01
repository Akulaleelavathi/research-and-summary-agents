"""Configuration settings for the Multi-Agent Research Assistant."""

import os
from typing import Optional
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv()


class Settings(BaseSettings):
    """Application settings."""
    
    # API Keys
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    
    # Model Configuration
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    
    # Safety Settings
    max_research_queries: int = int(os.getenv("MAX_RESEARCH_QUERIES", "5"))
    max_summary_length: int = int(os.getenv("MAX_SUMMARY_LENGTH", "2000"))
    enable_safety_filters: bool = os.getenv("ENABLE_SAFETY_FILTERS", "true").lower() == "true"
    
    # Memory Settings
    memory_persist_directory: str = "./chroma_db"
    max_conversation_history: int = 10
    
    # Agent Settings
    research_agent_temperature: float = 0.7
    summary_agent_temperature: float = 0.3
    
    class Config:
        env_file = ".env"
        case_sensitive = False


# Global settings instance
settings = Settings()

