# Multi-Agent Research Assistant

A powerful, intelligent research assistant built with multi-agent architecture. Features two specialized agents working together to provide comprehensive research and executive summaries.

##  Features

- **Research Agent**: Intelligent web search with query optimization
- **Summary Agent**: Converts research findings into executive summaries
- **Multi-Agent Orchestration**: Seamless coordination between agents
- **Memory & RAG**: Persistent conversation history and context retrieval
- **Safety Guardrails**: Content filtering and validation
- **Tool Calling**: Dynamic tool selection and execution

##  Quick Start

### Option 1: Automated Setup (Recommended)

```bash
# Run the setup script
./setup.sh

# Activate virtual environment
source venv/bin/activate

# Edit .env and add your OPENAI_API_KEY
nano .env  # or use your preferred editor

# Run the application
python main.py
```

### Option 2: Manual Setup

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

# Run the application
python main.py
```

##  Project Structure

```
GEN-AI/
├── agents/
│   ├── __init__.py
│   ├── research_agent.py      # Web research agent
│   ├── summary_agent.py       # Executive summary agent
│   └── orchestrator.py        # Multi-agent coordinator
├── tools/
│   ├── __init__.py
│   ├── web_search.py          # Web search tool
│   └── safety.py              # Safety guardrails
├── memory/
│   ├── __init__.py
│   └── conversation_memory.py # Conversation history
├── config.py                  # Configuration settings
├── main.py                    # Application entry point
└── requirements.txt           # Dependencies
```

##  Architecture

### Research Agent
- Performs intelligent web searches
- Extracts and validates information
- Filters and ranks results
- Returns structured research data

### Summary Agent
- Processes research findings
- Generates executive summaries
- Applies formatting and structure
- Ensures quality and completeness

### Orchestrator
- Coordinates agent workflows
- Manages state transitions
- Handles error recovery
- Implements guardrails

##  Safety Features

- Content validation and filtering
- Query sanitization
- Rate limiting
- Error handling and recovery
- Output validation

## Example Usage

### Interactive Mode

```bash
python main.py
```

Then enter your research queries interactively.

### Programmatic Usage

```python
import asyncio
from agents.orchestrator import ResearchOrchestrator

async def main():
    # Initialize orchestrator
    orchestrator = ResearchOrchestrator(
        enable_memory=True,
        enable_safety=True
    )
    
    # Perform research
    result = await orchestrator.research(
        "Latest developments in quantum computing"
    )
    
    # Access results
    print("Summary:", result['summary'])
    print("Sources:", len(result['sources']))
    print("Metadata:", result['metadata'])
    
    # Get conversation history
    history = orchestrator.get_conversation_history()
    print(f"Conversations: {len(history)}")

# Run
asyncio.run(main())
```

### Using the Example Script

```bash
python example.py
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/

# Run with verbose output
pytest tests/ -v

# Run specific test file
pytest tests/test_orchestrator.py
```

##  How It Works

1. **User Query** → Orchestrator receives research request
2. **Research Agent** → Searches web, gathers information
3. **Safety Check** → Validates content for safety
4. **Summary Agent** → Creates executive summary
5. **Memory Storage** → Saves conversation for future context
6. **Result Return** → Returns formatted summary with sources

## Key Technologies

- **LangGraph**: Multi-agent orchestration and state management
- **LangChain**: Agent framework and tool integration
- **OpenAI GPT-4**: Language model for agents
- **ChromaDB**: Vector database for RAG
- **DuckDuckGo**: Web search provider

##  Documentation

- [Architecture Details](ARCHITECTURE.md) - Comprehensive system design
- [Configuration Guide](config.py) - All configurable settings

##  Configuration

Edit `.env` file to customize:

```env
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4.1-mini
MAX_RESEARCH_QUERIES=5
MAX_SUMMARY_LENGTH=2000
ENABLE_SAFETY_FILTERS=true
```

##  Troubleshooting

### API Key Issues
- Ensure `OPENAI_API_KEY` is set in `.env`
- Check that the key is valid and has credits

### Import Errors
- Make sure virtual environment is activated
- Run `pip install -r requirements.txt` again

### Search Issues
- DuckDuckGo may rate limit - wait a few seconds
- Check internet connection

##  Contributing

This is a demonstration project. Feel free to extend it with:
- Additional agents
- New tools
- Enhanced safety features
- UI improvements


# research-and-summary-agents
