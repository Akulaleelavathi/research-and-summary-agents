"""Main application entry point for Multi-Agent Research Assistant."""

import asyncio
import logging
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from agents.orchestrator import ResearchOrchestrator
from config import settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

console = Console()


async def main():
    """Main application loop."""
    console.print(Panel.fit(
        "[bold blue]Multi-Agent Research Assistant[/bold blue]\n"
        "Powered by LangGraph & LangChain",
        border_style="blue"
    ))
    
    # Check API key
    if not settings.openai_api_key:
        console.print("[red]Error: OPENAI_API_KEY not found in environment.[/red]")
        console.print("Please set it in your .env file.")
        return
    
    # Initialize orchestrator
    try:
        orchestrator = ResearchOrchestrator(
            enable_memory=True,
            enable_safety=True
        )
        console.print("[green]✓ Orchestrator initialized[/green]")
    except Exception as e:
        console.print(f"[red]Error initializing orchestrator: {str(e)}[/red]")
        return
    
    # Interactive loop
    console.print("\n[bold]Enter research queries (type 'exit' to quit, 'history' to see past conversations)[/bold]\n")
    
    while True:
        try:
            query = input("\n[bold cyan]Research Query:[/bold cyan] ").strip()
            
            if not query:
                continue
            
            if query.lower() == 'exit':
                console.print("\n[bold]Goodbye![/bold]")
                break
            
            if query.lower() == 'history':
                history = orchestrator.get_conversation_history()
                if history:
                    console.print("\n[bold]Recent Conversation History:[/bold]")
                    for i, conv in enumerate(history, 1):
                        console.print(f"\n[bold]{i}. Query:[/bold] {conv['user_query']}")
                        console.print(f"[bold]Response:[/bold] {conv['agent_response'][:200]}...")
                else:
                    console.print("[yellow]No conversation history yet.[/yellow]")
                continue
            
            # Execute research
            console.print("\n[bold yellow]🔍 Researching...[/bold yellow]")
            result = await orchestrator.research(query)
            
            # Display results
            if result.get("error"):
                console.print(f"[red]Error: {result['error']}[/red]")
            else:
                console.print("\n[bold green]📊 Executive Summary:[/bold green]")
                console.print(Panel(
                    Markdown(result.get("summary", "No summary generated")),
                    border_style="green",
                    title="Summary"
                ))
                
                # Display sources
                sources = result.get("sources", [])
                if sources:
                    console.print(f"\n[bold]📚 Sources ({len(sources)}):[/bold]")
                    for i, source in enumerate(sources[:5], 1):  # Show top 5
                        console.print(f"  {i}. [link={source.get('url', '#')}]{source.get('title', 'Unknown')}[/link]")
                
                # Display metadata
                metadata = result.get("metadata", {})
                if metadata:
                    console.print(f"\n[dim]Word count: {metadata.get('word_count', 'N/A')} | "
                                f"Sources: {metadata.get('source_count', 'N/A')}[/dim]")
        
        except KeyboardInterrupt:
            console.print("\n\n[bold]Interrupted. Goodbye![/bold]")
            break
        except Exception as e:
            console.print(f"[red]Error: {str(e)}[/red]")
            logging.exception("Application error")


if __name__ == "__main__":
    asyncio.run(main())

