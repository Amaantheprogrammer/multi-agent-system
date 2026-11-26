import httpx
import asyncio
from langchain.agents import AgentState
from langchain.tools import ToolRuntime, tool
from bs4 import BeautifulSoup
from tavily import AsyncTavilyClient

from app.util.env import TAVILY_API_KEY, MAX_TAVILY_RESULTS

tavily = AsyncTavilyClient(TAVILY_API_KEY)

class WebAgentState(AgentState):
    client: httpx.AsyncClient

@tool
async def web_search_tool(query: str) -> str:
    """
    Search the web for recent and reliable information on a topic.
    Returns titles, urls, and snippet
    """
    response = await tavily.search(
        query=query,
        search_depth="basic",
        max_results=MAX_TAVILY_RESULTS
    )
    out: list[str] = []
    
    for r in response["results"]:
        title = r["title"]
        url = r["url"]
        content = r["content"][:300]
        
        out.append(
            f"Title: {title}\n URL: {url}\n Content: {content}\n"
        )
        
    return "\n\n".join(out)

@tool
async def scrape_url_tool(url: str, runtime: ToolRuntime[None, WebAgentState]) -> str:
    """
    Scrape and return clean text content from a given url for deeper reading.
    """
    try:
        client = runtime.state["client"]
        response = await client.get(url=url) # Returns data in html
        response.raise_for_status()
        return await asyncio.to_thread(_parse_html, response.text)
    except Exception as e:
        return f"Could not scrape url: {str(e)}"
    
def _parse_html(html: str) -> str:
    """
    Helper function to parse html to text
    """
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    return soup.get_text(separator=" ", strip=True)[:3000]