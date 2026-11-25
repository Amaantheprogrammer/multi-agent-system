import httpx

from langchain.tools import tool
from bs4 import BeautifulSoup
from tavily import TavilyClient
from dotenv import load_dotenv

from app.util.env import TAVILY_API_KEY, MAX_TAVILY_RESULTS

load_dotenv()

tavily = TavilyClient(TAVILY_API_KEY)

def create_web_tools(client: httpx.AsyncClient):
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
    async def scrape_url_tool(url: str) -> str:
        """
        Scrape and return clean text content from a given url for deeper reading.
        """
        try:
            response = await client.get(url=url) # Returns data in html
            soup = BeautifulSoup(response.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer"]):
                tag.decompose()
            return soup.get_text(separator=" ", strip=True)[:3000]
        except Exception as e:
            return f"Could not scrape url: {str(e)}"
        
    return [web_search_tool, scrape_url_tool]