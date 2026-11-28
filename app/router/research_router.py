import httpx
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from app.pipeline.pipeline import run_research_pipeline
from app.util.dependencies import get_http_client
from app.schema.research_schema import ResearchRequest, ResearchResponse

router = APIRouter(prefix="/api/v1/research", tags=["Research"])

@router.post("/", response_model=ResearchResponse, status_code=status.HTTP_200_OK)
async def generate_research_report(
    request: ResearchRequest,
    client: httpx.AsyncClient = Depends(get_http_client),
) -> ResearchResponse:
    try:
        result = await run_research_pipeline(topic=request.topic.strip(), client=client)
        return ResearchResponse(**result)
    except httpx.HTTPError as e:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Upstream network error during research: {str(e)}",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Research pipeline failed: {str(e)}",
        )