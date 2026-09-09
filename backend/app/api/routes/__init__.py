from fastapi import APIRouter
from app.api.routes import health, analyze, models, validate, datasets

api_router = APIRouter()
api_router.include_router(health.router, tags=["Health"])
api_router.include_router(analyze.router, tags=["Analyze"])
api_router.include_router(models.router, tags=["Models"])
api_router.include_router(validate.router, tags=["Validate"])
api_router.include_router(datasets.router, tags=["Datasets"])

__all__ = ["api_router"]
