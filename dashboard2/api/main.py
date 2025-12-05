from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from strawberry.fastapi import GraphQLRouter
from fastapi.middleware.wsgi import WSGIMiddleware

from app_graphql.schema import schema
from api.app_dash.dashboard import flask_app

def create_app():
    app = FastAPI(
        title="Sales View GraphQL, API",
        version="1.0.0",
    )

    # --- CORS 미들웨어 ---
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- GraphQL Router ---
    graphql_app = GraphQLRouter(schema)
    app.include_router(graphql_app, prefix="/app_graphql")

    # --- Flask Dashboard ---
    app.mount("/dashboard", WSGIMiddleware(flask_app))

    @app.get("/")
    def root():
        return {
            "message": "FastAPI, GraphQL, flask/Dash",
            "graphql": "/app_graphql",
            "dashboard": "/dashboard/",
        }

    return app

app = create_app()
