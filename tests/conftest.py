"""Shared test setup.

The database name is forced to a throwaway test database before any engine
module is imported, so no test can touch a real engine database.
"""

import os

# TEST_DB_SUFFIX lets several runs go side by side without sharing data.
os.environ["DATABASE_NAME"] = "perfect_engine_pytest" + os.environ.get("TEST_DB_SUFFIX", "")
os.environ.setdefault("MONGODB_URL", "mongodb://localhost:27017")
# LangSmith tracing is never wanted in tests.
os.environ["LANGSMITH_TRACING"] = "false"

import pytest  # noqa: E402
import pytest_asyncio  # noqa: E402

TEST_DB = os.environ["DATABASE_NAME"]


def _mongo_available() -> bool:
    from pymongo import MongoClient
    from pymongo.errors import PyMongoError

    client = MongoClient(os.environ["MONGODB_URL"], serverSelectionTimeoutMS=1500)
    try:
        client.admin.command("ping")
        return True
    except PyMongoError:
        return False
    finally:
        client.close()


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def engine():
    """Clean test database plus running node runtimes, for the whole session."""
    if not _mongo_available():
        pytest.skip("MongoDB is not reachable on MONGODB_URL; integration tests skipped")
    from pymongo import MongoClient

    from app import services
    from app.agent.checkpoint import set_checkpointer
    from app.config import Config

    assert Config.DATABASE_NAME == TEST_DB, "refusing to run against a non-test database"
    sync_client = MongoClient(Config.MONGODB_URL)
    sync_client.drop_database(TEST_DB)
    set_checkpointer(None)
    await services.start_execution_services()
    try:
        yield sync_client[TEST_DB]
    finally:
        await services.stop_execution_services()
        set_checkpointer(None)
        sync_client.drop_database(TEST_DB)
        sync_client.close()


@pytest.fixture
def scripted_model(monkeypatch):
    """Install a scripted chat model in place of the provider-backed models."""
    from app.agent import models as agent_models
    from tests.agent_fakes import ScriptedChatModel

    def install(script):
        model = ScriptedChatModel(script=list(script))

        async def fake_build_chat_models(project):
            return [model]

        monkeypatch.setattr(agent_models, "build_chat_models", fake_build_chat_models)
        return model

    return install


def pytest_collection_modifyitems(config, items):
    """Run the integration tests first, as one consecutive block.

    They share one event loop for the whole session, because the MongoDB
    driver client and the runtime worker pools bind to the loop they are
    first used on. Several older tests call ``asyncio.run``, which closes its
    loop and clears the current one; if those ran in between, the next
    integration test would get a fresh loop and the shared clients would fail
    with "attached to a different loop".
    """
    integration = [item for item in items if item.get_closest_marker("integration")]
    others = [item for item in items if not item.get_closest_marker("integration")]
    items[:] = integration + others
