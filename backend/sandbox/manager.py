from contextlib import asynccontextmanager

from vercel.sandbox import get_or_create_sandbox
from vercel.sandbox._internal.options import SandboxServiceOptions
from vercel._internal.core.session import (
    SdkSession,
    bind_active_session,
    reset_active_session,
)

from sandbox.config import get_vercel_credentials


@asynccontextmanager
async def get_project_sandbox(project_id: str):

    sandbox_name = f"taut-{project_id}"

    credentials = get_vercel_credentials()

    async def credentials_factory():
        return credentials

    session = SdkSession(
        service_options={
            SandboxServiceOptions: SandboxServiceOptions(
                credentials_factory=credentials_factory,
            )
        }
    )

    token = bind_active_session(session)

    try:
        sandbox, created = await get_or_create_sandbox(
            name=sandbox_name,
            persistent=True,
        )

        yield sandbox, created

    finally:
        reset_active_session(token)