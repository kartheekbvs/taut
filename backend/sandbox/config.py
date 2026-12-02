import os

from dotenv import load_dotenv
from vercel.sandbox import SandboxCredentials

load_dotenv()


class SandboxConfigurationError(RuntimeError):
    pass


def get_vercel_credentials() -> SandboxCredentials:
    token = os.getenv("VERCEL_TOKEN")
    team_id = os.getenv("VERCEL_TEAM_ID")
    project_id = os.getenv("VERCEL_PROJECT_ID")

    missing = [
        name
        for name, value in {
            "VERCEL_TOKEN": token,
            "VERCEL_TEAM_ID": team_id,
            "VERCEL_PROJECT_ID": project_id,
        }.items()
        if not value
    ]

    if missing:
        raise SandboxConfigurationError(
            f"Missing Vercel environment variables: {', '.join(missing)}"
        )

    return SandboxCredentials(
        token=token,
        team_id=team_id,
        project_id=project_id,
    )