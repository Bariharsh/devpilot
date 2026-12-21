"""Read-only GitHub tools. Keep stdout reserved for MCP messages."""
import os
from typing import Annotated, Any, Literal

import httpx
from mcp.server import MCPServer
from pydantic import Field

mcp = MCPServer("DevPilot GitHub")
Owner = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9-]{0,38}$")]
Repo = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_.-]{1,100}$")]
Page = Annotated[int, Field(ge=1)]


async def github(path: str, **params):
    headers = {"Accept": "application/vnd.github+json"}
    if token := os.getenv("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    try:
        async with httpx.AsyncClient(base_url="https://api.github.com", headers=headers,
                                     timeout=15) as client:
            response = await client.get(path, params=params)
    except httpx.RequestError as exc:
        raise ValueError("Could not reach GitHub. Check your connection.") from exc
    if not response.is_success:
        errors = {
            401: "GitHub rejected GITHUB_TOKEN.",
            403: "GitHub denied access. Check permissions and rate limits.",
            404: "Repository or account not found or inaccessible.",
            409: "Repository may have no commits yet.",
            429: "GitHub rate limit reached. Retry later.",
        }
        raise ValueError(errors.get(response.status_code, f"GitHub HTTP {response.status_code}"))
    return response.json()


def repository_path(owner, repo):
    if repo in {".", ".."}:
        raise ValueError("Invalid repository name.")
    return f"/repos/{owner}/{repo}"


def summary(item):
    return {key: item[key] for key in (
        "full_name", "description", "language", "stargazers_count",
        "default_branch", "html_url", "updated_at"
    )}


@mcp.tool()
async def list_repositories(owner: Owner, page: Page = 1) -> dict[str, Any]:
    """List public repositories for an account. Pass only a username as owner. Returns 10 per page."""
    rows = await github(f"/users/{owner}/repos", sort="updated", per_page=10, page=page)
    return {"page": page, "repositories": [summary(row) for row in rows]}


@mcp.tool()
async def get_repository_details(owner: Owner, repo: Repo) -> dict[str, Any]:
    """Get repository metadata including stars, primary language and default branch."""
    return summary(await github(repository_path(owner, repo)))


@mcp.tool()
async def list_issues(owner: Owner, repo: Repo, state: Literal["open", "closed", "all"] = "open",
                      page: Page = 1) -> dict[str, Any]:
    """Read one page of 20 GitHub entries, excluding PRs. An empty page can contain only PRs."""
    rows = await github(repository_path(owner, repo) + "/issues", state=state,
                        per_page=20, page=page)
    return {"page": page, "issues": [
        {key: row[key] for key in ("number", "title", "state", "html_url")}
        for row in rows if "pull_request" not in row
    ]}


@mcp.tool()
async def get_commit_history(owner: Owner, repo: Repo, page: Page = 1) -> dict[str, Any]:
    """Read recent commits, 10 per page. For fastapi/fastapi pass owner="fastapi", repo="fastapi"."""
    rows = await github(repository_path(owner, repo) + "/commits", per_page=10, page=page)
    return {"page": page, "commits": [
        {"sha": row["sha"], "title": row["commit"]["message"].partition("\n")[0],
         "url": row["html_url"]} for row in rows
    ]}


@mcp.tool()
async def count_repository_files(owner: Owner, repo: Repo) -> dict[str, Any]:
    """Count tracked files in all folders on a repository's default branch."""
    path = repository_path(owner, repo)
    tree = await github(f"{path}/git/trees/HEAD", recursive="1")
    if tree["truncated"]:
        raise ValueError("GitHub returned an incomplete tree. An exact count is unavailable.")
    return {"repository": f"{owner}/{repo}", "tree_sha": tree["sha"],
            "file_count": sum(entry["type"] == "blob" for entry in tree["tree"])}


if __name__ == "__main__":
    mcp.run(transport="stdio")
