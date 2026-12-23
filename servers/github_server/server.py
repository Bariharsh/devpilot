"""GitHub tools with separately approved issue creation. Keep stdout reserved for MCP messages."""
import asyncio
import base64
import json
import os
from urllib.parse import quote
from typing import Annotated, Any, Literal

import httpx
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

if __package__:
    from .advanced import register
else:
    from advanced import register

mcp = MCPServer("DevPilot GitHub")
Owner = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9-]{0,38}$")]
Repo = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_.-]{1,100}$")]
Page = Annotated[int, Field(ge=1)]


async def get_with_retry(client, path, params):
    """Retry a transient GET once. Never replay a write or a throttled request."""
    try:
        response = await client.get(path, params=params)
    except (httpx.ConnectError, httpx.TimeoutException):
        pass
    else:
        if response.status_code not in {502, 503, 504} or "retry-after" in response.headers:
            return response
    await asyncio.sleep(0.5)
    return await client.get(path, params=params)


class GitHubError(ToolError, ValueError):
    """Expected API failures with safe messages for MCP clients."""


async def github(path: str, *, payload=None, **params):
    headers = {"Accept": "application/vnd.github+json"}
    if token := os.getenv("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    try:
        async with httpx.AsyncClient(base_url="https://api.github.com", headers=headers,
                                     timeout=15) as client:
            if payload is None:
                response = await get_with_retry(client, path, params)
            else:
                response = await client.post(path, json=payload)
    except httpx.RequestError as exc:
        if payload is not None:
            raise GitHubError("Issue status unknown. Check GitHub before retrying.") from exc
        raise GitHubError("Could not reach GitHub. Check your connection.") from exc
    if not response.is_success:
        if response.status_code in {403, 429, 503}:
            retry = response.headers.get("retry-after")
            reset = response.headers.get("x-ratelimit-reset")
            if retry:
                raise GitHubError(f"GitHub rate limit. Retry after {retry} seconds.")
            if reset and response.headers.get("x-ratelimit-remaining") == "0":
                raise GitHubError(f"GitHub rate limit. Reset at Unix time {reset}.")
        if response.status_code == 404 and path.startswith("/repos/"):
            target = "/".join(path.split("/")[2:4])
            raise GitHubError(
                f"GitHub 404 for {target}. Check /repo OWNER/REPO and the requested resource. "
                "For private repositories use --authenticated with a token that has access."
            )
        errors = {
            422: "GitHub rejected the request. Check fields and repository settings.",
            401: "GitHub rejected GITHUB_TOKEN.",
            403: "GitHub denied access. Check permissions and rate limits.",
            404: "Repository or account not found or inaccessible.",
            409: "Repository may have no commits yet.",
            429: "GitHub rate limit reached. Retry later.",
        }
        raise GitHubError(errors.get(response.status_code, f"GitHub HTTP {response.status_code}"))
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


@mcp.tool()
async def file_manifest(owner: Owner, repo: Repo) -> dict[str, Any]:
    """Return regular file paths and Git blob IDs from the default branch."""
    tree = await github(repository_path(owner, repo) + "/git/trees/HEAD", recursive="1")
    files = {}
    partial = tree["truncated"]
    for row in tree["tree"]:
        if row["type"] != "blob" or row.get("mode") == "120000":
            continue
        if len(files) >= 2000:
            partial = True
            break
        if row["path"].isprintable():
            files[row["path"]] = row["sha"]
    return {"files": files, "partial": partial, "tree_sha": tree["sha"]}


def require_token():
    if not os.getenv("GITHUB_TOKEN"):
        raise ValueError("Set GITHUB_TOKEN and use --authenticated.")


@mcp.tool()
async def list_my_repositories(page: Page = 1) -> dict[str, Any]:
    """List repositories accessible to the signed-in user, including private ones."""
    require_token()
    rows = await github("/user/repos", sort="updated", per_page=10, page=page)
    return {"page": page, "repositories": [dict(summary(r), private=r["private"]) for r in rows]}


def contents_path(owner, repo, path):
    if path and any(part in ("", ".", "..") for part in path.split("/")):
        raise ValueError("Use a repository-relative path without dot segments.")
    root = repository_path(owner, repo) + "/contents"
    return root + "/" + quote(path, safe="/") if path else root


@mcp.tool()
async def list_directory(owner: Owner, repo: Repo, path: str = "", page: Page = 1) -> dict[str, Any]:
    """Explore a directory on the default branch. Omit path for the root."""
    rows = await github(contents_path(owner, repo, path))
    if not isinstance(rows, list):
        raise ValueError("Expected a directory. Use read_file for a file.")
    start = (page - 1) * 50
    return {"entries": [{"path": r["path"], "type": r["type"]} for r in rows[start:start+50]],
            "has_more": len(rows) > start + 50, "possibly_incomplete": len(rows) >= 1000}


@mcp.tool()
async def read_file(owner: Owner, repo: Repo, path: str, offset: Annotated[int, Field(ge=0)] = 0) -> dict[str, Any]:
    """Read up to 6000 characters of a UTF-8 file. Continue using next_offset."""
    item = await github(contents_path(owner, repo, path))
    if isinstance(item, list) or item.get("encoding") != "base64":
        raise ValueError("Expected a file with inline content. Check path and file size.")
    content = base64.b64decode(item["content"]).decode("utf-8")
    if "\x00" in content:
        raise ValueError("Binary file unsupported.")
    end = offset + 6000
    return {"path": path, "sha": item["sha"], "text": content[offset:end],
            "next_offset": end if end < len(content) else None}


@mcp.tool()
async def search_code(owner: Owner, repo: Repo, query: str, page: Page = 1) -> dict[str, Any]:
    """Find paths containing search terms within one repository. Requires authentication."""
    require_token()
    if not query.strip() or ":" in query:
        raise ValueError("Supply search terms without search qualifiers.")
    repository_path(owner, repo)
    result = await github("/search/code", q=f"repo:{owner}/{repo} {query}", page=page, per_page=10)
    return {"incomplete": result["incomplete_results"], "matches": [
        {"path": r["path"], "url": r["html_url"]} for r in result["items"]
        if r["repository"]["full_name"].lower() == f"{owner}/{repo}".lower()]}


@mcp.tool()
async def list_pull_requests(owner: Owner, repo: Repo, state: Literal["open", "closed", "all"] = "open",
                             page: Page = 1) -> dict[str, Any]:
    """List pull requests with numbers and titles, ten per page."""
    rows = await github(repository_path(owner, repo) + "/pulls", state=state, page=page, per_page=10)
    return {"pull_requests": [{k: row[k] for k in ("number", "title", "state", "html_url")} for row in rows]}


@mcp.tool()
async def get_pull_request_diff(owner: Owner, repo: Repo, number: Annotated[int, Field(ge=1)],
                                page: Page = 1) -> dict[str, Any]:
    """Review changed files and patch previews for a pull request, five files per page."""
    rows = await github(f"{repository_path(owner, repo)}/pulls/{number}/files", page=page, per_page=5)
    files = []
    for row in rows:
        patch = row.get("patch") or ""
        files.append({"path": row["filename"], "status": row["status"], "additions": row["additions"],
                      "deletions": row["deletions"], "patch": patch[:2000],
                      "truncated_or_missing": not patch or len(patch) > 2000})
    return {"files": files, "page": page, "may_have_more": len(rows) == 5}


@mcp.tool()
async def create_issue(owner: Owner, repo: Repo, title: str, body: str = "") -> dict[str, Any]:
    """Create one issue only after the DevPilot CLI approves this exact draft."""
    require_token()
    draft = dict(owner=owner, repo=repo, title=title, body=body)
    if not title.strip() or json.loads(os.environ.pop("DEVPILOT_APPROVED_ISSUE", "null")) != draft:
        raise ValueError("Issue creation requires one-time approval through the CLI.")
    result = await github(repository_path(owner, repo) + "/issues", payload={"title": title, "body": body})
    return {"number": result["number"], "url": result["html_url"]}



register(mcp, get_repository_details, get_commit_history)

if __name__ == "__main__":
    mcp.run(transport="stdio")
