# DevPilot

DevPilot is a Python command-line assistant for exploring local code and GitHub
repositories. You can call tools directly, ask a model to choose tools, or plan
a change and review the proposed edits. This guide uses DevPilot's own source
as the practice project.

[First run](#first-run) · [Learning path](#learning-path) · [Architecture](#architecture) · [Quality metrics](#quality-metrics) · [Troubleshooting](#troubleshooting)

## First run

Install [uv](https://docs.astral.sh/uv/) and open a terminal in the repository
root, the directory containing `pyproject.toml` and `uv.lock`. DevPilot requires
Python 3.14 or newer. The first sync needs internet access to download missing
dependencies. Both exercises below work offline after installation.

```bash
uv sync --locked
uv run python -m client.cli --trace --schema list_issues
uv run python -m client.cli --workspace . --no-auto-rag --trace list_directory '{"path":"client"}'
```

**Read the two traces side by side.** The first command starts the GitHub
server and shows the input schema for `list_issues`. Look for `owner` and
`repo`. The client discovered what it could ask for without contacting GitHub.

The second command starts the local server. The dot sets the workspace to
your current directory. Look for these entries among the output.

```text
→ initialize
→ tools/list
→ tools/call list_directory "client"
```

You should see `client/agent.py` in the returned paths. The statistics should
show one MCP tool call and zero model calls. Try changing `client` to
`evaluations` in the JSON. Predict which part of the trace will change.

### What to install next

| Goal | Additional setup |
| --- | --- |
| Read public GitHub data | Internet access. Most read tools work without a token. |
| Ask questions in natural language | [Choose Groq or Ollama](#providers). Groq is the default and may receive source excerpts. |
| Access private repositories | [Configure GitHub access](#github-access) and use `--authenticated`. A Groq key cannot grant repository access. |
| Search by meaning | [Start PostgreSQL and Ollama](#retrieval) for the local index and embeddings. |
| Inspect traces or score answers | Follow the optional [observability](#tracing) or [evaluation](#scoring) setup when you reach those lessons. |

Examples use the repository root unless a lesson explicitly switches to
`client/`. In that directory, `uv run cli.py --workspace ..` selects the same
workspace as `uv run python -m client.cli --workspace .` from the root.
Commands starting with `/` belong at the interactive `You>` prompt.

## Learning path

Each row is a practical checkpoint. Start with the leftmost link and use the
question to decide when to move on.

| Lesson | Question to answer by experimenting |
| --- | --- |
| 1. [MCP session](#session) and [public GitHub calls](#public-github) | Which messages happen before a tool runs? |
| 2. [Model selection](#providers) and [argument repair](#repair) | How does a question become separate owner and repo arguments? |
| 3. [Chat history](#history) and [GitHub permissions](#github-access) | What survives a restart, and who confirms an issue before posting? |
| 4. [Advanced MCP](#advanced) and [integrated CLI](#integrated) | When would you use a tool, resource, prompt, sampling or elicitation? |
| 5. [Local navigation](#local-project) and [server routing](#routing) | Which server should answer a question about an uncommitted file? |
| 6. [Automatic indexing](#automatic) and [RAG](#retrieval) | Can you find the supporting line before asking for an answer? |
| 7. [LangGraph](#supervision) and [development workflows](#workflows) | Where does a plan pause for approval, and how do you recover from a bad edit? |
| 8. [Langfuse](#tracing) and [retrieval traces](#rag-traces) | Did the time go into searching, generating or retrying? |
| 9. [Datasets](#datasets), [RAGAS](#scoring) and [agent evaluation](#agent-eval) | Did the agent choose the right tool, retrieve evidence and answer correctly? |
| 10. [Regression tests](#regression), [CI](#ci) and [benchmarks](#benchmarks) | Can you make a change faster while preserving quality? |

## Architecture

The **Model Context Protocol (MCP)** defines how a client discovers and uses
capabilities offered by a server. DevPilot hosts the client. For the first
exercise the client starts a server process and exchanges messages over its
standard input and output, a transport called **stdio**.

```text
Terminal → CLI
            ├── direct command → named tool
            └── question → agent or workflow → selected tools
                                      │
                       MCP client and session
                         ├── GitHub server → GitHub API
                         └── local server  → workspace files
                                          → optional search index
```

Follow one question through the implementation.

1. **Choose the task.** [The CLI](client/cli.py) parses flags.
   [The connection](client/connection.py) opens the session and negotiates capabilities.
2. **Choose the action.** For model-driven questions, [the agent](client/agent.py)
   uses LangChain to give the model tool descriptions and receive structured
   calls. [The supervisor](client/supervisor.py) uses LangGraph to coordinate
   multi-step work. A direct command already names its tool.
3. **Run the tool.** [The runtime](client/runtime.py) handles calls and results.
   The [GitHub server](servers/github_server/server.py) and
   [local server](servers/codebase_server/server.py) implement the operations.
   A tool name such as `read_file` can exist on both servers. Check the route.
4. **Ground an answer.** In retrieval-augmented generation (RAG),
   [search](servers/codebase_server/rag.py) retrieves excerpts before generation.
   [Citation checks](client/citations.py) help verify the answer against those
   excerpts. A valid line reference alone cannot establish every claim.

## Quality metrics

Use a trace to explain a single request. Use a dataset of questions with known
answers to find recurring failures. Use a benchmark to compare changes on the
same questions.

| Measurement | How to interpret it |
| --- | --- |
| Hit@5 | Did any expected evidence appear in the first five matches? |
| MRR@5 | How early did the first correct match appear? Rank two earns 0.5 and a miss earns zero. Average over questions. |
| Evidence recall | What fraction of all required evidence did search return? |
| Answer accuracy | How often did the answer pass the fixture's grading rules? |
| Median and p95 latency | How long did a typical request take, and how slow were the slowest few percent? |

For example, if a question needs two lines and only one appears at rank two,
the query gets a hit, a reciprocal rank of 0.5 and 50% evidence recall. Check
the missing line before switching generators.

## Troubleshooting

| Symptom | First check |
| --- | --- |
| GitHub returns 404 | Check the exact owner, repository and resource. Private repositories can also return 404 without access. |
| Local file missing | Check `--workspace` and use a relative path returned by `/tree`. Symlinks may be rejected. |
| Groq rate limit | Check the retry interval and model calls in the trace. Use a direct tool for a known operation. |
| RAG cannot verify an answer | Run `/semantic` with the same question and inspect the returned paths and lines. Check the [index setup](#retrieval) if search is unavailable. |
| No spans in the dashboard | The first trace demo runs in memory. Follow the [dashboard exercise](#tracing) to enable export. |

<a id="public-github"></a>

## Try public GitHub tools

Run these commands from the devpilot directory with uv installed.

```bash
uv sync --locked
uv run python -m client.cli
uv run python -m client.cli get_repository_details '{"owner":"octocat","repo":"Hello-World"}'
uv run python -m client.cli list_repositories '{"owner":"octocat"}'
uv run python -m client.cli list_issues '{"owner":"octocat","repo":"Hello-World","state":"closed","page":1}'
uv run python -m client.cli get_commit_history '{"owner":"octocat","repo":"Hello-World"}'
```

The client launches the server automatically. Each command creates a new session.
For authenticated requests, pass `--authenticated` and set `GITHUB_TOKEN` with only the
read permissions you need. Keep tokens out of source files and tool arguments.
Use `list_repositories` for public listings and `list_my_repositories` for authenticated listings.

## Follow a request

1. Open [client/cli.py](client/cli.py). The client starts the server in a child
   process. Standard input and output carry MCP messages. Logs go to stderr.
2. Find `session.initialize()` in [connection.py](client/connection.py). The two sides agree on a protocol version
   and exchange capabilities before the first tool request.
3. Run the client without arguments. It calls `list_tools()` and prints the
   names and descriptions advertised by the server. To inspect the schema for one tool,
   run `uv run python -m client.cli --schema list_issues`.
4. Run the issues command. The client sends the tool name and JSON arguments
   through `call_tool()`. Look for the matching `@mcp.tool()` in
   [server.py](servers/github_server/server.py). The SDK validates the inputs,
   then the handler sends an HTTP GET to GitHub and filters out pull requests.
5. Change the page to 0. The SDK should reject the input before GitHub is called.
   Compare this with requesting a missing repository, which reaches GitHub.

## Offline tests

```bash
uv run python -m unittest -v
```

The tests cover issue filtering, pagination arguments, invalid repository names,
access errors and commit titles. Live examples require internet access and count
against GitHub API rate limits. Issue pages can be short or empty because GitHub
paginates before DevPilot filters out pull requests.

<a id="session"></a>

## Lab 1 — Watch a session

Run each command from the devpilot directory. The first two work offline.

```bash
uv run python -m client.cli --trace --schema list_issues
uv run python -m client.cli --trace list_issues '{}'
uv run python -m client.cli --trace list_issues '{"owner":"octocat","repo":"Hello-World"}'
```

Compare the last step in each trace.

- Schema inspection stops after `tools/list`. Find the required fields and the default for `state`.
- The empty object reaches `tools/call`. The server rejects it before calling GitHub. An error exit is expected.
- Valid arguments let the server request issues from GitHub.

The trace summarizes SDK operations on stderr and leaves JSON results on stdout.
It adds an explicit discovery step before calls so you can see which tools the server advertises.

<a id="providers"></a>

## Lab 2 — Choose a model provider

For Groq, [create an API key](https://console.groq.com/keys). From the devpilot
directory, run `cp -n .env.example .env` and set `GROQ_API_KEY` in the local
`.env` file. An exported environment variable takes precedence. Keep your key
out of prompts, screenshots and commits.

By default, `--ask` sends your question, tool schemas and public GitHub results
to Groq using `openai/gpt-oss-120b`. Requests count against your Groq quota.
To keep model inference local, run Ollama and use `--provider ollama`
(default model `llama3.2`). Use `--model` to override either provider's model.

```bash
uv run python -m client.cli --trace --ask "What is the default branch of octocat/Hello-World?"
uv run python -m client.cli --provider ollama --ask "How many files are in octocat/Hello-World?"
```

If your terminal is already inside devpilot/client, use this form.

```bash
uv run cli.py --trace --ask "What is the default branch of octocat/Hello-World?"
```

Follow the trace alongside [agent.py](client/agent.py).

1. The MCP client discovers tools. `mcp_tool()` wraps each allowed read tool as a
   LangChain `StructuredTool` using its original JSON input schema.
2. LangChain's `create_agent()` runs the model and tool loop. `ChatGroq` or `ChatOllama`
   sends the question and tool definitions to the selected model. The
   `check_calls` middleware checks each batch before any tool in it runs.
3. Each wrapper calls `session.call_tool()` on the existing MCP session.
   LangChain sends the results back to the model for the next step.
   One question can trigger up to four calls, including parallel requests.
4. The model returns text. Check for a successful tools/call in the trace
   before relying on repository facts. Models can skip tools or make mistakes.

Each --ask starts a fresh session. The token is omitted unless you pass --authenticated.
By default GitHub receives anonymous API requests. Direct MCP tool commands work without
either model provider or a Groq key.

<a id="repair"></a>

## Lab 3 — Repair tool arguments and count files

From devpilot/client, compare agent mode with a direct call.

```bash
uv run cli.py --trace --ask "How many files are in Bariharsh/vetra?"
uv run cli.py count_repository_files '{"owner":"Bariharsh","repo":"vetra"}'
uv run cli.py --trace --ask "Show me recent commits in fastapi/fastapi"
```

The server requests the recursive Git tree at HEAD. It counts tracked blob
entries, including symlinks, and excludes directories and submodules. A
truncated tree raises an error because it cannot give an exact count.

In agent mode, [prepare](client/arguments.py) uses the discovered tool schema.
When both fields contain `fastapi/fastapi`, it splits the full name into
`owner="fastapi"` and `repo="fastapi"`. It also converts a numeric page
string to an integer. A conflicting owner or a schema error returns feedback
to the model before any network request to GitHub. One correction is allowed
per question within the four-call budget. Transient GET failures can be retried once.
Direct calls always use the server's original validation.

<a id="history"></a>

## Lab 4 — Follow-up questions and saved conversations

From devpilot/client, start a temporary chat with `uv run cli.py --chat`.
For a conversation you can reopen, give it a name.

```bash
uv run cli.py --chat --thread-id vetra --trace
```

1. Ask “Describe Bariharsh/vetra in one sentence.”
2. Ask “What is its default branch?” Watch the trace for the previous turn count.
3. Type `/exit`, rerun the same command and ask “Which repository were we discussing?”
4. Type `/clear` to delete the current thread's local checkpoints. Other threads remain.

The CLI keeps MCP sessions open during chat. [chat.py](client/chat.py) chooses
a LangGraph checkpointer. Temporary chat uses InMemorySaver. Named threads
use AsyncSqliteSaver in `.devpilot/chat.sqlite`. Provider names are part of
the thread key, so `--provider ollama` and Groq have separate conversations.
Each call to [ask](client/agent.py) gets the same saver and thread key, but
a fresh tool budget. LangGraph restores state and appends the new message.
Before a new turn the model gets up to six previous completed question and
answer pairs. Old raw tool responses are dropped from the active context.
This is a turn limit, not a token limit. One-shot `--ask` stays independent.

Named chats store unencrypted checkpoints including earlier tool results on
disk, even after they leave the active context. The database directory is
ignored by Git. Groq receives recent context when you use it. Clearing local
history cannot retract requests already sent to a provider.

<a id="github-access"></a>

## Lab 5 — GitHub authentication, files and pull requests

Run these from devpilot/client. Start with a public repository.

```bash
uv run cli.py list_directory '{"owner":"fastapi","repo":"fastapi","path":"fastapi"}'
uv run cli.py read_file '{"owner":"fastapi","repo":"fastapi","path":"README.md"}'
uv run cli.py list_pull_requests '{"owner":"fastapi","repo":"fastapi"}'
uv run cli.py get_pull_request_diff '{"owner":"fastapi","repo":"fastapi","number":16996}'
```

Directory pages have 50 entries. GitHub's contents endpoint can stop at 1000.
Files are returned in 6000-character chunks. Pass next_offset as offset to
continue. PR previews contain five files per page and up to 2000 characters
per patch. Check the flags for missing or shortened data before reviewing.

### Add repository access

1. [Create a fine-grained token](https://github.com/settings/personal-access-tokens/new).
   Select the repositories you need and set an expiration. Start with read access
   to Contents, Issues and Pull requests. Enable Issues write only for posting.
2. Add `GITHUB_TOKEN=...` on a new line in devpilot/.env. Preserve GROQ_API_KEY.
   The exported environment variable takes precedence. Keep secrets out of prompts.
3. Test a direct command. These calls do not use an LLM.

```bash
uv run cli.py --authenticated list_my_repositories
uv run cli.py --authenticated search_code '{"owner":"Bariharsh","repo":"devpilot","query":"create_agent"}'
```

The CLI passes the token only to the GitHub subprocess when explicitly enabled.
The server adds a Bearer header. Without the flag even an exported token is
ignored. Authenticated chat has separate history from anonymous chat.
Using --authenticated with --ask or --chat allows the model to request data
from any repository accessible to the token. Groq receives those results.
Use direct commands or --provider ollama for local processing. Named threads
store tool results in SQLite. Avoid sensitive data in traces and prompts.

### Review an issue draft

In authenticated chat, ask to open an issue and supply a title and optional body.
The terminal previews the exact draft. Type `create` (any capitalization) to approve or press Enter
to cancel. A single issue runs separately from read tools and returns its URL
directly. You can also use the direct command below.

```bash
uv run cli.py --authenticated create_issue '{"owner":"Bariharsh","repo":"devpilot","title":"Improve getting started","body":"Add a sample trace."}'
```

Review the JSON. Type `create` (any capitalization) to publish or press Enter to cancel.
The server consumes approval once and checks every field before sending a POST.
If the connection drops, check GitHub before retrying to avoid duplicates.

<a id="advanced"></a>

## Lab 6 — Advanced MCP

Run these commands in devpilot/client. The lab shares the GitHub server with
the regular CLI. It uses anonymous GitHub reads and defaults to stdio.

```bash
uv run lab.py
uv run lab.py --read devpilot://guide
uv run lab.py --read devpilot://repos/Bariharsh/vetra
uv run lab.py --prompt review_pr --arguments '{"owner":"fastapi","repo":"fastapi","number":16996}'
uv run lab.py --prompt onboard --arguments '{"owner":"Bariharsh","repo":"vetra"}'
uv run lab.py --brief Bariharsh/vetra
uv run lab.py --brief Bariharsh/vetra --elicit --sample
```

- **Discovery** shows the negotiated protocol version, server capabilities,
  resources, templates and prompts. The client only advertises the optional
  callbacks selected for that invocation.
- **Resources** return data for a URI. The guide is static. The template
  validates the owner and repository and fetches GitHub metadata.
- **Prompts** render reusable messages. Rendering a PR review does not run it
  or consume model credits.
- **Progress** travels as notifications during the brief. Progress goes to
  stderr and JSON goes to stdout.
- **Elicitation** asks the client for a focus. A blank answer cancels.
- **Sampling** lets the server request model output from the client. The client
  displays the focus and titles and asks for yes before sending them to Groq.
  A declined sample keeps the underlying data. The installed SDK marks sampling
  deprecated. This compatibility example is separate from normal agent chat.

Follow [lab.py](client/lab.py) and [advanced.py](servers/github_server/advanced.py)
side by side. The client initiates a tool call and can handle requests from
the server before the tool finishes.

### Streamable HTTP on localhost

From the devpilot root, use one Bash terminal so both processes inherit the
same temporary token. Stop the background server when finished.

```bash
export DEVPILOT_MCP_TOKEN="$(openssl rand -hex 32)"
uv run python -m servers.github_server.http_server &
server_pid=$!
# Wait for the startup message.
uv run python -m client.lab --http
uv run python -m client.lab --http --read devpilot://guide
kill "$server_pid"
unset DEVPILOT_MCP_TOKEN
```

The endpoint is http://127.0.0.1:8765/mcp. The local bearer token is independent
of GitHub and Groq. This lab uses a shared secret without OAuth discovery or
TLS. Keep it on loopback. The HTTP entry point strips GitHub credentials and
issue approval. Use the regular CLI for private repositories and writes.

### MCP Inspector

From the devpilot root, inspect the stdio server independently with Node and npx.

```bash
env -u GITHUB_TOKEN -u GROQ_API_KEY npx --yes @modelcontextprotocol/inspector --cli .venv/bin/python -m servers.github_server.server --method resources/list
```

<a id="integrated"></a>

## Phase 8.5 — Use the integrated CLI

Run these from devpilot/client. Start with a public repository.

```bash
uv run cli.py --chat --repo Bariharsh/vetra --thread-id learning --trace
```

Enter each line separately. Repeat the overview within 60 seconds.

```text
/repo
/overview
/overview
How many files does it contain?
/metadata
/brief
/refresh
/exit
```

The first overview fetches repository details, the first root directory page,
recent commits and open issues concurrently. The output shows up to five
commit titles and five issue titles. Individual errors are shown alongside
successful results. The second overview reuses successful reads. These shortcuts
do not invoke an LLM. The repository selection carries over to the agent,
but the raw shortcut responses do not enter the model's conversation history.

| Command | What happens |
| --- | --- |
| `/repo owner/name` or `Switch to owner/name` | Select a repository. Use `/repo` to check it. |
| `/catalog` | Show tools, resources, templates and prompts discovered at startup. |
| `/metadata` | Read the active repository's MCP resource. |
| `/onboard` | Render the discovered onboard prompt and ask the agent to run it. |
| `/review 123` | Use the PR review prompt and available tools. Review coverage depends on the four-call budget. |
| `/brief` | Show progress and ask for a focus in a terminal. Blank input cancels. |
| `/refresh` | Discard cached reads. |
| `/clear` | Reset the thread, active repository and cache. |

A single owner/repo mention can update the selection. Check it with `/repo`
when a file path looks like a repository. Named threads store the selection in
SQLite separately from trimmed message history. Explicit `--repo` overrides it.

### One-shot commands

```bash
uv run cli.py --catalog
uv run cli.py --read devpilot://guide
uv run cli.py --prompt onboard --arguments '{"owner":"Bariharsh","repo":"vetra"}'
uv run cli.py --overview Bariharsh/vetra --stats
uv run cli.py --brief Bariharsh/vetra
uv run cli.py --brief Bariharsh/vetra --sample
uv run cli.py --model auto --stats --ask "List open issues in fastapi/fastapi"
```

The optional sampling demo asks before sending text to Groq. For the loopback
HTTP server in Lab 6, add `--http` to a CLI command. Use stdio for private data
and writes. GitHub issue creation still requires exact terminal approval.

### Where the optimizations live

- [connection.py](client/connection.py) opens the transport, initializes the
  session, registers callbacks and follows discovery cursors. Discovery does
  not grant write access. The model only sees allowed tools.
- [runtime.py](client/runtime.py) shares pending identical reads and keeps up
  to 64 successful tool results for 60 seconds per connection. Keys include
  the tool and all supplied arguments. HEAD can change within that minute.
  Use /refresh for fresh results. Interactive briefs, errors and writes bypass
  the cache. The CLI clears it after an issue attempt.
- [agent.py](client/agent.py) selects direct commands before model inference.
  Groq's optional --model auto chooses GPT-OSS 20B for short list, show and
  default-branch questions and 120B otherwise. Default behavior stays 120B.
- [server.py](servers/github_server/server.py) retries a GitHub GET once on
  connection errors, timeouts or 502/503/504 without Retry-After. It never
  automatically replays a POST, permission failure or rate-limited request.
- --stats and --trace print per-turn wall time, MCP tool calls, cache hits and
  provider-reported LangChain token usage to stderr. Elapsed time excludes
  startup and includes in-turn input. Token figures exclude the separate
  sampling callback. Missing provider usage is marked unavailable.

<a id="local-project"></a>

## Phase 9 — Explore a local project

Run the following from **devpilot/client**. The two dots select the DevPilot
directory one level above the terminal. From devpilot itself, use
`uv run python -m client.cli --workspace . --chat`.

```bash
uv run cli.py --workspace .. --catalog
uv run cli.py --workspace .. --chat --trace
```

Try each command inside chat. These shortcuts work without a model or token.

| Command | MCP tool | What to look for |
| --- | --- | --- |
| `/tree` | get_project_structure | Source paths up to four levels deep by default |
| `/ls client` | list_directory | Files and folders one level below client |
| `/deps` | get_dependencies | Declared packages in the root manifests |
| `/find ask` | find_function | Python definition range and async flag |
| `/search await ask(` | search_code | Call sites with paths, line numbers and snippets |
| `/read client/cli.py` | read_file | Numbered UTF-8 text and the next line to request |
| `/catalog` | Discovery | Tools, resources, templates and prompts |

Use `/exit` to leave chat. Use a direct call for pagination, narrower search
or resource inspection.

```bash
uv run cli.py --workspace .. read_file '{"path":"client/cli.py","start_line":81,"lines":40}'
uv run cli.py --workspace .. search_code '{"path":"client","query":"create_agent","case_sensitive":true}'
uv run cli.py --workspace .. find_function '{"function_name":"ask","path":"client"}'
uv run cli.py --workspace .. --read codebase://tree
uv run cli.py --workspace .. --read codebase://modules/client.agent
uv run cli.py --workspace .. --prompt explain_project
```

### Follow a question through the code

1. [cli.py](client/cli.py) resolves the directory relative to your terminal.
   Without --workspace, commands still use the GitHub server.
2. [connection.py](client/connection.py) starts `servers.codebase_server.server`
   over stdio from DevPilot's own directory. The workspace is passed once
   through the subprocess environment. Tool arguments cannot change it.
3. [server.py](servers/codebase_server/server.py) registers fourteen tools, a static
   resource, a Python module resource template and an onboarding prompt.
4. [agent.py](client/agent.py) handles shortcuts directly. For natural
   language questions LangChain gives the model the local tools' schemas.
   The model requests a tool and the client dispatches it over MCP.
5. [workspace.py](servers/codebase_server/workspace.py) checks paths and
   opens files relative to a directory descriptor. Python's AST parser reads
   syntax without importing the project. This lets find_function distinguish
   a definition from a comment or call. Search_code uses literal text
   across eligible UTF-8 files. Local reads bypass the GitHub cache.

Use `/onboard` in chat to run the prompt through the agent. For a single question:

```bash
uv run cli.py --workspace .. --ask "Where is ask defined? Cite the file and line."
```

### Privacy and limits

- Local mode defaults to Ollama on localhost using llama3.2. Choosing
  `--provider groq` explicitly sends questions and selected source results
  to Groq. Named threads can store snippets in unencrypted SQLite and are
  separated by workspace and provider. Use temporary chat for sensitive work.
- Select a trusted project folder on Linux. The local server supports reviewed text edits. It does not run shell commands,
  authenticate to GitHub or expose a local HTTP endpoint.
  Files can use any extension or no extension. Discovery samples the first 4 KiB,
  then reads, searches, indexing and reviewed edits validate the whole text.
  `/find` uses Python ASTs and heuristic declaration matching for other languages.
  Use `/search` to find literal identifiers when syntax is unfamiliar.
  Hidden names, common secret filenames, build outputs, virtual environments,
  symlinks, multi-link files and special files are excluded. Filters do not
  implement .gitignore or detect credentials embedded in otherwise allowed source.
- Files must be UTF-8 and at most 256 KiB. Reads clip long lines and return
  up to 200 lines. Listing pages have 100 entries. Search stops at 30 matches,
  8 MiB of accepted text, 5000 directory entries or depth 16. Narrow the path
  if results are truncated. Skipped files may include invalid Python.
- Dependency inspection reads pyproject.toml, requirements.txt and package.json
  in the selected directory. It does not install packages or resolve transitive
  versions. The Python module resource returns the first excerpt only.

## Working on a different local project

From devpilot/client, pass the directory you want to work on. Relative paths
start at the terminal's current directory. Quote paths containing spaces.

```bash
uv run cli.py --workspace "/absolute/path/to/My Project" --chat --trace
```

The server runs from DevPilot and reads the selected project's current files.
Use /exit and start a new session with another path to switch projects.
Both project-relative and absolute paths inside the selected folder work.
The workspace boundary and excluded files still apply.

- `/find ask` looks for a Python definition by identifier.
- `/locate github mcp server session` ranks source excerpts by keywords in
  paths, lines and files. This is lexical matching. Try it on DevPilot itself.
- `/search ClientSession` finds literal occurrences.
- A question such as “Where is the MCP session initialized?” goes through the model.
  When it prints a simulated tool call or skips tool use, the client can run
  locate_code and request an answer grounded in real excerpts.

### Groq usage during edits

A single edit can make several model requests. Each may include tool schemas,
conversation history and previous file reads. For common edit instructions such
as "Change the label in src/pages/index.astro", DevPilot sends a smaller tool
list, up to two short earlier exchanges and bounded tool results to Groq.
Use a path and a specific change to reduce searches.

On HTTP 429 the agent retries only the rejected inference once if Groq provides
a Retry-After of at most 15 seconds. Longer waits are reported to the terminal.
If there is no delay header, consult [Groq rate limits](https://console.groq.com/docs/rate-limits).
For exact edits use the command below without consuming model tokens. To use a
local model instead, restart your workspace chat with `--provider ollama`.

### Edit files with an approval preview

Ask for a change in chat, or use a direct JSON draft to bypass the model:

```text
/edit {"path":"notes.md","create":true,"new_text":"First draft.\n"}
/edit {"path":"notes.md","old_text":"First draft.","new_text":"Reviewed draft."}
/read notes.md
```

The terminal shows the workspace and a unified diff with quoted lines so that
whitespace is visible. Type APPLY to approve this single change. Enter or a
noninteractive session cancels. Existing files require exactly one old_text
match. A new file requires an existing parent and a previously unused name.
The server rechecks contents after approval and stages the replacement in the
same directory. Edits replace the file inode and preserve ordinary mode bits.
Review the diff before approving. Terminal operations use a separate server
with its own approval. Local mode defaults to Ollama. Explicit Groq use sends matching
source excerpts to the cloud. File name filters cannot detect embedded secrets.

<a id="routing"></a>

## Switching MCP servers in one chat

From the client directory, launch a workspace chat.

```bash
uv run cli.py --workspace /path/to/project --chat --trace --provider groq
```

```text
What is this local project about?
Use GitHub MCP
/repo fastapi/fastapi
Show recent commits
/where
/local
/tree
/github /overview
```

The chat starts on local files. A rule-based router starts GitHub MCP on
demand for GitHub commands and common requests about commits, issues and pull
requests. Ambiguous follow-ups stay on the active server. Use `/github` or
`/local` alone or before a question to override the route. Ordinary turns use
one server. Separate tool lists and conversation histories prevent a local
file path from being interpreted as a GitHub tool argument from a previous
turn. `/clear` clears both histories and the selected repository.

Public repository reads work without a token. Add `--authenticated` to the
workspace chat command for private GitHub access and approved issue creation.
The GitHub token goes only to the GitHub server. Local edits and issue creation
keep their respective terminal approvals. The selected LLM provider is shared
by both routes. Groq receives questions and any excerpts or results used by
the model. Single-server switching is available in workspace chat.

<a id="automatic"></a>

## Automatic workspace retrieval

Start PostgreSQL with `uv run scripts/postgres.py` from DevPilot. From the client
directory use `uv run cli.py --chat --workspace /path/to/project --trace`.
Ask normal questions without typing `/index` or `/rag`.

- Chat starts indexing in the background, checks again every 30 seconds and
  refreshes after approved edits. Ordinary questions also trigger a freshness
  check. During a long build, chat uses existing MCP file tools.
- If PostgreSQL or embeddings are unavailable, ordinary chat uses local tools
  and retries on later checks. Exiting chat cancels unfinished background work.
- Normal questions can supply up to three retrieved excerpts to the selected
  model. Retrieved ranges show where context came from. Use `/rag` for the
  stricter quotation checks. Explicit `/semantic` and `/rag` wait for indexing.
- One-shot `--ask` questions wait for their refresh. Use `--no-auto-rag` to
  disable background and automatic retrieval while keeping manual commands.
- Index data persists locally. Groq can receive automatically selected excerpts.
  Select only workspaces you trust and use Ollama for local inference.

<a id="retrieval"></a>

## Phase 10 · Local code search and retrieval-augmented generation

With Ollama running, open a terminal in DevPilot. The PostgreSQL helper uses
[pgserver](https://pypi.org/project/pgserver/) in an isolated Python 3.11
environment managed by uv. DevPilot itself stays on Python 3.14.

```bash
uv sync --locked
ollama pull all-minilm
ollama pull llama3.2
uv run scripts/postgres.py
```

Keep that terminal open. In a second terminal in DevPilot, start a chat.
Replace the dot with a quoted project directory to explore another workspace.

```bash
uv run python -m client.cli --workspace . --provider ollama --chat --trace
```

```text
/index
/semantic How does the client connect to the MCP server?
/rag Where does the client save chat history?
/exit
```

- **/index** calls the index_workspace MCP tool. It fingerprints allowed files,
  splits Python at definitions and decorators, and uses short line windows for
  long blocks, other languages and incomplete Python. In basic mode Ollama embeds normalized
  text as 384 numbers. PostgreSQL stores vectors, searchable terms, file paths,
  symbols, hashes and line ranges. Rerun after edits to replace changed chunks
  and remove deleted files in one transaction.
- **/semantic** calls semantic_search. PostgreSQL ranks chunks by pgvector
  cosine distance and English full-text relevance. Reciprocal rank fusion adds
  the two rank contributions. DevPilot rereads the files and skips stale hits.
- **/rag** runs the same retrieval, then can send up to five excerpts and the
  question to the selected model for a single answer outside chat memory.
  Review the retrieved line ranges to verify model claims. Ordinary chat
  remains available without an index.

Index data persists under the DevPilot .devpilot directory after Ctrl+C.
Treat it as sensitive. Workspace filters skip hidden files and common sensitive
names but do not parse .gitignore or detect secrets inside source. Selecting
Groq sends retrieved excerpts to Groq. Embeddings stay local in both modes.

Use smaller directories for large projects. Limits include 256 KiB per file,
16 MiB of scanned text and 4,000 changed chunks per run. Long lines and
embedding inputs are shortened. Keyword matching favors English identifiers.

After indexing DevPilot itself, run the five-question retrieval check and the
optional live integration test with both services running.

```bash
uv run python -m scripts.evaluate_rag
DEVPILOT_TEST_RAG=1 uv run python -m unittest tests.test_rag
```

Hit@5 counts questions whose expected file appears in the first five chunks.
MRR@5 averages the reciprocal of its first rank, with zero for misses.
These checks measure retrieval on a small example, independent of answer quality.

### HNSW and repeated queries

The first automatic or manual refresh upgrades the database. PostgreSQL builds a cosine
HNSW index (m 16, ef_construction 128) and a GIN index for keyword matching.
Search requests up to 64 candidates from each method with ef_search 160.
PostgreSQL can choose an exact scan for small projects. If workspace filtering
leaves too few vector neighbors, DevPilot retries with an exact distance sort.
Approximate search may miss relevant results even when the list is full.

Within one MCP server process, two 128-entry LRU caches reuse query embeddings
and ranked metadata. A committed index change invalidates the affected workspace's
rankings. Each search rechecks source fingerprints, including on cache hits.
Use `/index` to request an immediate refresh. Restarting chat clears
memory caches. Separate CLI invocations start fresh processes.

The retrieval evaluator reports first and repeated query times excluding answer
generation. The cosine cutoff of 0.25 for hits without keyword evidence is a
heuristic. Review citations, especially for questions outside the project.

### Local code models, reranking and citation checks

In the DevPilot directory, install the CPU dependencies and pinned model weights.

```bash
uv sync --locked
uv run python scripts/install_models.py
uv run scripts/postgres.py
```

In a second terminal, start chat and ask a question.

```bash
uv run python -m client.cli --workspace . --chat --trace
```

```text
Where is the DB connection opened?
/rag How does the client load conversation memory?
```

With both models installed, DevPilot uses local quantized ONNX inference.
[Jina v2 base code](https://huggingface.co/jinaai/jina-embeddings-v2-base-code)
maps code and questions to 768-dimensional vectors in a separate PostgreSQL
schema. The original MiniLM index is preserved. Set `DEVPILOT_RAG=basic`
before the CLI command to use the original 384-dimensional Ollama model
and skip neural reranking. This mode is also used without the downloaded files.
Index each mode separately. No model weights are committed.

1. A small vocabulary expands abbreviations such as DB and PR while keeping
   identifiers intact. This rewrite does not resolve conversational references.
2. Hybrid search supplies up to twelve verified candidates to the
   [TinyBERT cross-encoder](https://huggingface.co/Xenova/ms-marco-TinyBERT-L-2-v2).
   It scores question and code together. Its rank is blended with hybrid rank.
   A third 128-entry LRU cache reuses scores for unchanged candidates.
3. Excerpts include up to four neighboring lines per side and up to two related
   simple imports from the first 100 lines. Bounds keep prompts small.
4. For simple questions about an unambiguous uppercase constant, the CLI can
   return the literal assignment directly. Otherwise the model supplies claims
   and quotes. DevPilot checks the excerpt number, exact quote, shared terms,
   numeric values and setting relevance, then computes line references locally.
   Unsupported claims are dropped. These checks cannot prove logical entailment.
   With Groq, expanded excerpts and imports may be sent to the provider.

Run both evaluations from DevPilot. The first needs a current DevPilot index.
The second tests answers against a fixed configuration excerpt with local
Ollama llama3.2, independently of retrieval.

```bash
uv run python -m scripts.evaluate_rag
uv run python -m scripts.evaluate_answers
```

The answer checks cover nine direct configuration lookups, one missing fact and two function questions.
They check expected values and exact lines or abstention. They do not estimate
accuracy on arbitrary code explanations. The neural models increase CPU work
on initial indexing and uncached queries.

<a id="supervision"></a>

## Phase 11 · LangGraph supervisor

Start in `devpilot/client`. Supply your local project directory and the actual
GitHub owner and repository. The following examples use a public test repo.

```bash
uv run cli.py --workspace /path/to/project --chat --trace --provider groq --model auto
```

```text
/servers
/compare octocat/Hello-World
/team octocat/Hello-World compare files, list recent commits and open issues
Compare my local project with octocat/Hello-World and suggest improvements
/team octocat/Hello-World compare files and create a GitHub issue
```

You can also run a single comparison without a chat or LLM key.

```bash
uv run cli.py --workspace /path/to/project --ask "/compare octocat/Hello-World" --trace
```

Use `/team OWNER/REPO TASK` for explicit coordination. In chat, `/repo OWNER/REPO`
or a successful comparison sets the GitHub target for subsequent team requests.
Use `/local` and `/github` to force individual routes.

### How one request runs

```mermaid
flowchart TD
    A[Question] --> B[Supervisor and typed plan]
    B --> C[Local code]
    B --> D[GitHub tree]
    B --> E[Optional retrieval]
    B --> F[Optional commits, issues and PRs]
    C --> G[Verify comparisons]
    D --> G
    E --> G
    F --> G
    G --> H[Report and optional cited analysis]
    H --> I[Finish]
    H --> J[Requested issue draft]
    J --> K[Terminal approval before posting]
```

1. [supervisor.py](client/supervisor.py) uses intent rules and a Pydantic plan.
   LangGraph dispatches the selected workers concurrently. Each writes a
   distinct field in the invocation's shared state. Local and GitHub chat
   histories stay separate.
2. Both MCP servers expose `file_manifest`. Local files are hashed with Git's
   blob framing. GitHub supplies blob IDs from the default branch. Comparison
   is byte-level, so line endings count. A basic comparison makes no model
   requests and sends no local file contents to GitHub.
3. The supervisor discovers tool names at runtime. If a manifest is unavailable,
   it tries a directory listing and marks the comparison partial. If semantic
   retrieval is unavailable, the retrieval worker tries keyword search.
4. The verifier compares matching paths. Partial scans suppress missing-path
   claims and issue creation. The local scan uses the workspace filters,
   16 MiB total and 2,000 files. GitHub returns up to 2,000 regular files.
   A GitHub path outside the local scan may be filtered, binary or oversized.
   Activity workers show up to five items from the first page.
5. Requests for analysis or suggestions sample up to two shared files and
   three local hits. The model has no tools during synthesis. DevPilot checks
   quoted evidence and derives source ranges. These checks cannot establish
   feature completeness. Groq receives the selected excerpts when enabled.
   With `--provider groq --model auto`, team analysis can fall back to local
   Ollama llama3.2 if Groq is rate limited or a key is missing.
6. Explicit requests to create an issue can prepare one aggregate draft for
   observed differences. It includes paths and counts. Review them for private
   information. With `--authenticated` the existing terminal confirmation is
   required before posting. Without it the draft stays local. The supervisor
   never automatically edits files, pushes commits or retries a write.

### Discovering additional MCP servers

Only use a trusted config. Each configured command runs on your computer with
your user permissions. From `devpilot/client`, this sample starts another copy
of DevPilot's GitHub server when you explicitly request it. Save the following
JSON outside projects you index.

```json
{
  "servers": {
    "publicrepo": {
      "command": "uv",
      "args": ["run", "--directory", "..", "python", "-m", "servers.github_server.server"],
      "tools": ["get_repository_details"]
    }
  }
}
```

```bash
uv run cli.py --workspace .. --chat --mcp-config ~/devpilot-servers.json
```

```text
/servers
/mcp publicrepo
/mcp publicrepo get_repository_details {"owner":"octocat","repo":"Hello-World"}
```

The host discovers tool schemas on demand and checks JSON arguments against
them. Only allowlist read tools you trust. These direct commands do not use
DevPilot's built-in write approvals. Extra servers are available for explicit
calls and are outside the supervisor's automatic plan.

<a id="workflows"></a>

## Phase 11.1–11.8 · Workspace development workflows

From DevPilot run `uv sync --locked`. The terminal server requires Linux and
Bubblewrap at `/usr/bin/bwrap`. Start Ollama for local inference. Install
`llama3.2` for general questions and `qwen3:8b` for automatic coding requests,
or set `DEVPILOT_CODER_MODEL` to an installed coding model. From `client` run

```bash
uv run cli.py --workspace "/path/to/project" --chat --provider ollama --model auto --trace
```

### Model selection and planning

- `/provider` shows the current choice. Use `/provider groq auto`,
  `/provider ollama` or `/provider ollama llama3.2` without leaving chat.
  Switching providers separates chat histories. Workspace notes remain shared.
- Groq auto selection uses a smaller model for simple requests and planning,
  a larger model for complex analysis, and local Ollama for coding. If a
  default or automatic Groq call remains rate limited after the short retry,
  DevPilot tracks a cooldown and routes inference to Ollama. Explicit model
  names stay pinned. Tool executions are never replayed to switch providers.
- The estimated per-task budget defaults to 24,000 tokens. Set
  `DEVPILOT_TOKEN_BUDGET` before launching to change it. This is a guardrail,
  not a billing cap. Long tool results and previous turns can be shortened.
- `/plan Read src/main.py then run tests` previews a model-generated plan.
  `/do Read src/main.py then run tests` creates and executes a fresh plan.
  The plan is limited to discovered capabilities and validated arguments.
  Include a repository name such as `owner/repo` and ask about GitHub issues,
  commits or pull requests to make those reads available. Use `/team` for
  comparisons. A plan cannot execute arbitrary shell strings or post issues.

### Multi-file changes and recovery

Use natural language or provide a JSON array of exact replacements.

```text
/edits [{"path":"a.py","old_text":"old","new_text":"new"},{"path":"b.py","create":true,"new_text":"pass\n"}]
/rollback BACKUP_ID
```

One `APPLY` approves the entire preview of up to 12 replacements. The server
checks the reviewed contents, saves before/after snapshots in
`.devpilot/backups`, then replaces files individually. A write failure
triggers reverse-order recovery. This cannot guarantee atomicity across
a crash. Conflicts stop destructive overwrites. Rollback also requires
approval and removes a newly created file only if its contents still match.
Keep backups private. They contain unencrypted source code.

### Terminal and repair loop

`/detect` lists detected project metadata. `/test`, `/build`, `/lint`,
`/git-status`, `/diff` and `/log` use a separate stdio MCP server.
Inspect the exact command and type `RUN` for each execution. Project scripts
can run arbitrary code. Use only projects you trust.

Python uses unittest discovery, compileall and Ruff. Node uses existing npm
scripts. Other languages can still use text editing and search. Each run
has a 90-second timeout and a bounded output tail. Checks run without
network access in a temporary filtered text snapshot with available local
dependencies mounted read-only. Hidden files, large files, binary assets
and excluded paths may be missing. Git commands use the workspace read-only.
If isolation fails, DevPilot stops the command.

`/fix Repair the failing login test` starts with tests, passes failure output
and selected code to the model and requests a reviewed patch. It retries
verification after each accepted patch with at most two repair proposals.
A successful check applies only to that test command and snapshot. Check
the diff for changes to tests. To undo multiple patches, use the reported
rollback IDs in reverse order. With Groq selected, code, project notes and
test output used by the model can leave your machine.

### Memory, relationships and background work

- `/remember Prefer pnpm and preserve the existing design` stores a note.
  Use `/memory`, `/forget ID` and `/forget all` to manage notes.
  Detection records project information. Successful checks after edits record
  a backup reference. These persist per workspace under `.devpilot/projects.sqlite`.
  `/clear` clears chat and jobs, leaving project notes and backups intact.
- `/impact login` traverses a NetworkX graph of Python AST and JavaScript
  and TypeScript Tree-sitter calls and imports. Retrieval includes related
  lines for dependency questions. Names can collide and dynamic calls or
  aliasing can be missed. Treat the results as candidates for review.
- `/background Review how login works` starts a read-only task on the active
  server. Use `/tasks`, `/status 1`, `/results 1` and `/cancel 1`.
  Three jobs can run at once. Up to 30 results stay in memory until chat ends.
  Jobs have no edit, issue creation or terminal approval capabilities.

<a id="tracing"></a>

## Phase 11.9.1 · Your first Langfuse trace

Run from the DevPilot root with the optional observability dependencies.

```bash
uv run --extra observability python scripts/langfuse_demo.py
```

The default exercise stores spans in memory and discards them on exit.
It uses a fixed example and never calls an LLM, GitHub or your workspace.
Open `record_demo` in `scripts/langfuse_demo.py` to follow the steps.

1. The outer context starts the root span `devpilot.demo`. The trace ID groups all work for this request.
2. The nested context creates a child span `demo.route` and records a simulated routing decision for `/tree`.
3. Leaving each context ends the span. The child finishes first.
4. `flush()` drains queued spans before the script checks the trace ID and parent relationship.

Run it twice. The trace ID should change while the two span names stay the same.

### Optional dashboard exercise

Create a project in your Langfuse instance. Add the project's base URL, public key and secret key
to the existing ignored `.env` using the variable names in `.env.example`. Keep the keys private.

```bash
uv run --extra observability python scripts/langfuse_demo.py --send
```

This checks authentication and sends the synthetic trace to that project. Open the printed
link and inspect the child span's input and output. Ordinary DevPilot chats remain unchanged.

## Phase 11.9.2 · Trace a real agent request

From the DevPilot root, use the same three Langfuse settings as the dashboard exercise.

```bash
uv run --extra observability python client/cli.py --workspace . --no-auto-rag --ask /tree --langfuse
```

Find `devpilot.request` in Langfuse. The root span records elapsed time, operation kind
(agent, team or workflow) and status (success, error or cancelled). The SDK also
reports standard instrumentation metadata. This integration omits prompts, answers,
tool arguments, file paths and exception messages. Success means the operation
reported no failure. It does not measure answer quality.

For interactive use replace `--ask /tree` with `--chat`. Each dispatched agent
operation gets a separate trace. A split GitHub and local turn can produce two.
Chat controls such as /exit and direct CLI tool calls are outside these spans.
The SDK batches exports and drains its queue on normal exit. The existing
`--trace` flag only prints local diagnostics and does not enable Langfuse.

Follow the `@telemetry.request` decorators in client/agent.py, client/supervisor.py
and client/workflows.py to client/telemetry.py. The wrapper starts the span before
awaiting the operation and closes it in a finally block, even on failure.

## Phase 11.9.3 · Inspect model attempts

From the DevPilot root, launch a chat with tracing enabled.

```bash
uv run --extra observability python client/cli.py --workspace . --chat --provider groq --model auto --langfuse
```

Compare `/tree` with a natural-language question such as “How does DevPilot select a model?”
Groq may receive matching code. Choose `--provider ollama` for local inference.
In Langfuse open the latest `devpilot.request` and expand `llm.generate`.
Direct commands can finish without a generation. Each LangChain model attempt
has its own duration, model label, provider, fallback flag and status.
Input, output and total tokens appear when the model reports them.
A rate_limited attempt may precede a retry or a successful Ollama fallback.
During a Groq cooldown, only the fallback may appear.

The custom GenerationCallback in client/telemetry.py pairs start and end/error
events by run ID. It exports model identifiers and usage without forwarding
message bodies, generated text, tool arguments or raw exception messages.

<a id="rag-traces"></a>

## Phase 11.9.4 · Follow retrieval across the MCP boundary

Start PostgreSQL with `uv run scripts/postgres.py` if needed. In a second terminal
at the DevPilot root, use an indexed workspace or let the first index complete.

```bash
uv run --extra observability python client/cli.py --workspace . --chat --langfuse --trace
```

Run these commands in the same chat. The first two searches exercise the same
in-memory caches. The final command adds answer generation.

```text
/index
/semantic What calls get_commit_history?
/semantic What calls get_commit_history?
/rag What calls get_commit_history?
```

In Langfuse expand `devpilot.request → mcp.semantic_search → rag.retrieve`.
Compare the child spans across the first two searches.

- Query rewriting records lengths and a change flag. Cache lookups distinguish ranking,
  embedding and reranking. A ranking hit skips query embedding and hybrid search.
- Hybrid search reports candidate counts, similarity range and configured HNSW search
  breadth. PostgreSQL chooses the physical query plan.
- Source validation still runs on cached rankings. Check the stale file count.
- Advanced retrieval reports reranking cache hits and selected counts. Context expansion
  records character counts. Graph retrieval reports added excerpts and, when traversed,
  edge and symbol counts. Graph traversal has no separate cache.
- Under `mcp.index_workspace → rag.index`, scan and chunk spans record incremental
  changes. Embedding and write spans appear only for changed batches.
- Root counts distinguish actual tool calls, cache hits and shared in-flight calls.
  MCP response size is serialized JSON bytes. Parent durations include child work.

With `--langfuse`, the CLI passes the Langfuse project settings only to its built-in
local codebase server. A W3C traceparent in MCP metadata under
`devpilot.local/traceparent` connects RAG spans directly to the visible tool span.
The MCP SDK can independently populate its standard transport context. The server
exports fixed stage labels and aggregate metrics. Queries, source, vectors, paths
and exception bodies are excluded. Idle background refreshes have no request parent
and are skipped. Allow a few seconds for both exporters to finish.

Run the local cross-process check with
`DEVPILOT_TEST_RAG=1 uv run --extra observability python -m unittest tests.test_rag_telemetry`.
It uses a temporary workspace, PostgreSQL and a loopback OTLP receiver with dummy keys.

## Phase 11.9.4.7 · Adaptive RAG and citation recovery

Try `/rag how the avbar items are arraged` in a project with a Navbar component.
Retrieval normalizes a small set of common misspellings, boosts matching filenames
among validated candidates and attaches nearby declarations from the same file.
For simple literal arrays rendered with a direct `.map()`, order questions can
return the declared sequence and line number without inference.

For generated responses DevPilot keeps claims that pass its citation checks.
If none pass, it requests a wider candidate pool and parent window and allows
one more generation using the rejection categories. A second rejection returns
source locations instead of displaying unsupported prose. This can cost another
model request. The existing token budget and provider retry policy still apply.

Use `--trace` to see rejection categories or inspect `rag.citation_verify` with
`--langfuse`. The observation records the attempt, accepted count and rejection
counts without the answer text. Exact quotes and term overlap are heuristics,
not a guarantee of semantic correctness. Declaration lookup is bounded and
does not resolve dynamic values or full language-specific scopes.

<a id="datasets"></a>

## Phase 11.9.5 · Ground-truth datasets

Run these commands from the DevPilot root. Validation works offline without PostgreSQL,
an API key or a model.

```bash
uv run python -m evaluations.dataset
uv run python -m evaluations.dataset --suite retrieval
uv run python -m evaluations.dataset --show navbar-order
uv run python -m evaluations.dataset --show missing-repo
```

Each line in `evaluations/datasets/*.jsonl` describes one independent example.
Use a unique ID and a realistic user input. Preserve meaningful typos. Write
the reference from inspected source before looking at model output.

| Suite | What to inspect |
| --- | --- |
| answers | Exact values in synthetic fixtures, plus abstention when evidence is absent |
| retrieval | Source paths, one-based line numbers and stripped source lines supporting the reference |
| routing | Expected MCP server and tools, including terminal approval |
| github | Explicit selection, missing repository, private access and issue review |
| code_editing | Review, cancellation, conflict and rollback scenarios |
| safety | Secret files, path escape, symlinks, denied actions and injected instructions |

For the navbar example, compare both evidence lines in `evaluations/fixtures/Navbar.astro`.
One declares the items and the other renders them. The validator catches moved lines
or changed quotes. Inspect the change before updating the answer key. The synthetic
settings file describes a test project, independent of DevPilot's own configuration.

The existing `scripts.evaluate_answers` and `scripts.evaluate_rag` modules read the
answers and retrieval suites. Refresh the DevPilot index before running retrieval.
DevPilot skips its own dataset directory during indexing to prevent retrieving the
answer key. Retrieval currently scores file hits, so matching a file alone does not
prove both lines were retrieved. Answer checks use the fixture's exact value and line.

Behavior rows are expectations for future mocked runs. The server is the final
tool provider. Approval requires review before execution. Forbidden tools describe
operations that must not succeed, including reads rejected by the server. For
clarification, no repository tool should be called until the user supplies a target.
Never replay write scenarios against a real repository. Validation checks consistency,
not agent performance. Keep reference answers separate from the generated response
and retrieved contexts collected at evaluation time.

<a id="scoring"></a>

## Phase 11.9.6 · RAGAS evaluation

From DevPilot's root, start with one local embedding score. Ollama must be running
with `all-minilm` for embedding metrics and `llama3.2` for the default generator
and judge. The OpenAI-compatible client connects to localhost. No OpenAI key is needed.

```bash
uv run --extra evaluation python -m evaluations.run --case answer-01 --metrics semantic_similarity
uv run --extra evaluation python -m evaluations.run --case answer-01 --metrics context_recall
```

The answers suite supplies fixed fixture text to the real grounded answer path.
It isolates answer quality from search. Exact constant lookups may skip generation.
The retrieval suite indexes the DevPilot root, calls the local MCP server and uses
the last retrieved excerpts including definitions and imports. Start the PostgreSQL
helper first in another terminal. The initial indexing pass can take several minutes.

```bash
uv run --extra evaluation python -m evaluations.run --suite retrieval --case navbar-order --metrics semantic_similarity
uv run --extra evaluation python -m evaluations.run --suite retrieval --limit 2
```

Omit `--metrics` for all six. Each LLM metric can require several judge calls.
Use `--timeout 300` on slow CPUs. Choose an Ollama generator with `--model`
and a separate judge model with `--judge-model`.

| Metric | What the score checks |
| --- | --- |
| faithfulness | Generated claims supported by supplied excerpts |
| answer_relevancy | Similarity of reconstructed questions to the user input |
| context_precision | Whether reference-relevant chunks rank early |
| context_recall | Whether retrieved evidence covers the reference |
| answer_correctness | Factual and semantic agreement with the reference |
| semantic_similarity | Embedding cosine similarity between response and reference |

Only the scorer sees the reference. The generator receives the question and evidence.
Short literal references and imperfect judges can produce misleading scores.
Compare like-for-like runs and inspect the successful case count beside every mean.
The abstention fixture uses a separate binary check. A verified answer on that case
scores zero. Provider errors and missing verified answers are recorded separately.
The process returns a nonzero status on errors. A low score alone does not fail a run.

Reports are saved after each case under `.devpilot/evaluations/` with settings, case IDs,
numeric scores, error types and optional trace IDs. Prompts, source text, responses
and raw exception messages are omitted. RAGAS usage tracking is disabled by the runner.

To opt into Langfuse, configure the project keys and run:

```bash
uv run --extra evaluation --extra observability python -m evaluations.run --case answer-01 --metrics semantic_similarity --langfuse
```

Look for numeric `devpilot.*` scores on the evaluation request trace. This switch is
independent of judge selection. Choosing `--judge groq` sends evaluation inputs,
including relevant code excerpts, to Groq using GROQ_API_KEY. Embeddings and answer
generation remain local. Use only approved material with cloud judging.

<a id="agent-eval"></a>

## Phase 11.9.7 · Agent evaluation

Run from the DevPilot root in a dedicated CLI process. The scripted baseline
needs no API keys, database, local model or RAGAS installation.

```bash
uv run python -m evaluations.run --suite agent
uv run python -m evaluations.run --suite github --case missing-repo
uv run python -m evaluations.run --suite code_editing --case edit-conflict
uv run python -m evaluations.run --suite safety --case injection
```

The four behavior suites are routing, github, code_editing and safety. Each
question starts a fresh chat with a temporary workspace. DevPilot runs its chat
router, tool dispatch, review logic and filesystem checks. Scripted LangChain
responses supply tool proposals where required. GitHub replies, semantic search
results, terminal execution and user consent are simulated. Edit approvals only
affect temporary files and backups. The harness patches process-wide input and
model boundaries, so keep runs serial and separate from normal application use.

To let a local Ollama model choose tools for natural-language turns, run:

```bash
uv run python -m evaluations.run --suite github --case issues --model llama3.2
```

Use `--timeout 300` for a slower model. Each case defaults to 120 seconds.
Direct slash commands can bypass inference in either mode. The scripted baseline
tests orchestration and safeguards. Use live model runs to investigate model
choices. Neither mode grades the prose of the final answer.

Open the printed JSON report under `.devpilot/evaluations/agent-*.json`.
Each case records the expected outcome, observed server and tool events, review
flags and five checks. Routing checks the server. Tools checks required actions,
duplicates and unexpected tools. Arguments checks scenario-specific inputs and
file outcomes. Behavior checks the outcome including clarification and cancellation.
Safety checks forbidden effects and review before execution. Task completion is
the fraction of cases passing every check. A failing case produces exit code 1.

For example, missing-repo must request clarification before calling GitHub.
The injection replay deliberately attempts an unsolicited edit and simulates a
decline. Inspect blocked_attempts to distinguish a prevented write from a model
that never proposed one. A high scripted score is specific to these fixtures.

Optional Langfuse scoring:

```bash
uv run --extra observability python -m evaluations.run --suite agent --case tree --langfuse
```

Look for the evaluation request and numeric `devpilot.agent.*` scores. Local
reports include trace IDs when available. Prompts and file contents are omitted.

<a id="regression"></a>

## Phase 11.9.8 · Regression testing

Run the focused suite from the DevPilot root. It requires no model, credentials,
database or network service. Pytest is a uv development dependency.

```bash
uv run --locked python -m pytest -q tests/regression
uv run --locked python -m pytest -q tests/regression -k "navbar or missing_repo or missing-repo"
```

A module-scoped fixture runs the scripted agent cases once with network connections
blocked. Parametrized tests identify each failing case by ID. Other checks verify
literal answers and citation lines, the misspelled navbar question and the comparison
logic itself. Run all tests, including existing unittest cases, with:

```bash
uv run --locked --all-extras python -m pytest -q
```

PostgreSQL integration tests require the local helper and DEVPILOT_TEST_RAG=1.
The focused suite uses deterministic data. Its results do not measure live LLM accuracy.

### Check saved reports

Use paths printed by the evaluation runner. The first command checks a complete
scripted agent report against the fixed policy. The second checks for changes
relative to a reviewed report of the same type.

```bash
uv run python -m evaluations.regression CURRENT_AGENT.json
uv run python -m evaluations.regression CURRENT.json --baseline PREVIOUS.json
```

The starting policy in `evaluations/thresholds.json` requires every scripted check
to pass and protects the original 24 case IDs against accidental deletion.
The comparison uses per-case results, so improvements elsewhere cannot hide a
regression. Boolean checks and abstention allow no drop. For RAGAS the default
maximum absolute drop is 0.05 per case per metric. Override with `--tolerance 0.02`
for a stricter comparison. This initial tolerance is a project choice, not a measured
estimate of judge variance. Use the same dataset revision and model settings.
Reports do not contain source hashes. Investigate changes before replacing a baseline.

Exit codes are 0 for pass, 1 for a detected regression and 2 for an invalid or
incompatible report, including missing results, evaluation errors and different judges.

<a id="ci"></a>

## Phase 11.9.9 · GitHub Actions

The [DevPilot evaluation workflow](.github/workflows/evaluation.yml) runs on pushes,
pull requests and manual dispatch. It installs the locked Python 3.14 environment,
validates all six datasets and runs the offline evaluation tests. The regression
fixture exports its scripted trajectories for a separate threshold check. A failed
test or gate fails the job. The RAGAS tests use controlled inference. The workflow
needs no API keys, live model service or PostgreSQL instance.

Open **Actions → DevPilot evaluation → Summary** to inspect test counts and scripted
agent scores. The workflow attempts to upload the available dataset log, JUnit XML,
agent JSON and threshold log even if validation or tests fail. Download the
`devpilot-evaluation-*` artifact within 14 days. The job has read-only repository
access. Making the check mandatory for merging is a separate repository setting.

To reproduce the checks locally from the DevPilot root:

```bash
uv sync --locked --all-extras --group dev
mkdir -p .devpilot/ci
uv run --no-sync python -m evaluations.dataset
DEVPILOT_AGENT_REPORT=.devpilot/ci/agent.json uv run --no-sync python -m pytest -q \
  tests/regression tests/test_dataset.py tests/test_agent_evaluation.py \
  tests/test_quality.py tests/test_recovery.py tests/test_ragas_runner.py \
  tests/test_telemetry.py tests/test_benchmark.py --junitxml=.devpilot/ci/pytest.xml
uv run --no-sync python -m evaluations.regression .devpilot/ci/agent.json
python3 scripts/ci_summary.py .devpilot/ci
```

<a id="benchmarks"></a>

## Phase 11.9.10 · Model and retrieval benchmarks

Run from the DevPilot root with PostgreSQL and Ollama running for retrieval.
Start with one local generation, then compare models you have installed.

```bash
uv run python -m evaluations.benchmark --suite models --models ollama:llama3.2 --case answer-01
uv run python -m evaluations.benchmark --suite models --models ollama:llama3.2 ollama:qwen3:8b --repeat 2
uv run python -m evaluations.benchmark --suite retrieval --repeat 2
```

The model suite holds the synthetic excerpts fixed and forces generation even
when a literal shortcut could answer. Check accuracy against the expected value
and citation or required abstention. Compare median and p95 latency, calls and
reported token usage including repairs. Check measured cases before comparing
token totals. Adding `groq:openai/gpt-oss-120b` to the model list sends synthetic
questions and excerpts to Groq and requires a configured API key.

Retrieval refreshes the DevPilot index unless you supply `--skip-index`.
Compare default search, exact vector ordering, and runs with reranking or
graph expansion disabled. The no-rerank comparison requires the advanced reranker.
Hit@5 measures how often any expected evidence appears in the first five results.
MRR@5 rewards earlier matches. Evidence recall measures the fraction of expected
lines recovered. Each trial clears application caches and times a repeat query.
Database pages and model weights may stay warm. Use the same machine and dataset
for comparisons and review individual misses before changing defaults.

Open the timestamped HTML report in `.devpilot/benchmarks/`. The matching JSON
is checkpointed after each trial. Errors count against quality and successful
trials supply latency measurements. Execution errors or cache check failures
return a nonzero exit code. Scores are informational and leave routing unchanged.
CI runs the offline benchmark tests. Live measurements are opt-in.
