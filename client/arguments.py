"""Repair unambiguous GitHub arguments before MCP validation."""
import re

from jsonschema import Draft202012Validator


def prepare(arguments, schema):
    args = dict(arguments)
    properties = schema.get("properties", {})
    if "repo" in properties:
        owner, repo = args.get("owner"), args.get("repo")
        for value in (owner, repo):
            if isinstance(value, str) and value.count("/") == 1:
                login, project = value.split("/")
                if owner not in (None, login, value) or repo not in (None, project, value):
                    return args, "Conflicting repository names. Use separate owner and repo fields."
                args.update(owner=login, repo=project)
                break
    for field, spec in properties.items():
        value = args.get(field)
        if spec.get("type") == "boolean" and isinstance(value, str) and value.lower() in ("true", "false"):
            args[field] = value.lower() == "true"
    page = args.get("page")
    if "page" in properties and isinstance(page, str) and re.fullmatch(r"[0-9]{1,9}", page):
        args["page"] = int(page)
    error = next(Draft202012Validator(schema).iter_errors(args), None)
    if error:
        return args, f"{error.json_path}: {error.message}"
    return args, None
