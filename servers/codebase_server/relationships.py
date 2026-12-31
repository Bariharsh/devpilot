"""Bounded, static call and import relationships. No project code is imported."""

import ast
import re
from pathlib import Path

import networkx as nx


def python_edges(text, path):
    edges = []

    class Visitor(ast.NodeVisitor):
        caller = path

        def visit_FunctionDef(self, node):
            parent = self.caller
            self.caller = node.name
            self.generic_visit(node)
            self.caller = parent

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Call(self, node):
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name:
                edges.append((self.caller, name, "calls", node.lineno))
            self.generic_visit(node)

        def visit_ImportFrom(self, node):
            if node.module:
                edges.append((path, node.module, "imports", node.lineno))
            self.visit_Import(node)

        def visit_Import(self, node):
            edges.extend((path, a.name, "imports", node.lineno) for a in node.names)

    Visitor().visit(ast.parse(text))
    return edges


def js_edges(text, path):
    from tree_sitter import Language, Parser
    from tree_sitter_javascript import language
    from tree_sitter_typescript import language_tsx, language_typescript

    grammar = {".tsx": language_tsx, ".ts": language_typescript}.get(
        Path(path).suffix, language
    )
    root = Parser(Language(grammar())).parse(text.encode()).root_node
    pending = [(root, path)]
    while pending:
        node, caller = pending.pop()
        if node.type in (
            "function_declaration",
            "method_definition",
            "variable_declarator",
        ):
            name = node.child_by_field_name("name")
            value = node.child_by_field_name("value")
            if name and (
                node.type != "variable_declarator"
                or (value and value.type in ("function_expression", "arrow_function"))
            ):
                caller = name.text.decode()
        if node.type in ("call_expression", "import_statement"):
            call = node.type == "call_expression"
            target = node.child_by_field_name("function" if call else "source")
            if target:
                name = target.text.decode().strip("'\"")
                yield (
                    caller,
                    name.split(".")[-1] if call else name,
                    "calls" if call else "imports",
                    node.start_point.row + 1,
                )
        pending.extend((child, caller) for child in node.named_children)


def impact(workspace, symbol, depth=2):
    graph = nx.MultiDiGraph()
    paths, partial = workspace.walk()
    budget = 8 * 1024 * 1024
    skipped = 0
    for path in paths:
        if not path.endswith((".py", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")):
            continue
        try:
            text = workspace.read(path)
            budget -= len(text.encode())
            if budget < 0 or graph.number_of_nodes() >= 20000:
                partial = True
                break
            parser = python_edges if path.endswith(".py") else js_edges
            for caller, name, kind, line in parser(text, path):
                if max(len(caller), len(name)) <= 180:
                    graph.add_edge(caller, name, kind=kind, path=path, line=line)
        except SyntaxError, RecursionError, ValueError:
            skipped += 1
    names = [
        n
        for n in graph
        if n == symbol
        or (len(n) > 2 and re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", symbol))
    ]
    found = []
    for name in names[:5]:
        for direction in (graph, graph.reverse(copy=False)):
            for source, distance in nx.single_source_shortest_path_length(
                direction, name, cutoff=depth - 1
            ).items():
                for a, b, data in direction.out_edges(source, data=True):
                    if direction is not graph:
                        a, b = b, a
                    row = {"source": a, "target": b, "distance": distance + 1, **data}
                    if row not in found:
                        found.append(row)
                    if len(found) >= 40:
                        return {"edges": found, "partial": True, "skipped": skipped}
    return {"edges": found, "partial": partial or len(names) > 5, "skipped": skipped}


def enrich(workspace, query, matches, limit, metrics=None):
    if not re.search(
        r"\b(call\w*|impact|depend\w*|uses?|imports?|break\w*|references?)\b",
        query,
        re.I,
    ):
        return matches
    extras = []
    edges = impact(workspace, query)["edges"]
    if metrics is not None:
        metrics.update(edges=len(edges), symbols=len({e[k] for e in edges for k in ("source", "target")}))
    for edge in edges:
        path, number = edge["path"], edge["line"]
        try:
            rows = workspace.read(path).splitlines()
        except ValueError:
            continue
        start = max(1, number - 2)
        end = min(len(rows), number + 2)
        if number > end:
            continue
        extras.append(
            {
                "path": path,
                "line": start,
                "end_line": end,
                "relationship": edge,
                "text": "\n".join(rows[start - 1 : end])[:1000],
            }
        )
        if len(extras) >= 2:
            break
    return (extras + matches)[:limit]
