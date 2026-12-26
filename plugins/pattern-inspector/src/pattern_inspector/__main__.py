"""Run the MCP server or check files locally."""
import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from .draft import draft_pattern
from .export import export_pattern
from .inspect import measure_pattern, validate_pattern
from .models import Layout, Pattern, Spec


def _read(cls, filename):
    return cls.model_validate_json(Path(filename).read_bytes())


def _run(args) -> int:
    if args.command in (None, "serve"):
        from .server import server

        if args.command == "serve" and args.http:
            server.run("streamable-http", host="127.0.0.1", port=args.port,
                       stateless_http=True, json_response=True)
        else:
            server.run()
        return 0

    if args.command == "draft":
        pattern = draft_pattern(_read(Spec, args.spec), _read(Layout, args.layout))
        print(pattern.model_dump_json(exclude_defaults=True, indent=2))
        return 0

    pattern = _read(Pattern, args.pattern)
    if args.command == "measure":
        print(measure_pattern(pattern).model_dump_json(indent=2))
        return 0

    spec = _read(Spec, args.spec)
    if args.command == "simulate":
        from .drape.body import Settings
        from .drape.export import write_scene
        from .drape.simulation import simulate

        folder = Path(args.output)
        if folder.exists():
            raise ValueError("Use a new output directory")
        settings = _read(Settings, args.settings) if args.settings else None
        report, scene = simulate(pattern, spec, settings)
        if scene is not None:
            write_scene(folder, report, scene)
        print(report.model_dump_json(indent=2))
        return 0 if scene is not None else 1
    if args.command == "export":
        result = export_pattern(pattern, spec)
        if result.svg is not None:
            # No truncation on failure, including if output points at an input.
            with Path(args.output).open("x", encoding="utf-8") as out:
                out.write(result.svg)
        report = result.report
    else:
        report = validate_pattern(pattern, spec)
    print(report.model_dump_json(indent=2))
    return 0 if report.passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect straight-skirt sewing lines. Default: MCP stdio.")
    commands = parser.add_subparsers(dest="command")
    serve = commands.add_parser("serve", help="start MCP over stdio or loopback HTTP")
    serve.add_argument("--http", action="store_true")
    serve.add_argument("--port", type=int, default=8765)
    draft = commands.add_parser("draft", help="write the generated pattern JSON to stdout")
    draft.add_argument("spec")
    draft.add_argument("layout")
    for name in ("measure", "validate", "export", "simulate"):
        command = commands.add_parser(name)
        command.add_argument("pattern")
        if name != "measure":
            command.add_argument("spec")
        if name == "simulate":
            command.add_argument("output", help="new directory for the 3D scene and diagnostics")
            command.add_argument("--settings", help="optional simulation settings JSON")
        if name == "export":
            command.add_argument("output", help="new SVG path")
    args = parser.parse_args()
    try:
        return _run(args)
    except ValidationError as exc:
        print(json.dumps(exc.errors(include_input=False, include_url=False, include_context=False)),
              file=sys.stderr)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
