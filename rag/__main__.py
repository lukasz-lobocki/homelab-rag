"""Command line: python -m rag <command>  (inside Docker: docker compose run --rm ingester <command>)."""

from __future__ import annotations

import argparse
import logging
import sys

from .config import ConfigError, Settings


def _print_status(stats: dict) -> None:
    print(f"Unique documents indexed    : {stats['documents']} ({stats['chunks']} chunks)")
    print(f"Source items linked to them : {stats['indexed_locations']}")
    print(f"Duplicates not embedded     : {stats['duplicates_avoided']}")
    print(f"Items without usable text   : {stats['skipped_locations']}")
    print(f"Last sync (UTC)             : {stats['last_sync'] or 'never'}")
    for row in stats["sources"]:
        print(f"  {row['source']:<10} {row['status']:<8} {row['n']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag", description="Homelab RAG: sync documents and answer questions.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("loop", help="sync now, then every SYNC_INTERVAL_MINUTES (the ingester container runs this)")
    p_sync = sub.add_parser("sync", help="sync once and exit")
    p_sync.add_argument("--source", choices=["paperless", "nextcloud"], action="append", help="only this source")
    p_sync.add_argument("--force", action="store_true", help="re-read every item even if its version is unchanged")
    p_sync.add_argument("--allow-mass-delete", action="store_true", help="remove missing items even if most are gone")
    sub.add_parser("serve", help="run the OpenAI-compatible API (the rag-api container runs this)")
    sub.add_parser("status", help="show what is indexed")
    sub.add_parser("skipped", help="list files and documents that had no usable text, with the reason")
    sub.add_parser("retry-skipped", help="make the next sync look at skipped items again")
    p_search = sub.add_parser("search", help="show the excerpts retrieved for a query")
    p_search.add_argument("query")
    p_search.add_argument("-k", type=int, default=None, help="number of excerpts (default TOP_K)")
    p_ask = sub.add_parser("ask", help="ask a question from the command line")
    p_ask.add_argument("question")
    p_reset = sub.add_parser("reset", help="delete the whole index; the next sync rebuilds it")
    p_reset.add_argument("--yes", action="store_true", help="confirm")
    args = parser.parse_args(argv)

    try:
        settings = Settings.from_env()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Imported late so that `--help` works without the database driver installed.
    from .db import Database, IndexMismatch

    try:
        if args.command == "serve":
            import uvicorn

            from .api import create_app

            uvicorn.run(create_app(settings), host="0.0.0.0", port=8000, log_level=settings.log_level.lower())
            return 0

        if args.command in ("loop", "sync"):
            from .sync import run_forever, run_once

            settings.validate_sources()
            if args.command == "loop":
                run_forever(settings)
                return 0
            results = run_once(
                settings, sources=args.source, force=args.force, allow_mass_delete=args.allow_mass_delete
            )
            if results is None:
                return 1
            return 1 if any(s.errors for s in results.values()) else 0

        if args.command == "reset":
            if not args.yes:
                print("This deletes every stored chunk and vector. Run again with --yes to confirm.", file=sys.stderr)
                return 2
            with Database(settings).connect(wait_seconds=30) as db:
                db.reset()
            print("Index deleted. The next sync rebuilds it from Nextcloud and Paperless-ngx.")
            return 0

        with Database(settings).connect(wait_seconds=30) as db:
            db.init_schema()
            if args.command == "status":
                _print_status(db.stats())
            elif args.command == "skipped":
                rows = db.skipped()
                for row in rows:
                    print(f"{row['source']:<10} {row['path'] or row['title']}  --  {row['detail']}")
                print(f"{len(rows)} item(s)")
            elif args.command == "retry-skipped":
                count = db.clear_versions("skipped")
                db.clear_folder_etags()
                print(f"{count} skipped item(s) will be looked at again on the next sync.")
            elif args.command in ("search", "ask"):
                from .chat import RagChat
                from .llm import LLM
                from .retrieval import retrieve

                llm = LLM(settings, "cli")
                if args.command == "search":
                    sources = retrieve(settings, db, llm, args.query, args.k)
                    for source in sources:
                        print(f"[{source.number}] {source.title}  (similarity {source.similarity:.2f})")
                        for place in source.places:
                            print(f"    {place.label}: {place.url or place.path}")
                        for _idx, text in source.excerpts:
                            print("    | " + text[:300].replace("\n", "\n    | "))
                        print()
                    if not sources:
                        print("Nothing found. Has the first sync finished? Try `status`.")
                else:
                    chat = RagChat(settings)
                    body = {"messages": [{"role": "user", "content": args.question}]}
                    prepared = chat.prepare(body, db, llm)
                    reply = chat.complete(prepared, llm)
                    print(reply["choices"][0]["message"]["content"])
        return 0
    except (ConfigError, IndexMismatch) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # network, database and inference errors: one line instead of a traceback
        print(f"Error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
