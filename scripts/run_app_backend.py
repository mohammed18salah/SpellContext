"""Run the project API on loopback or verify its pins before startup."""

import argparse
import asyncio
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.verify:
        from app.backend.config import Settings
        from app.backend.services.evidence import load_public_evidence
        from app.backend.services.inference import Inference

        settings = Settings.from_environment()
        bundle = Inference(settings.root, settings.model_mode)
        load_public_evidence(settings.root)
        print(f"Verified {bundle.models.mode} models and published research assets.")
    else:
        import uvicorn

        config = uvicorn.Config("app.backend.main:app", host="127.0.0.1", port=args.port, access_log=False)
        signal_file = os.environ.get("SPELLCONTEXT_STOP_FILE")
        if not signal_file:
            uvicorn.Server(config).run()
            return

        async def serve():
            server = uvicorn.Server(config)

            async def check_stop():
                while not Path(signal_file).is_file():
                    await asyncio.sleep(.25)
                server.should_exit = True

            watcher = asyncio.create_task(check_stop())
            try:
                await server.serve()
            finally:
                watcher.cancel()

        asyncio.run(serve())


if __name__ == "__main__":
    main()
