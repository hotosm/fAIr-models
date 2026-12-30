#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx>=0.27"]
# ///
"""Put a pull request's models on staging, or take them off. Run by .github/workflows/staging-preview.yml.

staging_preview.py update <PR> --previews previews.yaml --sha <commit> --models '["<model>"]'  # register or skip
staging_preview.py update <PR> --previews previews.yaml                                       # deprecate
FAIR_TOKEN=... staging_preview.py register <PR> --sha <commit> --models '["<model>"]'
FAIR_TOKEN=... staging_preview.py deprecate <PR>
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from fair_client import FairApi, StepError, require, run, wait_for_http

STAGING = "https://stage.ai.hotosm.org"
COMMENT = Path("preview-comment.md")  # the workflow posts it on the pull request
TRY = Path(__file__).with_name("try.py")


def note(message: str) -> None:
    print(message, file=sys.stderr, flush=True)  # stdout carries the result of update
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as file:
            file.write(message + "\n")


def staging(timeout_seconds: int) -> FairApi | None:
    """The staging API, or None when it doesn't answer (it runs only while fAIr has a release PR open)."""
    try:
        wait_for_http(f"{STAGING}/api/", timeout_seconds)
    except StepError:  # staging is down; the caller leaves it alone
        note("Staging is down, so nothing changed there. Rerun this workflow once it is up.")
        return None
    return FairApi(STAGING, os.environ["FAIR_TOKEN"], survives_restarts=True)


class StagingPreview:
    """One pull request's preview: its entries in previews.yaml and its `<id>-pr-<N>` base models on staging."""

    def __init__(self, pr: int, sha: str = "", models: list[str] | None = None) -> None:
        self.pr, self.sha, self.models = pr, sha, models or []

    def with_entries(self, previews: dict) -> dict:
        others = [entry for entry in previews["backend"]["previewModels"] if entry["pr"] != self.pr]
        taken = [f"models/{entry['name']} (PR {entry['pr']})" for entry in others if entry["name"] in self.models]
        require(
            not taken,
            f"Staging already previews {', '.join(taken)}. Remove its preview label, then rerun this workflow.",
        )
        added = [{"pr": self.pr, "sha": self.sha, "name": name} for name in self.models]
        previews["backend"]["previewModels"] = sorted(others + added, key=lambda entry: (entry["pr"], entry["name"]))
        return previews

    def labelled(self) -> bool:
        query = '.state == "OPEN" and any(.labels[]; .name == "preview")'
        repository = os.environ["GITHUB_REPOSITORY"]
        return (
            run("gh", "pr", "view", str(self.pr), "--repo", repository, "--json", "state,labels", "--jq", query)
            == "true"
        )

    def update(self, path: Path) -> str:
        """Write previews.yaml and name what staging needs next: register, deprecate or skip."""
        if self.sha and not self.labelled():
            note(f"PR {self.pr} is closed or lost its preview label, so it was not registered on staging.")
            return "skip"
        path.write_text(json.dumps(self.with_entries(json.loads(path.read_text())), indent=2) + "\n")
        return "register" if self.sha else "deprecate"

    def register(self) -> bool:
        if not staging(timeout_seconds=300):
            return True
        passed, log, ready = True, [], []
        for name in self.models:
            note(f"### models/{name} on {STAGING}\n```")
            command = [
                "uv",
                "run",
                str(TRY),
                str(self.pr),
                "--model",
                name,
                "--remote",
                self.sha,
                "--api",
                STAGING,
                "--public",
            ]
            with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
                assert process.stdout is not None
                for line in process.stdout:
                    note(line.rstrip("\n"))
                    log.append(line.rstrip("\n"))
                    ready += re.findall(r"^\s+base model (\S+) active", line)
            note("```")
            passed &= process.returncode == 0
        links = [
            f"[`{model}`]({STAGING}/try-fair?mappingMode=advanced&model={model}&selectedModelId={model})"
            for model in ready
        ]
        run_url = "{GITHUB_SERVER_URL}/{GITHUB_REPOSITORY}/actions/runs/{GITHUB_RUN_ID}".format_map(os.environ)
        if passed:
            lines = [f"Staging preview of {self.sha[:7]} is ready to test: {', '.join(links)}"]
        else:
            lines = [f"Staging preview of {self.sha[:7]} failed. See the [run]({run_url}) for the error."]
            lines += [f"Registered: {', '.join(links)}"] if links else []
        if links:
            lines += ["", f"Sign in on {STAGING} before opening a link. The models show only in Advanced mode."]
        lines += ["", "<details><summary>Run log</summary>", "", "```", *log, "```", "", "</details>"]
        COMMENT.write_text("\n".join(lines) + "\n")
        return passed

    def deprecate(self) -> None:
        if not (api := staging(timeout_seconds=10)):
            return
        suffix = f"-pr-{self.pr}"
        for model in api.get(f"/base-models/?search={suffix}&limit=1000")["results"]:
            if model["name"].endswith(suffix) and model["status"] != "archived":
                api.post(f"/base-models/{model['id']}/deprecate/")
                api.post(f"/base-models/{model['id']}/release-service/")
                note(f"Deprecated base model {model['name']} and released its service.")
        COMMENT.write_text("This pull request's models are no longer on staging.\n")


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["update", "register", "deprecate"])
    parser.add_argument("pr", type=int)
    parser.add_argument("--previews", type=Path, help="previews.yaml, for update")
    parser.add_argument("--sha", default="", help="commit to load; without it, update removes the pull request")
    parser.add_argument("--models", type=json.loads, default=[], help="JSON list of model folders")
    args = parser.parse_args(argv)
    names = isinstance(args.models, list) and all(
        isinstance(m, str) and re.fullmatch(r"[a-z0-9_]+", m) for m in args.models
    )
    if not (names and re.fullmatch(r"([0-9a-f]{40})?", args.sha)):
        parser.error("--sha needs a 40-character commit and --models lower-case folder names")
    if (args.command == "update") != bool(args.previews):
        parser.error("--previews goes with update only")
    return args


def main() -> int:
    args = parse_arguments()
    preview = StagingPreview(args.pr, args.sha, args.models)
    try:
        if args.command == "update":
            print(preview.update(args.previews))
        elif args.command == "register":
            return 0 if preview.register() else 1
        else:
            preview.deprecate()
    except StepError as failure:
        note(str(failure))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
