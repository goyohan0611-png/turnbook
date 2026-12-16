"""Command line control for the Turnbook automatic capture service."""
from __future__ import annotations

import argparse
import json
import os

from turnbook.automatic_capture import (
    AutomaticCaptureService,
    _atomic_json,
    default_config_path,
    default_service_state_dir,
    load_config,
    make_config,
)


def _emit(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def main(argv=None):
    import sys
    command = list(argv if argv is not None else sys.argv[1:])
    if command[-1:] and command[-1] in ("run", "status"):
        from turnbook import core
        native = core.binary() if core.enabled() else None
        if native is not None:
            import subprocess
            native_args = [str(native), "--service", command[-1]]
            for flag, target in (("--state-dir", "--state-dir"), ("--config", "--capture-config")):
                if flag in command:
                    index = command.index(flag)
                    if index + 1 < len(command):
                        native_args += [target, command[index + 1]]
            return subprocess.call(native_args)
    if list(argv if argv is not None else sys.argv[1:])[-1:] == ["run"]:
        # the service starts at login, before any app holds a file: the moment a memory from
        # before 0.11 can move to ~/.turnbook (before the paths below are worked out)
        from turnbook.paths import link_old_home, move_old_home
        move_old_home()
        link_old_home()
    parser = argparse.ArgumentParser(description="Turnbook automatic capture v0.2")
    parser.add_argument("--config", default=str(default_config_path()))
    parser.add_argument("--state-dir", default=str(default_service_state_dir()))
    commands = parser.add_subparsers(dest="command", required=True)
    configure = commands.add_parser("configure")
    configure.add_argument("--workspace", required=True)
    configure.add_argument("--project", required=True)
    configure.add_argument("--session", required=True)
    configure.add_argument("--sessions-root", required=True)
    configure.add_argument("--db")
    configure.add_argument("--poll-seconds", type=int, default=5)
    configure.add_argument("--code-poll-seconds", type=int, default=120)
    commands.add_parser("baseline")
    commands.add_parser("once")
    commands.add_parser("run")
    commands.add_parser("status")
    args = parser.parse_args(argv)
    if args.command == "configure":
        config = make_config(workspace=args.workspace, project_id=args.project,
            session_id=args.session, sessions_root=args.sessions_root,
            poll_seconds=args.poll_seconds, code_poll_seconds=args.code_poll_seconds,
            db_path=args.db)
        _atomic_json(args.config, config)
        _emit({"status": "CONFIGURED", "config": os.path.abspath(args.config),
               "value": config})
        return 0
    if args.command == "status":
        path = os.path.join(args.state_dir, "status.json")
        if not os.path.isfile(path):
            _emit({"status": "NOT_STARTED", "state": path})
        else:
            with open(path, encoding="utf-8") as handle:
                _emit(json.load(handle))
        return 0
    service = AutomaticCaptureService(load_config(args.config), state_dir=args.state_dir)
    if args.command == "baseline":
        result = service.baseline()
    elif args.command == "once":
        result = service.run_once()
    else:
        service.run_forever()
        return 0
    _emit(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
