"""Compare native ledgers with project_brains.py in disposable SQLite and PostgreSQL stores."""
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import argparse
import itertools
import json
import os
import socket
import sqlite3
import subprocess
import sys
import tempfile

from rust_sharing_native_check import ROOT, isolate

AT = "2026-11-09T12:00:00+09:00"


class Native:
    def __init__(self, root, **config):
        start = config.pop("start", 1)
        config.update(now=AT, by="owner", stamps=[f"{n:020}" for n in range(start, start + 1000)],
                      ids=[f"cp-{n:012x}" for n in range(start, start + 100)])
        path = root / "fixture.json"
        path.write_text(json.dumps(config))
        self.child = subprocess.Popen(
            [str(ROOT / "native/core/target/release/examples/projects.exe"), str(path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", creationflags=getattr(
                subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))

    def call(self, **request):
        self.child.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self.child.stdin.flush()
        line = self.child.stdout.readline()
        assert line, self.child.stderr.read()
        return json.loads(line)

    def close(self):
        self.child.stdin.close()
        self.child.wait(timeout=30)
        assert self.child.returncode == 0, self.child.stderr.read()


def compare(book, native, pl, cases=None, start=1):
    cases = cases or [
        dict(action="create_project", project="프로젝트 A"),
        dict(action="create_project", project="프로젝트 A"),
        dict(action="names"),
        dict(action="publish", project="프로젝트-A", type="invalid", summary="x"),
        dict(action="publish", project="프로젝트-A", type="decision", summary="원래 결정"),
        dict(action="publish", project="프로젝트-A", type="decision", summary="새 결정",
             supersedes="cp-000000000001", source_refs=["commit:abc"],
             context=dict(why="검증 근거", evidence=["test:passed"])),
        dict(action="set_instructions", project="프로젝트-A", instructions=" 한글 가이드 "),
        dict(action="instructions", project="프로젝트-A"),
        dict(action="timeline", project="프로젝트-A", by="owner"),
        dict(action="members", project="프로젝트-A"),
        dict(action="projects"),
        dict(action="retract", checkpoint_id="cp-000000000002"),
        dict(action="timeline", project="프로젝트-A"),
        dict(action="timeline", project="프로젝트-A", include_withdrawn=True),
        dict(action="audit"),
        dict(action="publish", project="missing", type="progress", summary="x"),
        dict(action="publish", project="프로젝트-A", type="progress",
             summary="sk-proj-" + "a" * 40),
        dict(action="publish", project="프로젝트-A", type="progress", summary="x",
             context={"unknown": "x"}),
        dict(action="publish", project="프로젝트-A", type="progress", summary="x",
             source_refs=["x" * 201]),
    ]
    ids = itertools.count(start)
    stamps = itertools.count(start)
    with mock.patch.object(pl, "_now", return_value=AT), mock.patch.object(
            pl, "_stamp", side_effect=lambda: f"{next(stamps):020}"), mock.patch.object(
            pl.uuid, "uuid4", side_effect=lambda: SimpleNamespace(hex=f"{next(ids):012x}")):
        for case in cases:
            action = case["action"]
            args = {k: v for k, v in case.items() if k != "action"}
            try:
                if action == "publish":
                    expected = book.publish(args.pop("project"), args.pop("type"),
                                            args.pop("summary"), "owner", **args)
                elif action == "create_project":
                    expected = book.create_project(args["project"], "owner")
                elif action == "set_instructions":
                    expected = book.set_instructions(args["project"], args["instructions"], "owner")
                elif action == "retract":
                    expected = book.retract(args["checkpoint_id"], "owner")
                elif action == "invite":
                    expected = book.grant(args["project"], args["member"], args["role"], "owner")
                elif action == "remove_member":
                    expected = book.revoke(args["project"], args["member"], "owner")
                else:
                    expected = getattr(book, action)(**args)
                expected = dict(ok=True, result=expected)
            except ValueError as error:
                expected = dict(ok=False, error=str(error))
            except Exception as error:
                # PostgreSQL adds query/caret diagnostics to Python exceptions. The native
                # transport preserves SQL error classes and primary messages; compare those.
                expected = dict(ok=False, error=f"{type(error).__name__}: "
                                + str(error).splitlines()[0])
            actual = native.call(**case)
            assert actual == expected, (case, actual, expected)
    return len(cases)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pg-bin", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="turnbook-projects-") as directory:
        root = Path(directory)
        isolate(root)
        sys.path.insert(0, str(ROOT / "src"))
        from turnbook import project_brains as pl
        pydb, rsdb = root / "py.sqlite", root / "rs.sqlite"
        with closing(sqlite3.connect(pydb)) as conn:
            book = pl.Ledger(conn, by="owner")
            native = Native(root, db=str(rsdb))
            try:
                count = compare(book, native, pl)
                for content in ("ordinary 한글", "sk-proj-" + "a" * 40,
                                "card 4111 1111 1111 1111", "password=hello"):
                    assert native.call(action="scan", text=content) == dict(
                        ok=True, result=pl.scan_text(content))
                with closing(sqlite3.connect(rsdb)) as rs:
                    for table in ("ledger_projects", "ledger_checkpoints", "ledger_audit"):
                        assert rs.execute(f"SELECT * FROM {table}").fetchall() == conn.execute(
                            f"SELECT * FROM {table}").fetchall(), table
            finally:
                native.close()
        print(f"PASS: {count} SQLite ledger operations; results and all rows equal", flush=True)
        if args.pg_bin:
            pg_comparison(root, args.pg_bin, pl)


def pg_comparison(root, programs, pl):
    import psycopg

    from turnbook import sharing
    os.environ.pop("TURNBOOK_LIBPQ", None)
    os.environ["TURNBOOK_RUNTIME"] = str(programs.parent.parent)
    os.environ["TURNBOOK_POSTGRES_BIN"] = str(programs)
    os.environ["PATH"] = str(programs) + os.pathsep + os.environ["PATH"]
    clusters = []

    def pg(name, *args):
        with tempfile.TemporaryFile() as output:
            result = subprocess.run([str(programs / f"{name}.exe"), *map(str, args)],
                                    stdout=output, stderr=subprocess.STDOUT, timeout=90,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                    | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
            output.seek(0)
            assert result.returncode == 0, output.read().decode(errors="replace")

    try:
        for side in ("py", "rs"):
            cluster = root / f"cluster-{side}"
            pg("initdb", "-D", cluster, "-U", "postgres", "-A", "trust", "--no-locale",
               "-E", "UTF8")
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            pg("pg_ctl", "-D", cluster, "-l", root / f"pg-{side}.log", "-o",
               f"-h 127.0.0.1 -p {port}", "-w", "start")
            clusters.append((cluster, port))
            admin = f"postgresql://postgres@127.0.0.1:{port}/postgres"
            with psycopg.connect(admin, autocommit=True) as db:
                db.execute("CREATE ROLE graphmind LOGIN")
                db.execute("CREATE DATABASE graphmind OWNER graphmind")
            sharing._save({"share_password": "legacy-password"})
            old_key = pl._fernet(pl.ledger_secret("legacy-password"))
            old_record = dict(id="cp-legacy", project="legacy", type="decision", summary="옛 결정",
                              details="", actor="owner", created_at=AT, artifacts=[],
                              source_refs=[], supersedes=None, context={})
            with psycopg.connect(admin.rsplit("/", 1)[0] + "/graphmind",
                                 autocommit=True) as old:
                old.execute("CREATE TABLE ledger_projects(name TEXT PRIMARY KEY,created_by TEXT,"
                            "created_at TEXT,instructions TEXT NOT NULL DEFAULT '')")
                old.execute("CREATE TABLE ledger_checkpoints(id TEXT PRIMARY KEY,project TEXT,"
                            "stamp TEXT,created_at TEXT,status TEXT,actor_role TEXT,payload TEXT)")
                old.execute("CREATE TABLE ledger_accounts("
                            "member_role TEXT PRIMARY KEY,member TEXT)")
                old.execute("CREATE TABLE ledger_access(member_role TEXT,project TEXT,"
                            "role TEXT,member TEXT)")
                old.execute("CREATE TABLE ledger_audit(stamp TEXT,at TEXT,actor_role TEXT,"
                            "actor TEXT,action TEXT,target TEXT)")
                old.execute("INSERT INTO ledger_projects VALUES('legacy','owner',%s,%s)",
                            (AT, old_key.encrypt(b'{"text": "old guide"}').decode()))
                old.execute("INSERT INTO ledger_accounts VALUES('graphmind','owner')")
                old.execute("INSERT INTO ledger_access "
                            "VALUES('graphmind','legacy','owner','owner')")
                old.execute("INSERT INTO ledger_checkpoints VALUES('cp-legacy','legacy','0',"
                            "%s,'published','graphmind',%s)",
                            (AT, old_key.encrypt(json.dumps(old_record).encode()).decode()))
            if side == "rs":
                native = Native(root, uri=admin)
                try:
                    assert native.call(action="prepare", admin=admin, by="owner")["ok"]
                finally:
                    native.close()
            else:
                def admin_connection(database=pl.HUB_DATABASE):
                    return psycopg.connect(admin.rsplit("/", 1)[0] + "/" + database,
                                           autocommit=True)
                with mock.patch.object(pl, "_admin", side_effect=admin_connection), \
                        mock.patch.object(pl, "actor", return_value="owner"), mock.patch.object(
                        sharing, "_pg_data", return_value=cluster):
                    pl._prepare(admin.replace("postgres@", "graphmind@"))
            with psycopg.connect(admin.rsplit("/", 1)[0] + "/gmhub", autocommit=True) as db:
                for role in ("reader", "editor"):
                    db.execute(f"CREATE ROLE gm_m_{role} LOGIN IN ROLE gm_team")
                    db.execute("INSERT INTO ledger_accounts VALUES(%s,%s)",
                               (f"gm_m_{role}", role))
        pyport, rsport = clusters[0][1], clusters[1][1]
        with psycopg.connect(f"postgresql://graphmind@127.0.0.1:{pyport}/gmhub",
                             autocommit=True) as conn:
            book = pl.Ledger(conn, postgres=True, by="owner")
            native = Native(root, uri=f"postgresql://graphmind@127.0.0.1:{rsport}/gmhub")
            try:
                count = compare(book, native, pl)
                grants = [dict(action="invite", project="프로젝트-A", member=member, role=role)
                          for member, role in (("reader", "viewer"), ("editor", "editor"))]
                count += compare(book, native, pl, grants, start=100)
                for member in ("reader", "editor"):
                    member_native = Native(root, start=200,
                                           uri=f"postgresql://gm_m_{member}@127.0.0.1:"
                                               f"{rsport}/gmhub")
                    try:
                        with psycopg.connect(f"postgresql://gm_m_{member}@127.0.0.1:"
                                             f"{pyport}/gmhub", autocommit=True) as member_db:
                            member_book = pl.Ledger(member_db, postgres=True, by="owner")
                            cases = [dict(action="names"),
                                     dict(action="members", project="프로젝트-A"),
                                     dict(action="publish", project="프로젝트-A", type="progress",
                                          summary="팀원의 진행 기록"),
                                     dict(action="set_instructions", project="프로젝트-A",
                                          instructions="member cannot change this"),
                                     dict(action="invite", project="프로젝트-A", member="reader",
                                          role="owner"),
                                     dict(action="timeline", project="프로젝트-A", by="owner")]
                            count += compare(member_book, member_native, pl, cases, start=200)
                            revocation = [dict(action="remove_member", project="프로젝트-A",
                                               member=member)]
                            count += compare(book, native, pl, revocation, start=300)
                            count += compare(member_book, member_native, pl,
                                             [dict(action="names"), dict(action="timeline",
                                                                          project="프로젝트-A")],
                                             start=400)
                    finally:
                        member_native.close()
            finally:
                native.close()
        print(f"PASS: {count} PG ledger operations, native/Python hub DDL and per-project "
              "encryption/migration and role revocation results equal", flush=True)
        tls_comparison(root, pl, sharing)
        host_interop(root, programs, pg, pl, sharing, psycopg)
    finally:
        sharing.close_readers()
        for cluster, _ in clusters:
            pg("pg_ctl", "-D", cluster, "-m", "fast", "-w", "stop")


def tls_comparison(root, pl, sharing):
    import base64

    from cryptography import x509
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    certs = []
    for side in ("py", "rs"):
        path = root / f"certificate-{side}"
        path.mkdir()
        if side == "py":
            code = sharing._certificate(path)
        else:
            native = Native(root, db=str(root / "tls-fixture.sqlite"))
            try:
                code = native.call(action="certificate", path=str(path))["result"]
                assert native.call(action="certificate", path=str(path))["result"] == code
            finally:
                native.close()
        der = base64.urlsafe_b64decode(code + "=" * (-len(code) % 4))
        cert = x509.load_der_x509_certificate(der)
        key = serialization.load_pem_private_key((path / "server.key").read_bytes(), password=None)
        assert key.public_key().public_numbers() == cert.public_key().public_numbers()
        cert.public_key().verify(cert.signature, cert.tbs_certificate_bytes,
                                 ec.ECDSA(cert.signature_hash_algorithm))
        certs.append((cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)[0].value,
                      cert.subject == cert.issuer, cert.public_key().curve.name,
                      cert.signature_hash_algorithm.name,
                      cert.extensions.get_extension_for_class(x509.BasicConstraints).value.ca))
    assert certs[0] == certs[1]
    print("PASS: native/Python TLS certificates; CN, EC curve, SHA256, CA constraint, "
          "private/public key match, self-signature and idempotent reuse equal", flush=True)


def host_interop(root, programs, pg, pl, sharing, psycopg):
    import base64
    saved_home = os.environ["TURNBOOK_HOME"]
    home = root / "native-host"
    home.mkdir()
    os.environ["TURNBOOK_HOME"] = str(home)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    os.environ["TURNBOOK_PG_PORT"] = str(port)
    native = Native(root, db=str(root / "host-driver.sqlite"))
    try:
        result = native.call(action="host")
        assert result["ok"], result
        assert result["result"] == dict(hosting=True, moved=dict(projects=0, checkpoints=0),
                                         addresses=sharing._addresses(), firewall="not changed")
        account = native.call(action="account", name="teammate")
        assert account["ok"], account
        code = account["result"]["team_code"]
        value = pl._decode_team(code)
        value["h"] = ["127.0.0.1"]
        local_code = "gmt1." + base64.urlsafe_b64encode(json.dumps(value).encode()).decode()
        book = pl._team_ledger(local_code)
        assert book.names() == []
        book.db.close()
        def admin_connection(database=pl.HUB_DATABASE):
            return psycopg.connect(f"postgresql://postgres@127.0.0.1:{port}/{database}",
                                   passfile=str(home / "pgpass"), autocommit=True)
        with mock.patch.object(pl, "_admin", side_effect=admin_connection):
            accounts = native.call(action="admin", command="users", args={})
            assert accounts == dict(ok=True, result=pl.accounts())
            owner = next(a["member"] for a in accounts["result"] if a["hosting_person"])
            try:
                pl.remove_account(owner)
            except ValueError as error:
                assert native.call(action="admin", command="remove-user", args=dict(
                    name=owner)) == dict(ok=False, error=str(error))
            removed = native.call(action="admin", command="remove-user",
                                  args=dict(name="teammate"))
            assert removed["ok"], removed
            assert "teammate" not in [a["member"] for a in pl.accounts()]
        print("PASS: native hub host/accounts; Python joins over pinned TLS, account views "
              "agree, host removal is refused and teammate removal takes effect", flush=True)
    finally:
        native.close()
        sharing.close_readers()
        if (home / "postgres/postmaster.pid").exists():
            pg("pg_ctl", "-D", home / "postgres", "-m", "fast", "-w", "stop")
        os.environ["TURNBOOK_HOME"] = saved_home
        os.environ.pop("TURNBOOK_PG_PORT", None)


if __name__ == "__main__":
    main()
