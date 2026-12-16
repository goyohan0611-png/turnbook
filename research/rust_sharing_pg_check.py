"""Native libpq/Python hub comparisons on two disposable databases; never uses a real hub.

Exit 0 means the exercised table rows, sealing and deletion match. This is a transport
prototype gate, not a claim that hub provisioning or the service no longer needs Python.
"""
from contextlib import closing
from pathlib import Path
from unittest import mock
import argparse
import base64
import json
import os
import socket
import sqlite3
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, default=ROOT / "native/core/target/release/examples"
                        / ("sharing_native.exe" if os.name == "nt" else "sharing_native"))
    parser.add_argument("--pg-bin", type=Path)
    args = parser.parse_args()
    from rust_sharing_native_check import isolate
    with tempfile.TemporaryDirectory(prefix="turnbook-stage4-pg-") as directory:
        root = Path(directory)
        isolate(root)
        sys.path.insert(0, str(ROOT / "src"))
        import psycopg

        from turnbook import forget, sharing

        programs = args.pg_bin or sharing.postgres_bin()
        library = programs / ("libpq.dll" if os.name == "nt" else "../lib/libpq.so.5")
        os.environ["PATH"] = str(programs) + os.pathsep + os.environ["PATH"]
        cluster = root / "cluster"

        def pg(name, *arguments):
            with tempfile.TemporaryFile() as output:
                result = subprocess.run([str(programs / sharing._exe(name)), *map(str, arguments)],
                                        stdout=output, stderr=subprocess.STDOUT, timeout=90,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                        | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
                output.seek(0)
                text = output.read().decode(errors="replace")
                assert result.returncode == 0, (name, result.returncode, text)

        pg("initdb", "-D", cluster, "-U", "postgres", "-A", "trust", "--no-locale", "-E", "UTF8")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        started = False
        try:
            pg("pg_ctl", "-D", cluster, "-l", root / "server.log", "-o",
               f"-h 127.0.0.1 -p {port}", "-w", "start")
            started = True
            admin = f"postgresql://postgres@127.0.0.1:{port}/postgres"
            with psycopg.connect(admin, autocommit=True) as db:
                db.execute("CREATE DATABASE py")
                db.execute("CREATE DATABASE rs")
            uris = [f"postgresql://postgres:p%40ss%3Aword@127.0.0.1:{port}/{name}"
                    for name in ("py", "rs")]
            for uri in uris:
                with sharing._pg(uri) as db:
                    db.execute("UPDATE sharing_hub SET id='comparison-hub'")

            def native(op, **fields):
                request = dict(op=op, uri=uris[1], libpq=str(library), **fields)
                # A local pg_ctl may pass inherited handles to the long-lived server.
                # Files let us await the driver without awaiting the server's pipe EOF.
                with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
                    result = subprocess.run([str(args.exe)], input=json.dumps(request) + "\n",
                                            text=True, encoding="utf-8", stdout=output,
                                            stderr=errors, timeout=90,
                                            creationflags=getattr(
                                                subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
                    output.seek(0)
                    errors.seek(0)
                    assert result.returncode == 0, (result.returncode, errors.read())
                    answer = json.loads(output.read())
                assert answer["ok"], answer
                return answer["result"]

            def rows(uri):
                with sharing._pg(uri) as db:
                    return db.execute("SELECT seq,device,line FROM sharing ORDER BY seq").fetchall()

            for certificate in (None, base64.urlsafe_b64encode(b"certificate-fixture").decode()):
                code = "gm1." + base64.urlsafe_b64encode(json.dumps(dict(
                    h=["127.0.0.1"], p=port, k="p@ss:한글", c=certificate)).encode()).decode()
                assert native("joined", code=code) == sharing._joined(code)
                if certificate:
                    cert = next((Path(os.environ["TURNBOOK_HOME"]) / "hubs").glob("*.crt"))
                    assert "-----BEGIN CERTIFICATE-----" in cert.read_text()

            lines = sharing._lines([
                ("turn", {"turn_id": "t1", "content": "다른 PC의 줄"}),
                ("memory", {"memory_id": "m1", "content": "한글 🧠"}),
                ("forget", {"turn_ids": ["t1"], "memory_ids": []}),
            ])
            assert native("pg_append", lines=lines) == len(lines)
            actual_rows = rows(uris[1])
            key = sharing._line_key(uris[0])
            tokens = iter([r[2][len(sharing.SEALED):].encode() for r in actual_rows])

            def same_random_inputs(data):
                token = next(tokens)
                raw = base64.urlsafe_b64decode(token)
                return key._encrypt_from_parts(data, int.from_bytes(raw[1:9], "big"), raw[9:25])

            with mock.patch.object(key, "encrypt", side_effect=same_random_inputs):
                sharing._pg_append(uris[0], lines)
            assert rows(uris[0]) == actual_rows, "seq/device/sealed line bytes differ"
            for limit in (1, 2, 3, 2000):
                result = native("pg_read", after=0, limit=limit)
                expected = sharing._read_rows(uris[0],
                    "SELECT seq,line FROM sharing WHERE seq>%s ORDER BY seq LIMIT %s", (0, limit))
                assert result["source"] == "postgres:comparison-hub"
                assert result["rows"] == [list(r) for r in expected]
                assert result["opened"] == [sharing._unseal(uris[0], row[1]) for row in expected]
                assert result["more"] == (len(expected) == limit)
            ids = {"turn_ids": ["t1"], "memory_ids": []}
            assert native("pg_scrub", ids=ids) == forget.scrub_shared(uris[0], ids)
            assert rows(uris[0]) == rows(uris[1])
            # An unauthenticated plaintext row on a keyed hub is refused, but its seq is consumed.
            for uri in uris:
                with sharing._pg(uri) as db:
                    db.execute("INSERT INTO sharing(device,line) VALUES('rogue','plaintext')")
            result = native("pg_read", after=3)
            assert len(result["rows"]) == 1 and result["opened"] == []
            assert native("pg_seal_existing") == sharing._seal_existing(uris[0]) == 1
            for uri in uris:
                assert sharing._unseal(uri, rows(uri)[-1][2]) == "plaintext"
            product(root, admin, programs, library, pg, sharing, forget, psycopg)
            local_product(root, programs, pg, native, sharing, psycopg)
            assert "onnxruntime" not in sys.modules
            print("PASS: scratch PostgreSQL; seq/device/sealed bytes, bounded reads, "
                  "keyed plaintext refusal, scrub/tombstone retention and old-row sealing equal")
        finally:
            sharing.close_readers()
            if started or (cluster / "postmaster.pid").exists():
                pg("pg_ctl", "-D", cluster, "-m", "fast", "-w", "stop")
    return 0


def product(root, admin, programs, library, pg, sharing, forget, psycopg):
    """The product controller, not the direct transport driver, imports and deletes rows."""
    from turnbook.conversation_memory import ConversationMemoryStore
    from turnbook.local_brain import LocalBrainStore
    # Exercise the product's native runtime/library discovery, rather than a forced DLL.
    os.environ.pop("TURNBOOK_LIBPQ", None)
    os.environ["TURNBOOK_RUNTIME"] = str(programs.parent.parent)
    uris = [admin.rsplit("/", 1)[0] + f"/core_{n}" for n in ("py", "rs")]
    with psycopg.connect(admin, autocommit=True) as db:
        for name in ("core_py", "core_rs"):
            db.execute(f"CREATE DATABASE {name}")
    for uri in uris:
        with sharing._pg(uri) as db:
            db.execute("UPDATE sharing_hub SET id='product-hub'")
    pydb, rsdb = (root / f"core-{name}.sqlite" for name in ("py", "rs"))
    for db in (pydb, rsdb):
        with ConversationMemoryStore(db), LocalBrainStore(db):
            pass
    config = root / "core.json"
    config.write_text(json.dumps(dict(db_path=str(rsdb), memory_folder=uris[1])))
    exe = ROOT / "native/core/target/release/examples/sharing_core.exe"
    child = subprocess.Popen([str(exe), str(config)], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, encoding="utf-8", creationflags=getattr(
                                 subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))

    def call(action, **fields):
        child.stdin.write(json.dumps(dict(action=action, **fields)) + "\n")
        child.stdin.flush()
        answer = json.loads(child.stdout.readline())
        assert answer["ok"], answer
        return answer["result"]

    def snapshot(db):
        with closing(sqlite3.connect(db)) as conn:
            return {table: conn.execute(f'SELECT * FROM "{table}" ORDER BY 1').fetchall()
                    for table in ("local_brain_memories", "local_brain_memory_profiles",
                                  "brain_log_cursor", "brain_log_pending", "forgotten_ids")
                    if conn.execute("SELECT 1 FROM sqlite_master WHERE name=?",
                                    (table,)).fetchone()}

    try:
        assert call("support")["postgres"] is True
        at = "2026-11-09T01:00:00"
        memory = dict(memory_id="product-m1", scope="global", memory_type="FACT",
                      title="한글", content="두 PC의 데이터", effective_at=at, known_at=at,
                      actor="assistant", tags=[], entities=[],
                      provenance=dict(source_type="test", source_ref="pg"),
                      supersedes_memory_id=None)
        call("publish", kind="memory", record=memory, now=at)
        with sharing._pg(uris[1]) as db:
            line = db.execute("SELECT line FROM sharing").fetchone()[0]
        with sharing._pg(uris[0]) as db:
            db.execute("INSERT INTO sharing(device,line) VALUES('product',%s)", (line,))
        assert call("pull") == sharing.sync(uris[0], pydb)
        assert snapshot(rsdb) == snapshot(pydb)
        assert call("pull") == sharing.sync(uris[0], pydb)
        # More than one batch of malformed records still consumes all raw sequence numbers.
        for uri in uris:
            with sharing._pg(uri) as db:
                db.execute("INSERT INTO sharing(device,line) "
                           "SELECT 'rogue','invalid JSON' FROM generate_series(1,2001)")
        assert call("pull") == sharing.sync(uris[0], pydb)
        assert snapshot(rsdb) == snapshot(pydb)
        ids = dict(turn_ids=[], memory_ids=["product-m1"])
        assert call("forget", ids=ids) == forget.forget_ids(ids, pydb, uris[0])
        assert snapshot(rsdb) == snapshot(pydb)
        assert call("retry", wait=True) == forget.retry_deletions(pydb, wait=True)
        for uri in uris:
            with sharing._pg(uri) as db:
                assert db.execute("SELECT count(*) FROM sharing WHERE line LIKE '%forget%'")\
                    .fetchone()[0] == 1
        assert call("pull") == sharing.sync(uris[0], pydb)
        assert snapshot(rsdb) == snapshot(pydb)
        print("PASS: product PG controller; publication, imports, 2001-row backlog, "
              "hub sequence cursors, tombstones and durable deletion equal")
    finally:
        child.stdin.close()
        child.wait(timeout=30)
        assert child.returncode == 0, child.stderr.read()


def local_product(root, programs, pg, native, sharing, psycopg):
    original_home = os.environ["TURNBOOK_HOME"]
    os.environ["TURNBOOK_POSTGRES_BIN"] = str(programs)
    observed = []
    try:
        for implementation in ("rust", "python"):
            home = root / f"local-{implementation}"
            home.mkdir()
            os.environ["TURNBOOK_HOME"] = str(home)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            os.environ["TURNBOOK_PG_PORT"] = str(port)
            try:
                if implementation == "rust":
                    uri = native("local")
                else:
                    with mock.patch.object(sharing, "PORT", port), mock.patch.object(
                            sharing, "postgres_bin", return_value=programs):
                        uri = sharing.local_postgres()
                assert uri == f"postgresql://graphmind@127.0.0.1:{port}/graphmind"
                with psycopg.connect(uri, passfile=str(home / "pgpass")) as db:
                    observed.append(db.execute(
                        "SELECT current_user,current_database(),rolsuper,rolcreatedb "
                        "FROM pg_roles WHERE rolname=current_user").fetchone())
                hba = (home / "postgres/pg_hba.conf").read_text()
                assert not any(line.rstrip().endswith("trust") for line in hba.splitlines()
                               if not line.lstrip().startswith("#"))
                # Second start reuses the same cluster, role, database and passwords.
                before = (home / "pgpass").read_bytes()
                if implementation == "rust":
                    assert native("local") == uri
                else:
                    with mock.patch.object(sharing, "PORT", port), mock.patch.object(
                            sharing, "postgres_bin", return_value=programs):
                        assert sharing.local_postgres() == uri
                assert (home / "pgpass").read_bytes() == before
            finally:
                sharing.close_readers()
                if (home / "postgres/postmaster.pid").exists():
                    pg("pg_ctl", "-D", home / "postgres", "-m", "fast", "-w", "stop")
        assert observed[0] == observed[1]
        print("PASS: native/Python local hub init/start/reuse; SCRAM, non-superuser role "
              "and persistent password file equal")
    finally:
        os.environ["TURNBOOK_HOME"] = original_home
        os.environ.pop("TURNBOOK_PG_PORT", None)
        os.environ.pop("TURNBOOK_POSTGRES_BIN", None)


if __name__ == "__main__":
    raise SystemExit(main())
