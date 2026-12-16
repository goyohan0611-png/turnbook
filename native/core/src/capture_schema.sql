CREATE TABLE IF NOT EXISTS conversation_turns(
          revision INTEGER PRIMARY KEY AUTOINCREMENT,
          turn_id TEXT NOT NULL UNIQUE,
          client TEXT NOT NULL,
          client_session_id TEXT NOT NULL,
          scope TEXT NOT NULL,
          cwd TEXT,
          happened_at TEXT NOT NULL,
          known_at TEXT NOT NULL,
          role TEXT NOT NULL,
          content_redacted TEXT NOT NULL,
          raw_sha256 TEXT NOT NULL,
          redaction_count INTEGER NOT NULL,
          source_path TEXT NOT NULL,
          source_ordinal INTEGER NOT NULL,
          fingerprint TEXT NOT NULL,
          content_z BLOB);
        CREATE INDEX IF NOT EXISTS conversation_scope_time
          ON conversation_turns(scope,happened_at DESC);
        CREATE INDEX IF NOT EXISTS conversation_session_time
          ON conversation_turns(client_session_id,happened_at);
        CREATE INDEX IF NOT EXISTS conversation_source
          ON conversation_turns(source_path,source_ordinal);
        CREATE INDEX IF NOT EXISTS conversation_workspace_time
          ON conversation_turns(cwd,happened_at DESC,revision DESC);
        CREATE INDEX IF NOT EXISTS conversation_windows_workspace_time
          ON conversation_turns(replace(cwd,char(92),'/') COLLATE NOCASE,
                                happened_at DESC,revision DESC);
        CREATE VIRTUAL TABLE IF NOT EXISTS conversation_turns_fts USING fts5(
          content_redacted, content='conversation_turns', content_rowid='revision',
          tokenize='unicode61');
        CREATE TABLE IF NOT EXISTS store_flags(name TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS coding_changes(
          revision INTEGER PRIMARY KEY AUTOINCREMENT,
          change_id TEXT NOT NULL UNIQUE,
          project_id TEXT NOT NULL,
          session_id TEXT NOT NULL,
          workspace TEXT NOT NULL,
          happened_at TEXT NOT NULL,
          known_at TEXT NOT NULL,
          change_kind TEXT NOT NULL,
          file_path TEXT NOT NULL,
          language TEXT NOT NULL,
          before_sha256 TEXT,
          after_sha256 TEXT,
          reason TEXT NOT NULL,
          related_tests_json TEXT NOT NULL,
          diff_ref TEXT NOT NULL,
          before_ref TEXT,
          after_ref TEXT,
          provenance_json TEXT NOT NULL,
          fingerprint TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS coding_change_symbols(
          change_id TEXT NOT NULL,
          symbol_name TEXT NOT NULL,
          symbol_kind TEXT NOT NULL,
          side TEXT NOT NULL,
          start_line INTEGER NOT NULL,
          end_line INTEGER NOT NULL,
          PRIMARY KEY(change_id,symbol_name,side),
          FOREIGN KEY(change_id) REFERENCES coding_changes(change_id));
        CREATE INDEX IF NOT EXISTS coding_project_time
          ON coding_changes(project_id,happened_at DESC);
        CREATE INDEX IF NOT EXISTS coding_file_time
          ON coding_changes(file_path,happened_at DESC);
        CREATE INDEX IF NOT EXISTS coding_symbol_name
          ON coding_change_symbols(symbol_name,change_id);

CREATE TABLE IF NOT EXISTS associative_meta(
          key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS associative_engrams(
          revision INTEGER PRIMARY KEY AUTOINCREMENT,
          engram_id TEXT NOT NULL UNIQUE,
          source_kind TEXT NOT NULL,
          source_id TEXT NOT NULL,
          scope TEXT NOT NULL,
          happened_at TEXT NOT NULL,
          strength REAL NOT NULL,
          access_count INTEGER NOT NULL DEFAULT 0,
          last_activated_at TEXT,
          signature_json TEXT NOT NULL,
          fingerprint TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS associative_scope_revision
          ON associative_engrams(scope,revision DESC);
        CREATE TABLE IF NOT EXISTS associative_terms(
          term TEXT NOT NULL,
          engram_id TEXT NOT NULL,
          PRIMARY KEY(term,engram_id),
          FOREIGN KEY(engram_id) REFERENCES associative_engrams(engram_id));
        CREATE INDEX IF NOT EXISTS associative_term_engram
          ON associative_terms(engram_id,term);
        CREATE TABLE IF NOT EXISTS associative_edges(
          source_engram_id TEXT NOT NULL,
          target_engram_id TEXT NOT NULL,
          relation TEXT NOT NULL,
          weight REAL NOT NULL,
          evidence_count INTEGER NOT NULL,
          reinforced_at TEXT NOT NULL,
          PRIMARY KEY(source_engram_id,target_engram_id,relation),
          FOREIGN KEY(source_engram_id) REFERENCES associative_engrams(engram_id),
          FOREIGN KEY(target_engram_id) REFERENCES associative_engrams(engram_id));
        CREATE INDEX IF NOT EXISTS associative_edge_source
          ON associative_edges(source_engram_id,weight DESC);
        CREATE TABLE IF NOT EXISTS associative_pending_edges(
          source_engram_id TEXT NOT NULL,
          target_engram_id TEXT NOT NULL,
          relation TEXT NOT NULL,
          weight REAL NOT NULL,
          reinforced_at TEXT NOT NULL,
          PRIMARY KEY(source_engram_id,target_engram_id,relation));
        CREATE VIRTUAL TABLE IF NOT EXISTS associative_engrams_fts USING fts5(
          engram_id UNINDEXED, text, tokenize='unicode61');

CREATE TRIGGER IF NOT EXISTS conversation_turns_ai
AFTER INSERT ON conversation_turns WHEN new.content_z IS NULL BEGIN
INSERT INTO conversation_turns_fts(rowid,content_redacted)
VALUES(new.revision,new.content_redacted); END;
INSERT OR IGNORE INTO associative_meta VALUES('version','engram-associative-layer-v0.6');
