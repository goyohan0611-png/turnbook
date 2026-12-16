
        CREATE TABLE IF NOT EXISTS local_brain_meta(
          key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS local_brain_memories(
          revision INTEGER PRIMARY KEY AUTOINCREMENT,
          memory_id TEXT NOT NULL UNIQUE,
          scope TEXT NOT NULL,
          memory_type TEXT NOT NULL,
          title TEXT NOT NULL,
          content TEXT NOT NULL,
          effective_at TEXT NOT NULL,
          known_at TEXT NOT NULL,
          actor TEXT NOT NULL,
          tags_json TEXT NOT NULL,
          entities_json TEXT NOT NULL,
          provenance_json TEXT NOT NULL,
          supersedes_memory_id TEXT,
          fingerprint TEXT NOT NULL,
          FOREIGN KEY(supersedes_memory_id) REFERENCES local_brain_memories(memory_id));
        CREATE INDEX IF NOT EXISTS local_brain_scope_clock
          ON local_brain_memories(scope,known_at,effective_at,revision);
        CREATE INDEX IF NOT EXISTS local_brain_type
          ON local_brain_memories(memory_type,revision);
        CREATE TABLE IF NOT EXISTS local_brain_memory_profiles(
          memory_id TEXT PRIMARY KEY,
          schema_version TEXT NOT NULL,
          memory_class TEXT NOT NULL,
          modality TEXT NOT NULL,
          retention TEXT NOT NULL,
          importance REAL NOT NULL,
          confidence REAL NOT NULL,
          attributes_json TEXT NOT NULL,
          related_memory_ids_json TEXT NOT NULL,
          fingerprint TEXT NOT NULL,
          FOREIGN KEY(memory_id) REFERENCES local_brain_memories(memory_id));
        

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
        
CREATE TRIGGER IF NOT EXISTS conversation_turns_ai AFTER INSERT ON conversation_turns WHEN new.content_z IS NULL BEGIN
INSERT INTO conversation_turns_fts(rowid,content_redacted) VALUES(new.revision,new.content_redacted); END;
