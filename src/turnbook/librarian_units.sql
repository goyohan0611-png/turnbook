CREATE TABLE IF NOT EXISTS librarian_units(
 id TEXT PRIMARY KEY, client TEXT NOT NULL, session_id TEXT NOT NULL, source_path TEXT NOT NULL,
 user_turn_id TEXT NOT NULL, assistant_turn_id TEXT, previous_id TEXT, next_id TEXT,
 source_sha256 TEXT NOT NULL, tokenizer_sha256 TEXT NOT NULL, unit_json TEXT NOT NULL,
 prepared_text TEXT NOT NULL, prepared_save_text TEXT NOT NULL,
 vector BLOB NOT NULL, vector_model TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS librarian_units_user ON librarian_units(user_turn_id);
CREATE INDEX IF NOT EXISTS librarian_units_assistant ON librarian_units(assistant_turn_id);
CREATE INDEX IF NOT EXISTS librarian_units_source ON librarian_units(client,session_id,source_path);
CREATE TABLE IF NOT EXISTS librarian_unit_jobs(
 client TEXT NOT NULL, session_id TEXT NOT NULL, source_path TEXT NOT NULL,
 generation INTEGER NOT NULL DEFAULT 1, PRIMARY KEY(client,session_id,source_path));
CREATE TRIGGER IF NOT EXISTS librarian_turn_insert AFTER INSERT ON conversation_turns BEGIN
 INSERT INTO librarian_unit_jobs VALUES(new.client,new.client_session_id,new.source_path,1)
 ON CONFLICT(client,session_id,source_path) DO UPDATE SET generation=generation+1;
END;
CREATE TRIGGER IF NOT EXISTS librarian_turn_update AFTER UPDATE OF content_redacted,raw_sha256,cwd ON conversation_turns BEGIN
 INSERT INTO librarian_unit_jobs VALUES(new.client,new.client_session_id,new.source_path,1)
 ON CONFLICT(client,session_id,source_path) DO UPDATE SET generation=generation+1;
 DELETE FROM librarian_units WHERE client=new.client AND session_id=new.client_session_id AND source_path=new.source_path;
END;
CREATE TRIGGER IF NOT EXISTS librarian_turn_delete AFTER DELETE ON conversation_turns BEGIN
 DELETE FROM librarian_units WHERE client=old.client AND session_id=old.client_session_id AND source_path=old.source_path;
 INSERT INTO librarian_unit_jobs VALUES(old.client,old.client_session_id,old.source_path,1)
 ON CONFLICT(client,session_id,source_path) DO UPDATE SET generation=generation+1;
END;
