CREATE TABLE IF NOT EXISTS librarian_relations(
 new_unit_id TEXT NOT NULL, existing_unit_id TEXT NOT NULL,
 new_source_sha256 TEXT NOT NULL, existing_source_sha256 TEXT NOT NULL,
 label TEXT NOT NULL CHECK(label IN ('newer_value','same_task','throwaway','unrelated')),
 score REAL NOT NULL, logits_json TEXT NOT NULL, head_version TEXT NOT NULL,
 model_sha256 TEXT NOT NULL, PRIMARY KEY(new_unit_id,existing_unit_id));
CREATE INDEX IF NOT EXISTS librarian_relations_existing ON librarian_relations(existing_unit_id);
CREATE TABLE IF NOT EXISTS librarian_relation_jobs(
 unit_id TEXT PRIMARY KEY, source_sha256 TEXT NOT NULL);
CREATE TRIGGER IF NOT EXISTS librarian_unit_shelve_insert AFTER INSERT ON librarian_units BEGIN
 DELETE FROM librarian_relations WHERE new_unit_id=new.id OR existing_unit_id=new.id;
 INSERT INTO librarian_relation_jobs VALUES(new.id,new.source_sha256)
 ON CONFLICT(unit_id) DO UPDATE SET source_sha256=excluded.source_sha256;
END;
CREATE TRIGGER IF NOT EXISTS librarian_unit_shelve_delete AFTER DELETE ON librarian_units BEGIN
 DELETE FROM librarian_relations WHERE new_unit_id=old.id OR existing_unit_id=old.id;
 DELETE FROM librarian_relation_jobs WHERE unit_id=old.id;
END;
