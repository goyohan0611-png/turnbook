
CREATE SCHEMA %1$I;
CREATE TABLE %1$I.ledger_projects(
    name TEXT PRIMARY KEY, created_by TEXT NOT NULL, created_at TEXT NOT NULL,
    instructions TEXT NOT NULL DEFAULT '');
CREATE TABLE %1$I.ledger_checkpoints(
    id TEXT PRIMARY KEY, project TEXT NOT NULL, stamp TEXT NOT NULL, created_at TEXT NOT NULL,
    status TEXT NOT NULL, actor_role TEXT NOT NULL DEFAULT current_user, payload TEXT NOT NULL);
CREATE TABLE %1$I.ledger_audit(
    stamp TEXT NOT NULL, at TEXT NOT NULL, actor_role TEXT NOT NULL DEFAULT current_user,
    actor TEXT NOT NULL, action TEXT NOT NULL, target TEXT NOT NULL);
GRANT %2$I TO %3$I;
GRANT %3$I TO %4$I;
GRANT USAGE ON SCHEMA %1$I TO %2$I;
GRANT SELECT ON ALL TABLES IN SCHEMA %1$I TO %2$I;
GRANT INSERT ON %1$I.ledger_audit TO %2$I;
GRANT UPDATE (status, payload) ON %1$I.ledger_checkpoints TO %2$I;
GRANT INSERT ON %1$I.ledger_checkpoints TO %3$I;
GRANT UPDATE (instructions) ON %1$I.ledger_projects TO %4$I;
ALTER TABLE %1$I.ledger_checkpoints ENABLE ROW LEVEL SECURITY;
ALTER TABLE %1$I.ledger_audit ENABLE ROW LEVEL SECURITY;
CREATE POLICY see ON %1$I.ledger_checkpoints FOR SELECT USING (true);
CREATE POLICY publish ON %1$I.ledger_checkpoints FOR INSERT WITH CHECK (actor_role = current_user);
DROP POLICY IF EXISTS retract ON %1$I.ledger_checkpoints;
CREATE POLICY retract ON %1$I.ledger_checkpoints FOR UPDATE
    USING (actor_role = current_user OR pg_has_role(current_user, %4$L, 'MEMBER'))
    WITH CHECK (actor_role = current_user OR (status = 'retracted'
                AND pg_has_role(current_user, %4$L, 'MEMBER')));
CREATE POLICY log ON %1$I.ledger_audit FOR INSERT WITH CHECK (actor_role = current_user);
CREATE POLICY see ON %1$I.ledger_audit FOR SELECT
    USING (actor_role = current_user OR pg_has_role(current_user, %4$L, 'MEMBER'))
