
CREATE TABLE IF NOT EXISTS hub_projects(
    name TEXT PRIMARY KEY, schema TEXT UNIQUE NOT NULL, created_by TEXT NOT NULL,
    created_at TEXT NOT NULL, key TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS ledger_accounts(member_role TEXT PRIMARY KEY, member TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS ledger_access(
    member_role TEXT NOT NULL, project TEXT NOT NULL, role TEXT NOT NULL,
    member TEXT NOT NULL, PRIMARY KEY(member_role, project));
UPDATE ledger_accounts a SET member = a.member || ' (' || right(a.member_role, 6) || ')'
    WHERE EXISTS (SELECT 1 FROM ledger_accounts b
                  WHERE b.member = a.member AND b.member_role < a.member_role);
UPDATE ledger_access x SET member = a.member FROM ledger_accounts a
    WHERE a.member_role = x.member_role AND x.member <> a.member;
CREATE UNIQUE INDEX IF NOT EXISTS ledger_accounts_member ON ledger_accounts(member);
CREATE TABLE IF NOT EXISTS hub_audit(
    stamp TEXT NOT NULL, at TEXT NOT NULL, actor_role TEXT NOT NULL, actor TEXT NOT NULL,
    action TEXT NOT NULL, target TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS hub_template(id INTEGER PRIMARY KEY, ddl TEXT NOT NULL)
