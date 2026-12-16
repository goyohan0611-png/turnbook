
ALTER TABLE hub_projects ENABLE ROW LEVEL SECURITY;
ALTER TABLE ledger_access ENABLE ROW LEVEL SECURITY;
ALTER TABLE ledger_accounts ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS member_read ON hub_projects;
CREATE POLICY member_read ON hub_projects FOR SELECT USING (hub_can(name, '_r'));
DROP POLICY IF EXISTS member_read ON ledger_access;
CREATE POLICY member_read ON ledger_access FOR SELECT USING (hub_can(project, '_r'));
DROP POLICY IF EXISTS everyone ON ledger_accounts;
CREATE POLICY everyone ON ledger_accounts FOR SELECT USING (true)
