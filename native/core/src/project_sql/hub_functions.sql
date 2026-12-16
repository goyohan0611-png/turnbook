
CREATE OR REPLACE FUNCTION hub_join(g text, r text) RETURNS void
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, public, pg_temp AS $f$
BEGIN
  -- without SET (Postgres 16+): the member uses the group's rights but cannot SET ROLE to it,
  -- so taking the group away ends those rights in every session at commit. Ending sessions
  -- instead raced: a reconnect before the commit could SET ROLE and keep the group.
  EXECUTE format('GRANT %I TO %I', g, r) || CASE
    WHEN current_setting('server_version_num')::int >= 160000 THEN ' WITH SET FALSE' ELSE '' END;
END $f$;
CREATE OR REPLACE FUNCTION hub_schema(p text) RETURNS text
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = pg_catalog, public, pg_temp AS $f$
  SELECT schema FROM hub_projects WHERE name = p
$f$;
CREATE OR REPLACE FUNCTION hub_in_group(r text, g text) RETURNS boolean
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, public, pg_temp AS $f$
BEGIN
  IF r IS NULL OR g IS NULL OR NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = r)
     OR NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = g) THEN
    RETURN false;
  END IF;
  RETURN pg_has_role(r, g, 'MEMBER');
END $f$;
CREATE OR REPLACE FUNCTION hub_can(p text, level text) RETURNS boolean
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = pg_catalog, public, pg_temp AS $f$
  SELECT hub_in_group(session_user, hub_schema(p) || level)
$f$;
CREATE OR REPLACE FUNCTION hub_project_key(p text) RETURNS text
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, public, pg_temp AS $f$
BEGIN
  IF NOT hub_can(p, '_r') THEN RAISE EXCEPTION 'permission denied for project %', p; END IF;
  RETURN (SELECT key FROM hub_projects WHERE name = p);
END $f$;
CREATE OR REPLACE FUNCTION hub_create_project_for(r text, p text, who text, at text, k text)
RETURNS boolean LANGUAGE plpgsql SECURITY DEFINER
SET search_path = pg_catalog, public, pg_temp AS $f$
DECLARE s text := 'p_' || left(md5(p), 12); g text;
BEGIN
  IF EXISTS (SELECT 1 FROM hub_projects WHERE name = p) THEN RETURN false; END IF;
  FOREACH g IN ARRAY ARRAY[s || '_r', s || '_w', s || '_o'] LOOP
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = g) THEN
      EXECUTE format('CREATE ROLE %I NOLOGIN', g);
    END IF;
  END LOOP;
  EXECUTE format((SELECT ddl FROM hub_template WHERE id = 1), s, s || '_r', s || '_w', s || '_o');
  EXECUTE format('INSERT INTO %I.ledger_projects(name, created_by, created_at) VALUES (%L, %L, %L)',
                 s, p, who, at);
  INSERT INTO hub_projects VALUES (p, s, who, at, k);
  PERFORM hub_join(s || '_o', r);
  INSERT INTO ledger_access VALUES (r, p, 'owner',
    COALESCE((SELECT member FROM ledger_accounts WHERE member_role = r), who));
  RETURN true;
END $f$;
CREATE OR REPLACE FUNCTION hub_create_project(p text, who text, at text, k text) RETURNS boolean
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, public, pg_temp AS $f$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM ledger_accounts WHERE member_role = session_user) THEN
    RAISE EXCEPTION 'permission denied: no account on this hub';
  END IF;
  RETURN hub_create_project_for(session_user, p, who, at, k);
END $f$;
CREATE OR REPLACE FUNCTION hub_set_member(p text, r text, level text) RETURNS text
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, public, pg_temp AS $f$
DECLARE s text := hub_schema(p); m text; was text;
BEGIN
  SELECT member INTO m FROM ledger_accounts WHERE member_role = r;
  IF NOT FOUND THEN RAISE EXCEPTION 'NO_ACCOUNT'; END IF;
  SELECT role INTO was FROM ledger_access WHERE member_role = r AND project = p;
  EXECUTE format('REVOKE %I, %I, %I FROM %I', s || '_r', s || '_w', s || '_o', r);
  DELETE FROM ledger_access WHERE member_role = r AND project = p;
  IF level IS NOT NULL THEN
    PERFORM hub_join(s || CASE level WHEN 'owner' THEN '_o' WHEN 'editor' THEN '_w' ELSE '_r' END,
                     r);
    INSERT INTO ledger_access VALUES (r, p, level, m);
  END IF;
  IF NOT EXISTS (SELECT 1 FROM ledger_access WHERE project = p AND role = 'owner') THEN
    RAISE EXCEPTION 'LAST_OWNER';
  END IF;
  -- before Postgres 16 a session could SET ROLE to the group and keep it after losing it: end
  -- that member's sessions on this hub (16+: hub_join grants without SET, nothing to end).
  -- Not the host: an owner granting and revoking the host must not cut the host's sessions.
  IF current_setting('server_version_num')::int < 160000 AND r <> 'graphmind'
     AND was IS NOT NULL AND (level IS NULL OR array_position(ARRAY['viewer','editor','owner'],
                              level) < array_position(ARRAY['viewer','editor','owner'], was)) THEN
    PERFORM pg_terminate_backend(pid) FROM pg_stat_activity
      WHERE usename = r AND datname = current_database() AND pid <> pg_backend_pid();
  END IF;
  RETURN m;
END $f$;
CREATE OR REPLACE FUNCTION hub_grant(p text, r text, level text) RETURNS text
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, public, pg_temp AS $f$
BEGIN
  IF NOT hub_can(p, '_o') THEN
    RAISE EXCEPTION 'permission denied: only the project''s owner adds members';
  END IF;
  IF level NOT IN ('owner', 'editor', 'viewer') THEN RAISE EXCEPTION 'invalid role'; END IF;
  RETURN hub_set_member(p, r, level);
END $f$;
CREATE OR REPLACE FUNCTION hub_revoke(p text, r text) RETURNS boolean
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, public, pg_temp AS $f$
BEGIN
  IF NOT (hub_can(p, '_o') OR r = session_user) THEN
    RAISE EXCEPTION 'permission denied: only the project''s owner removes members';
  END IF;
  IF NOT EXISTS (SELECT 1 FROM ledger_access WHERE member_role = r AND project = p) THEN
    RETURN false;
  END IF;
  PERFORM hub_set_member(p, r, NULL);
  RETURN true;
END $f$;
CREATE OR REPLACE FUNCTION hub_role_of(who text) RETURNS text
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = pg_catalog, public, pg_temp AS $f$
  SELECT member_role FROM ledger_accounts WHERE member = who LIMIT 1
$f$;
CREATE OR REPLACE FUNCTION hub_rename(who text) RETURNS text
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, public, pg_temp AS $f$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM ledger_accounts WHERE member_role = session_user) THEN
    RAISE EXCEPTION 'permission denied: no account on this hub';
  END IF;
  IF length(who) < 1 OR length(who) > 40 THEN RAISE EXCEPTION 'invalid name'; END IF;
  IF EXISTS (SELECT 1 FROM ledger_accounts WHERE member = who AND member_role <> session_user)
  THEN
    RAISE EXCEPTION 'NAME_TAKEN';
  END IF;
  UPDATE ledger_accounts SET member = who WHERE member_role = session_user;
  UPDATE ledger_access SET member = who WHERE member_role = session_user;
  RETURN who;
END $f$
