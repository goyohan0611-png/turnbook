DROP POLICY IF EXISTS retract ON %1$I.ledger_checkpoints;
CREATE POLICY retract ON %1$I.ledger_checkpoints FOR UPDATE
    USING (actor_role = current_user OR pg_has_role(current_user, %4$L, 'MEMBER'))
    WITH CHECK (actor_role = current_user OR (status = 'retracted'
                AND pg_has_role(current_user, %4$L, 'MEMBER')))