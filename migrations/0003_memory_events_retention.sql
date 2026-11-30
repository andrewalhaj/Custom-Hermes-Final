-- 0003: retention of events, run inside the database, and the maintenance role that owns it (issue #84).
-- ARCHITECTURE.md section 4.3 and OPERATIONS.md section 4: a function owned by memory_maintenance, so no
-- host holds a login that can delete. This file does not schedule it: a maintainer schedules the pg_cron
-- job afterwards, as the role that applied this file (OPERATIONS.md section 4).
-- Session chunks have no table yet; their retention arrives with it. Facts are kept.
-- Works with the code deployed before it (rule C10): it adds a role, a function and policies for that role
-- only, and changes nothing memory_agent has.

-- The hand-over below grants and revokes by current_user and session_user. Under SET ROLE the right to run
-- the function would go to the wrong role and the switched-to role would stay able to act as
-- memory_maintenance, so refuse before anything changes.
do $$
begin
  if session_user <> current_user then
    raise exception '0003: apply as the login itself, not under SET ROLE (session %, current %)',
      session_user, current_user;
  end if;
end
$$;

-- No login joins this role; only the function below runs as it. Nothing on facts or the store level.
create role memory_maintenance nologin;
grant usage on schema memory to memory_maintenance;

grant select, delete, insert on memory.events to memory_maintenance;
create policy events_maintenance_select on memory.events for select to memory_maintenance using (true);
create policy events_maintenance_delete on memory.events for delete to memory_maintenance using (true);
-- To record each run: the policy admits retention's own success row and nothing else.
create policy events_maintenance_insert on memory.events for insert to memory_maintenance
  with check (source = 'database' and code = 'job.succeeded' and detail->>'job' = 'retention');

create function memory.retain_events() returns void
  language plpgsql
  security definer
  set search_path = pg_catalog, pg_temp   -- the PostgreSQL documentation's advice for security definer
as $$
declare
  old integer;
  removed integer;
begin
  -- guard.bypassed rows stay: the heartbeat would record a session it finds no row for again (5.6).
  select count(*) into old from memory.events
    where at < now() - interval '90 days' and code <> 'guard.bypassed';
  delete from memory.events where at < now() - interval '90 days' and code <> 'guard.bypassed';
  get diagnostics removed = row_count;
  -- The job-health check reads job, input and output from job.succeeded (ARCHITECTURE.md section 6.1).
  insert into memory.events (source, code, result, detail)
    values ('database', 'job.succeeded', 'ok',
            jsonb_build_object('job', 'retention', 'input', old, 'output', removed));
end
$$;

-- Postgres grants execute to PUBLIC on a new function; no machine's login may run this one.
revoke execute on function memory.retain_events() from public;
-- Supabase's postgres is no superuser: to hand the function to a role it created it must be able to SET
-- ROLE to it, and that role needs create on the schema, for the change only. Neither is kept. As the new
-- owner, the role grants execute to the login applying this migration, which schedules the pg_cron job.
grant create on schema memory to memory_maintenance;
grant memory_maintenance to current_user with set true, inherit false;
alter function memory.retain_events() owner to memory_maintenance;
set role memory_maintenance;
grant execute on function memory.retain_events() to session_user;
reset role;
revoke memory_maintenance from current_user;
revoke create on schema memory from memory_maintenance;

update memory.schema_level set level = 3;
