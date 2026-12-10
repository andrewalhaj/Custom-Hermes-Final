-- 0012: what a session's digest needs of the store, added beside what is there.
-- A row of memory.facts is a single fact or a session's digest, and `kind` says which. A digest is never
-- compared with facts, and a session keeps one current digest, a current row being one that is neither
-- superseded nor retired. This file adds the column, the check that a row is a digest by kind exactly
-- when it is one by origin, the rule of one current digest for a session, and a nearest-fact lookup that
-- leaves digests out.
-- Nothing here changes or takes away what a build deployed before it uses. That build names no kind in
-- its insert: its rows get the default, `fact`, which is what they are, since it stores only the origins
-- `explicit` and `extracted`. It goes on calling memory.nearest_current_fact, which is left as it is and
-- returns a digest when one is nearest. The store does not keep such a build from marking a digest as
-- superseded by a fact: once any host stores digests, no host may run a build from before the one that
-- calls the new lookup.
-- No index on session_id alone: the rule's own index, over current digests by session, is what a lookup
-- of a session's current digest reads, when it repeats the rule's condition exactly.
-- It needs pgvector 0.8.0 or later, for hnsw.iterative_scan.
-- Applied migrations are never edited; a change is a new file.

alter table memory.facts
  add column kind text not null default 'fact'
    constraint facts_kind_known check (kind in ('fact', 'digest'));

-- 0011 let a row be stored with the origin `digest` before there was a kind to say so. No build wrote
-- one, but the check below could not be added over such a row.
update memory.facts set kind = 'digest' where origin = 'digest';

alter table memory.facts
  add constraint facts_digest_by_kind_and_origin check ((kind = 'digest') = (origin = 'digest'));

-- One current digest for a session. Checked at commit and not at each statement: a session's new digest
-- is written and the old one marked as superseded in one transaction, which holds two for a moment. Two
-- ends of a session at the same time each find no current digest and each write one; the second to
-- commit is refused here. A digest with no session is held to nothing.
alter table memory.facts
  add constraint facts_one_live_digest_per_session
    exclude using btree (session_id with =)
    where (kind = 'digest' and superseded_by is null and retired_at is null)
    deferrable initially deferred;

-- The one current fact nearest a vector, among the single facts of exactly `query_project`:
-- memory.nearest_current_fact with one more condition, and what 0009 says of that function holds here.
-- A new fact is compared with this row and may supersede it, which it must never do to a digest; and a
-- digest nearer than the nearest fact must not hide that fact, so digests are left out in here and not
-- by the caller, which is given one row.
-- After the statements above on purpose: they read memory.facts, which opens its vector index and so
-- loads pgvector's library. The library defines hnsw.iterative_scan, and until it is loaded in this
-- session a role that is not a superuser may not set that parameter on a function.
create function memory.nearest_current_fact_not_digest(
  query_embedding public.halfvec(2560),
  query_project text
) returns table (
  id uuid,
  body text,
  similarity double precision   -- cosine similarity, 1 for the same direction
)
  language plpgsql
  stable
  set search_path = pg_catalog, public, pg_temp
  set hnsw.iterative_scan = strict_order
as $function$
begin
  return query execute $query$
    select f.id, f.body, (1 - (f.embedding <=> $1))::double precision
    from memory.facts f
    where f.superseded_by is null
      and f.retired_at is null
      and f.kind = 'fact'
      and f.embedding is not null
      and f.project is not distinct from $2
    order by f.embedding <=> $1
    limit 1
  $query$ using query_embedding, query_project;
end
$function$;

-- Postgres lets every role run a new function; only a machine's login may run this one.
revoke execute on function memory.nearest_current_fact_not_digest(public.halfvec, text) from public;
grant execute on function memory.nearest_current_fact_not_digest(public.halfvec, text) to memory_agent;

update memory.schema_level set level = 12;
