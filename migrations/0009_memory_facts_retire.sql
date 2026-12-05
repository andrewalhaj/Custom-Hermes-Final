-- 0009: what retiring a fact needs of the store, added beside what is there.
-- A fact is withdrawn without a replacement by retiring it: the time and the reason, set together. A
-- current fact is one that is neither superseded nor retired. This file adds the two columns, the right
-- to set them, an index over a project's current texts and one over current facts' vectors, and the
-- search and the nearest-fact lookup over current facts. Nothing here changes or takes away what a
-- build deployed before it uses: that build goes on calling memory.search_live_facts and
-- memory.nearest_fact, which keep their own indexes and know nothing of retiring.
-- Until the index over live texts, facts_live_body_hash, is dropped, it still refuses a second fact of
-- a text whose first is retired: to that index a retired fact is live.
-- It needs pgvector 0.8.0 or later, for hnsw.iterative_scan.
-- Applied migrations are never edited; a change is a new file.

alter table memory.facts
  add column retired_at timestamptz,
  add column retired_reason text,
  add constraint facts_retired_with_reason check ((retired_at is null) = (retired_reason is null));

-- One current fact of a text for each project, no project counting as one project, as the index over
-- live texts has it. Every fact is current when this is built, so it holds what that index holds.
create unique index facts_current_body_hash on memory.facts (project, body_hash) nulls not distinct
  where superseded_by is null and retired_at is null;

-- Before the functions on purpose: building it loads pgvector's library, which defines
-- hnsw.iterative_scan, and until the library is loaded in this session a role that is not a superuser
-- may not set that parameter on a function.
create index facts_current_embedding_idx on memory.facts using hnsw (embedding halfvec_cosine_ops)
  where superseded_by is null and retired_at is null;

-- A machine's login retires a fact. The policy that lets it update a fact's row is 0007's.
grant update (retired_at, retired_reason) on memory.facts to memory_agent;

-- The facts search over current facts: memory.search_live_facts with one more condition, which repeats
-- the current indexes' condition exactly so that the planner uses them. Same arguments, same columns.
create function memory.search_current_facts(
  query_embedding public.halfvec(2560),
  query_text text,
  query_project text,
  pool integer,
  k integer
) returns table (
  id uuid,
  body text,
  basis text,
  created_at timestamptz,
  by_meaning integer,   -- the fact's place in the search by meaning, null when that search did not find it
  by_words integer,     -- its place in the search by words, null likewise
  score double precision
)
  language plpgsql
  stable
  -- pg_catalog first, so that nothing in public shadows a built-in; public holds pgvector.
  set search_path = pg_catalog, public, pg_temp
  -- The scope's filter applies after the index scan; keep scanning until enough rows pass it.
  set hnsw.iterative_scan = relaxed_order
as $function$
begin
  -- EXECUTE plans each call with its own values. A plan reused with generic parameters does not choose
  -- the vector index, and sorts every fact by distance instead.
  return query execute $query$
    with nearest as materialized (
      select f.id, f.embedding <=> $1 as distance
      from memory.facts f
      where f.superseded_by is null
        and f.retired_at is null
        and f.embedding is not null
        and (f.project is null or f.project = $3)
      order by f.embedding <=> $1
      limit $4
    ),
    -- relaxed_order can give rows slightly out of order, so they are ranked by distance again.
    by_meaning as (
      select nearest.id, row_number() over (order by nearest.distance)::integer as rank from nearest
    ),
    -- Any of the query's words: plainto_tsquery joins them with AND, so its operators become OR. A query
    -- of stop words alone leaves nothing to search with, and finds nothing by words.
    words as (
      select nullif(replace(plainto_tsquery('english'::regconfig, $2)::text, ' & ', ' | '), '')::tsquery as q
    ),
    by_words as (
      select f.id,
             row_number() over (order by ts_rank_cd(f.search_text, words.q) desc, f.created_at desc)::integer as rank
      from memory.facts f, words
      where f.superseded_by is null
        and f.retired_at is null
        and (f.project is null or f.project = $3)
        and f.search_text @@ words.q
      order by ts_rank_cd(f.search_text, words.q) desc, f.created_at desc
      limit $4
    ),
    fused as (
      select coalesce(m.id, w.id) as id, m.rank as by_meaning, w.rank as by_words,
             coalesce(1.0 / ($5 + m.rank), 0) + coalesce(1.0 / ($5 + w.rank), 0) as score
      from by_meaning m full join by_words w on m.id = w.id
    )
    select f.id, f.body, f.basis, f.created_at, fused.by_meaning, fused.by_words, fused.score::double precision
    from fused join memory.facts f on f.id = fused.id
    order by fused.score desc, fused.by_meaning nulls last
    limit $4
  $query$ using query_embedding, query_text, query_project, pool, k;
end
$function$;

-- The one current fact nearest a vector, among the facts of exactly `query_project`: memory.nearest_fact
-- with the same one more condition, and what that function's comment says of it holds here.
create function memory.nearest_current_fact(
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
  -- The caller acts on the one row it is given, so the scan goes on past the rows the project's filter
  -- drops in the true order of distance, where the search above may take them slightly out of order.
  set hnsw.iterative_scan = strict_order
as $function$
begin
  return query execute $query$
    select f.id, f.body, (1 - (f.embedding <=> $1))::double precision
    from memory.facts f
    where f.superseded_by is null
      and f.retired_at is null
      and f.embedding is not null
      and f.project is not distinct from $2
    order by f.embedding <=> $1
    limit 1
  $query$ using query_embedding, query_project;
end
$function$;

-- Postgres lets every role run a new function; only a machine's login may run these.
revoke execute on function memory.search_current_facts(public.halfvec, text, text, integer, integer) from public;
grant execute on function memory.search_current_facts(public.halfvec, text, text, integer, integer) to memory_agent;
revoke execute on function memory.nearest_current_fact(public.halfvec, text) from public;
grant execute on function memory.nearest_current_fact(public.halfvec, text) to memory_agent;

update memory.schema_level set level = 9;
