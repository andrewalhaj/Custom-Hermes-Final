-- 0006: the facts search, one function, and the index its search by meaning reads (issue #161).
-- It needs pgvector 0.8.0 or later, for hnsw.iterative_scan.
-- ARCHITECTURE.md section 3.4: the facts of the session's scope, by meaning and by words, each a ranked
-- list of at most `pool` rows, fused by reciprocal rank with the constant `k`. A session in a project
-- reads its own facts and those with no project; a session with no project, whose `query_project` is
-- null, reads only those with none, because a comparison with null is never true.
-- The function runs as its caller, so a machine's login searches under its own grants and row policies.
-- A build deployed before this file calls neither the function nor the index, and searches as it did.
-- Applied migrations are never edited; a change is a new file.

-- Over every fact that has a vector. The columns that make a fact live arrive later, with an index over
-- live rows in place of this one.
-- It comes before the function on purpose: building it loads pgvector's library, which defines
-- hnsw.iterative_scan, and until the library is loaded in this session a role that is not a superuser
-- may not set that parameter on the function.
create index facts_embedding_idx on memory.facts using hnsw (embedding halfvec_cosine_ops);

create function memory.search_facts(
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
      where f.embedding is not null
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
      where (f.project is null or f.project = $3)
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

-- Postgres lets every role run a new function; only a machine's login may search.
revoke execute on function memory.search_facts(public.halfvec, text, text, integer, integer) from public;
grant execute on function memory.search_facts(public.halfvec, text, text, integer, integer) to memory_agent;

update memory.schema_level set level = 6;
