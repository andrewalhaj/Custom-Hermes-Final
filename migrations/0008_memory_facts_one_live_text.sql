-- 0008: take away what the fact's lifecycle replaced, and let a project hold one live fact of a text.
-- The plugin searches through memory.search_live_facts and stores through one function that answers a
-- refused second copy of a text with the fact that holds it. So the first search function and its index
-- have no reader left, and the index over a project's live texts can be unique.
-- Apply it only when every host runs a plugin that does both: an older one calls the function dropped
-- here, or crashes when two of its calls store one text at the same moment.
-- Applied migrations are never edited; a change is a new file.

-- First, before anything is taken away: this fails when two live facts of one project hold the same
-- text, and the store is then as it was, whether or not the file runs in one transaction. Which of
-- them stays live is a maintainer's to settle before it is applied again.
-- No project counts as one project, as the store function compares it: without "nulls not distinct"
-- two facts with no project would never be the same row to this index.
create unique index facts_live_body_hash on memory.facts (project, body_hash) nulls not distinct
  where superseded_by is null;
-- The index of 0007 over the same columns, which was not unique.
drop index memory.facts_live_hash_idx;

drop function memory.search_facts(public.halfvec, text, text, integer, integer);
-- memory.search_live_facts and memory.nearest_fact read facts_live_embedding_idx.
drop index memory.facts_embedding_idx;

update memory.schema_level set level = 8;
