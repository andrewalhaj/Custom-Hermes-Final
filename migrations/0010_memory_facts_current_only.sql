-- 0010: take away what the functions and indexes over current facts replaced.
-- The plugin searches through memory.search_current_facts and stores through memory.nearest_current_fact,
-- so the two functions over live facts have no caller left, and neither have the two indexes they read.
-- With the index over live texts gone, a text whose fact is retired can be stored again: that index
-- counted a retired fact as holding its text. A project still holds one current fact of a text, through
-- facts_current_body_hash.
-- Apply it only when every host runs a plugin that calls the functions over current facts: an older
-- one calls the two dropped here.
-- Applied migrations are never edited; a change is a new file.

drop function memory.search_live_facts(public.halfvec, text, text, integer, integer);
drop function memory.nearest_fact(public.halfvec, text);

-- memory.search_current_facts and memory.nearest_current_fact read facts_current_embedding_idx.
drop index memory.facts_live_embedding_idx;
drop index memory.facts_live_body_hash;

update memory.schema_level set level = 10;
