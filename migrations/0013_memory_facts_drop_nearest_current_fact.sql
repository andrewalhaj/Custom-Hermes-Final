-- 0013: take away the nearest-fact lookup that 0012's replaced.
-- The plugin's store function looks for a new fact's nearest fact with
-- memory.nearest_current_fact_not_digest, so memory.nearest_current_fact has no caller left. While it was
-- there, a build that still called it could be given a session's digest as a fact's nearest row, and
-- mark the digest as superseded by the fact. Without it such a build gets the store's error at that
-- call, and the store that made it writes nothing.
-- Apply it only when no host runs a plugin that calls the function dropped here.
-- facts_current_embedding_idx stays: the lookup that is left and memory.search_current_facts read it.
-- Applied migrations are never edited; a change is a new file.

drop function memory.nearest_current_fact(public.halfvec, text);

update memory.schema_level set level = 13;
