-- 0005: each fact's vector, and the build of the model that made it (issue #150).
-- ARCHITECTURE.md sections 3.2 and 4.2. Both columns take no value, where the guide's full schema requires
-- one: a build deployed before this file stores a fact without them, and goes on doing so. A row has both
-- or neither. The index over the vectors arrives with the search that reads it.
-- Applied migrations are never edited; a change is a new file.

create extension if not exists vector;   -- halfvec needs pgvector 0.7.0 or later

alter table memory.facts
  add column embedding halfvec(2560),
  add column embedding_model text,   -- the model's name and its build's digest
  add constraint facts_embedding_with_its_model check ((embedding is null) = (embedding_model is null));

update memory.schema_level set level = 5;
