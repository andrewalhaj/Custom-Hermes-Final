-- 0004: word search over facts, for recall by words (issue #134).
-- ARCHITECTURE.md sections 3.4 and 4.2. The column is generated from `body`, so nothing writes it and a
-- build deployed before this file goes on storing facts as it did. Vectors, the lifecycle columns and the
-- search function arrive as later migrations with their code.
-- Applied migrations are never edited; a change is a new file.

alter table memory.facts
  add column search_text tsvector generated always as (to_tsvector('english', body)) stored;

create index facts_search_text_idx on memory.facts using gin (search_text);

update memory.schema_level set level = 4;
