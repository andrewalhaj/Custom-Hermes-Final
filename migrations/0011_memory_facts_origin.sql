-- 0011: who wrote a fact, and the turn it came from.
-- ARCHITECTURE.md sections 3.3 and 4.2. `origin` says who wrote the fact: stored on purpose, proposed by
-- the extraction model, written as a session's digest, or imported. An extracted fact never replaces one
-- stored on purpose, and the store is where that is read from, since any machine may have written the
-- stored one. `source_turn` is the session's user-turn number the fact came from, as Hermes counts it.
-- Both are added beside what is there. A build deployed before this file names neither in its insert:
-- its facts get the default, `explicit`, which is what they are, since that build stores only facts
-- stored on purpose and mirrored built-in memory entries; and they get no turn. Every fact already in
-- the store reads `explicit` for the same reason.
-- No grant is added: a machine's login inserts whole rows already, and may update neither column.
-- Applied migrations are never edited; a change is a new file.

alter table memory.facts
  add column origin text not null default 'explicit'
    constraint facts_origin_known check (origin in ('explicit', 'extracted', 'digest', 'imported')),
  add column source_turn integer;

update memory.schema_level set level = 11;
