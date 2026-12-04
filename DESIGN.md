# Design notes

## How to run

You need the same tools as the README: Docker, uv and just.

```bash
just setup      # install dependencies
just up         # start Postgres and RabbitMQ
just publish    # put the feed on the queue
```

Start the consumer in a second terminal. It keeps running until you press Ctrl+C:

```bash
uv run python -m recommender.consumer
```

The first start downloads the embedding model (about 240 MB) into `.cache/`. The consumer creates its tables on
startup, then logs a running total of companies created, updated, skipped and rejected. You can run it before or
after `just publish`; it picks up whatever is on the queue.

Run the tests (the database tests are skipped unless `just up` is running):

```bash
uv run pytest
```

The consumer uses the same ports as the README (`POSTGRES_PORT`, `RABBITMQ_PORT`). You can also set `DATABASE_URL` or
`RABBITMQ_URL` directly. The defaults use `127.0.0.1` rather than `localhost`: on Windows, connecting to Postgres via
`localhost` tries IPv6 first and hangs, because Docker only listens on IPv4.

On Windows, run `just` from Git Bash. The Justfile runs its commands with `bash`, and in PowerShell `bash` is usually
WSL's, which fails with `execvpe(/bin/bash) failed`. Putting Git's bash first fixes that in PowerShell too:
`$env:Path = "C:\Program Files\Git\bin;" + $env:Path`.

Start the service in a third terminal:

```bash
uv run python -m recommender.service
```

Then try it, for example:

```bash
curl http://localhost:8000/companies/SYN-001550/similar
```

Or open http://localhost:8000/docs to click through the API in the browser. Set `SERVICE_PORT` to use a port other than
8000.

## Where things stand

The consumer and the service are done, and all 62 tests pass, including the database ones.

I also ran the whole thing end to end (`just up`, the consumer, `just publish`, the service):

- All 2,518 messages were processed in about 25 seconds: 2,000 companies created, 344 updates, 129 stale or
  duplicate messages skipped, 8 strike-offs and 37 rejections. The model ran 187 times, once per distinct text.
- 1,996 companies have a vector (the other 4 have no description or industry).
- The service answers in about 16 ms (median) and 22 ms (p95) over 200 random companies, measured on my laptop.
- On average, 92% of a company's top 4 results are in the same industry, even though only the description is
  embedded.
- Publishing the feed a second time changed nothing: no new companies and no model calls.
- I stopped Postgres while both were running. The service answered 503 straight away and went back to 200 about 40
  seconds after Postgres came back. The consumer put the message it was working on back on the queue, reconnected,
  and carried on.

## How it works

The consumer reads each message from `company-events`, cleans it up, and saves the company to Postgres along with an
embedding of its description. Messages that can't be used go into a `rejected_events` table instead of being dropped.
A message is only acked after the database write is committed, so nothing gets lost if something crashes halfway.

The service is a small API the portal calls with a registration number. It looks the company up and asks Postgres
(pgvector) for the companies whose vectors are closest to it.

## What I found in the feed

Before writing any code I went through the feed. It's messier than the note from the registry team suggests:

- Some registration numbers are lower case or have spaces around them (`syn-000587`, `" SYN-001497 "`). I strip and
  upper-case them. Otherwise 49 companies would show up twice.
- `updatedAt` comes in four formats: ISO with an offset, ISO with `Z`, ISO with no offset, and epoch milliseconds. I
  convert all of them to UTC.
- State names come in any case (`SELANGOR`, `kuala lumpur`). I map them to the proper spelling.
- 66 messages arrive after a newer message for the same company, and 63 are exact duplicates.
- 37 messages can't be used at all: broken JSON, `null`, no registration number or a number instead of a string,
  `data` missing or sent as a string, or no `updatedAt`.
- 39 companies never have a description.
- Around a quarter of the descriptions are in Malay.

After cleaning there are exactly 2,000 companies, which matches the README.

## Decisions

**The latest update wins, regardless of arrival order.** Each row remembers the `updatedAt` (and message id) of the
message it came from. A new message only overwrites the row if it's newer. This makes duplicates, redeliveries and
late messages harmless. If two messages ever have the same timestamp, the larger message id wins, so the result
doesn't depend on which one arrived first. Each write takes a per-company lock (`pg_advisory_xact_lock`), so running
more than one consumer is safe.

**Struck-off companies are hidden, not deleted.** I set `struck_off_at` and leave them out of recommendations. If I
deleted the row, an older update arriving late would bring the company back. Only an update that's newer than the
strike-off makes the company visible again.

**Bad messages go into a table.** "No lost companies" made me avoid silently dropping anything. Each rejected message
is saved with its raw body and a reason, so it's easy to see what went wrong and replay it later. I picked a table
over a dead-letter queue because it's easier to query, and because the queue belongs to the registry team, so I can't
add dead-letter arguments to it.

**A multilingual embedding model.** I used `paraphrase-multilingual-MiniLM-L12-v2` (through fastembed, runs on CPU, 384 dimensions) instead of `bge-small-en`, because of the Malay descriptions. The same business often appears in both languages, and an English-only model wouldn't match them. For example, "Management consulting for SMEs" and "Perunding
pengurusan untuk PKS" score 0.58 with this model, while unrelated businesses score between 0.13 and 0.39.

**Only embedding when needed.** There are about 2,500 messages but only 187 different texts to embed, since lots of companies share a description. So before calling the model, the consumer checks:

1. Is this message older than what we already have? Skip it.
2. Is the text the same as before? Keep the existing vector.
3. Has this exact text been embedded for another company? Reuse it from the `embeddings` table.

Only after that does it run the model. A full replay ends up with around 187 model calls, and replaying the feed again
makes none. The model name is part of the cache key, so switching models later won't mix old and new vectors.

**What gets embedded.** Just the description, since the README says matching on nature of business is enough for now.
If a company has no description, I embed its industry instead, so it can still show up in recommendations (35
companies). The 4 companies with neither are still stored, but they can't be part of the similarity search.

**Schema.** Three tables: `companies` (one row per company, with the card fields and its vector), `embeddings` (the
text-to-vector cache) and `rejected_events`. There's an HNSW cosine index on the company vectors, limited to companies
that aren't struck off. The schema is created when the consumer starts.

**The service.** A small FastAPI app with one endpoint, `GET /companies/{registration_number}/similar?limit=4`. It
returns the company's own details (for the top of the page) plus the similar companies, so the portal can draw the
whole panel from one request. Each card has the registration number (to link to that company's page), name, industry
and state, as in the mock, plus a similarity score. The default is 4 cards, like the mock, and at most 20.

- 404 if the company is unknown, 410 if it's been struck off.
- 200 with an empty list if the company has nothing to compare on (the 4 companies with no description or industry).
  The portal can just hide the panel.
- 503 if the database is down, rather than an error page or a hanging request. A query never runs for more than 2
  seconds.
- The registration number is cleaned the same way as in the consumer, so `syn-001550` works too.

**How the similarity search works.** pgvector's `<=>` operator gives the cosine distance between the company's vector
and every other one, using the HNSW index. Struck-off companies and the company itself are left out. Lots of companies
have exactly the same description (59 share one travel agency description), so they're tied. To break ties
sensibly, I take the 100 nearest companies first, then sort them: most similar first, then the same state as the
company, then the same industry, then by registration number so the order never changes between page loads. So a
coffee shop in Selangor sees other Selangor coffee shops before ones in Johor.

## Tests

- `test_events.py`: each feed problem listed above, plus a check that the real feed gives exactly 2,000 companies.
- `test_ordering_rules.py`: the "latest wins" and strike-off rules, without a database.
- `test_store_db.py`: replays the real feed into Postgres. It checks that every company is stored once, that
  replaying again changes nothing, that a shuffled replay ends up with the same data, and that a late update can't
  bring back a struck-off company.
- `test_service.py`: the API without a database (a fake stands in for it). It checks the JSON shape, the default of 4
  cards, the 404/410/422/503 cases, and the empty panel.
- `test_similarity_db.py`: the similarity query on hand-made vectors, so the expected order is known exactly. It checks
  most similar first, the state/industry tie-breaks, and that struck-off companies and the company itself are left
  out.

## Assumptions

- A timestamp without an offset is Malaysia time (UTC+8), since that's what every other message uses.
- Each update contains the full company record, so a `null` field means the value is unknown. In this feed a newer
  message never blanks out a field, so this doesn't change anything today.
- `updatedAt` decides what's newest. I ignore the `source` / `ingestedBy` fields that a few messages have, because
  nothing says one source should win over another.
- I trust the `state` field for the card, even when the description mentions a different place.
- If a state name isn't recognised, I keep it as it is rather than rejecting the company.

## Handling 10x the volume

10x is about 25,000 messages and 20,000 companies, which Postgres and pgvector handle easily. What I'd change:

- **Process messages in batches** instead of one at a time: one query to check which are stale, one model call for
  all the new texts, one transaction to write them.
- **Run several consumers.** The locking and "latest wins" rule already make this safe.
- **Move embedding to a separate worker** if most descriptions become unique and the cache stops helping.
- **For the service:** it already uses a connection pool. Next I'd cache each company's result for a short time
  (similar companies rarely change), run several copies behind a load balancer, and tune the HNSW settings if the
  data grows a lot more.
- **Monitoring:** alert on queue depth, consumer lag, and new rows in `rejected_events`.

## What's left

- A small script to replay messages from `rejected_events` once they're fixed.
- Clean up cached embeddings that no company uses any more.
- A proper look at recommendation quality beyond the industry check, e.g. asking a few people whether the
  results make sense, especially for the companies that only have an industry to go on.

## Tools

I used Claude Code (an AI coding assistant) to write much of the code, tests and documentation, to profile the feed,
and to set up my environment and run the tests. I worked with it step by step, giving it one task at a time, and had it
ask me before each main decision, such as which embedding model to use, what to do with bad messages and struck-off
companies, and what the API should return. I made the design decisions described here: the multilingual model,
"latest wins", hiding struck-off companies instead of deleting them, keeping rejected messages, embedding only when
needed, and the tie-breaking order. I then ran and tested everything myself, and I can explain every part of it.
