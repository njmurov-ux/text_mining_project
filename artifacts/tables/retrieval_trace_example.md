# Retrieval trace for one pilot question

This trace stops before the reader. Gold labels are shown so the ranks can be checked. They are not retrieval features.

Question id: 2hop__135584_34638

Composed question: When did the person who the Julian calendar is named for die?

## Decomposition shown to a later reader

- Hop 1 raw: The Julian calendar was named for whom?
  Annotated answer (not for normal inference): Julius Caesar
  Support paragraph: 10
- Hop 2 raw: When did #1 die?
  Annotated answer (not for normal inference): March 44 BC
  Support paragraph: 5

## Single-step dense top 3 for the composed question

- rank 1, idx 10, score 0.726, gold_support=True, title: Julian calendar
- rank 2, idx 9, score 0.676, gold_support=False, title: Gregorian calendar
- rank 3, idx 19, score 0.663, gold_support=False, title: History of calendars

## Per-hop dense top 3 with the annotated bridge on hop 2

Hop 2 in the normal system would substitute the generated answer instead.

### Hop 1

Query: The Julian calendar was named for whom?

- rank 1, idx 10, score 0.775, annotated_support=True, title: Julian calendar
- rank 2, idx 19, score 0.726, annotated_support=False, title: History of calendars
- rank 3, idx 9, score 0.719, annotated_support=False, title: Gregorian calendar

### Hop 2

Query: When did Julius Caesar die?

- rank 1, idx 5, score 0.662, annotated_support=True, title: Roman Republic
- rank 2, idx 10, score 0.611, annotated_support=False, title: Julian calendar
- rank 3, idx 14, score 0.593, annotated_support=False, title: Stefan Štiljanović
