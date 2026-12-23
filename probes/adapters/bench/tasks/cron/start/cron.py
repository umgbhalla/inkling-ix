from datetime import datetime


def next_run(spec, after):
    """The first time strictly after `after` (a naive datetime) that matches the cron line `spec`, with seconds set to 0.

    Five fields: minute (0-59), hour (0-23), day of month (1-31), month (1-12), day of week (0-7, both 0 and 7 are Sunday).
    A field is a comma list of: *, N, N-M, and each of * and N-M may be followed by /STEP.
    Day rule: if both day of month and day of week are restricted (do not start with *), a day matches when EITHER matches.
    Otherwise both must match.
    ValueError for a wrong number of fields, numbers out of range, a range that runs backwards, step 0, or anything else malformed.
    ValueError also if nothing matches within the next 8 years, such as 30 February.
    """
    raise NotImplementedError
