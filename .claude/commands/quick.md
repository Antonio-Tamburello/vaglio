---
description: Mark the next change as trivial (a colour, a typo) so the Stop hook does not require new tests. Existing tests still run.
---

The user has decided that the next change is trivial and does not need new tests.

1. Create the empty file `.claude/.quick` (it is ignored by git; the Stop hook deletes it after one use).
2. Make the change the user asks for, and only that change.
3. Existing tests of the affected area still run: if they fail, fix the cause.

If the change turns out not to be trivial (it changes behaviour), stop and tell the user that it
needs tests after all.

Change requested: $ARGUMENTS
