---
icon: lucide/coffee
---

# Coffee Machine with AALpy

This example learns a Mealy machine from synthetic traces using
[AALpy's passive RPNI algorithm](https://github.com/DES-Lab/AALpy/wiki/RPNI---Passive-Deterministic-Automata-Learning).
It generates the traces locally from the six-state coffee machine described by
[Steffen, Howar, and Merten (2011)](https://doi.org/10.1007/978-3-642-21455-4_8).

From the repository root, run:

```sh
just examples-coffee_machine
```

The example trains on 80% of the traces and reports the fraction of the held-out
traces whose entire output word is predicted correctly.
