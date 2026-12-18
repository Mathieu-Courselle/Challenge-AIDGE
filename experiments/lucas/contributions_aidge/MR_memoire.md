# Correctif mémoire — textes à relire (rien n'est envoyé)

Ticket : https://gitlab.eclipse.org/eclipse/aidge/aidge/-/work_items/1617

## Message de commit

```
fix(Export): do not multiply mem size twice

generate_optimized_memory_info already gives sizes in bytes, so the mem
array was 4 times too big. Now the sizes are converted only when they
are in elements (compute_default_mem_info), with the biggest data type
of all the tensors, and we check that each output fits in mem.
```

## Titre de la merge request

```
fix(Export): do not multiply mem size twice
```

## Description de la merge request

```
Fixes eclipse/aidge/aidge#1617

generate_optimized_memory_info already gives bytes, so the size of mem was multiplied twice (4 times too big for float32). With compute_default_mem_info the opposite could happen, because only the data type of the inputs was used.

Now the sizes are converted only when they are in elements, with the biggest data type of all the tensors. I also check that each output fits in mem, and generate_optimized_memory_info is now the default memory manager (also in the README).

On the bmshj2018-factorized encoder, mem goes from 6291456 to 1572864 bytes and the output is the same as aidge_backend_cpu.

I added tests/test_memory_layout.py. The operator tests give the same results as before.

This was found while working on the AIDGE challenge with team Vitruve.
```
