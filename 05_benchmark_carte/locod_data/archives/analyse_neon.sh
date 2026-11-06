#!/bin/sh
# Compte les instructions NEON d'un binaire ARM (locod-cpu) sans le lancer. Necessite llvm-objdump.
# Usage : sh analyse_neon.sh "locod-cpu 6"
llvm-objdump -d --triple=armv7a-linux-gnueabihf --mattr=+neon,+vfp3 "$1" > /tmp/dis_neon.txt
echo "instructions NEON de calcul :"
grep -o -E "\bv(mlal|mull|mla|vpadal|padal)\.[a-z0-9]+" /tmp/dis_neon.txt | sort | uniq -c | sort -rn
echo "attributs ARM :"
readelf -A "$1" | grep -E "CPU_arch|FP_arch|Advanced_SIMD|ABI_VFP"
