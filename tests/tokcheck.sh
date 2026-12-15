#!/bin/sh
# Tokenizer check: our ids against llama.cpp's for every file in tests/tok (references in <file>.ref/tokens.txt,
# made with: ./build/long_ref "$M" <file> 100000000 <file>.ref tok).
M=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ3_XXS/*00001-of-00002.gguf)
bad=0
for f in tests/tok/*.txt tests/tok/*.bin; do
    ./q4m tokenize "$M" "$f" "$f.ours" 2>/dev/null
    if cmp -s "$f.ours" "$f.ref/tokens.txt"; then echo "same  $f"; else echo "DIFF  $f"; bad=1; fi
    rm -f "$f.ours"
done
[ $bad = 0 ] && echo "tokenizer matches llama.cpp on every file" || echo "tokenizer differs"
exit $bad
