#!/bin/sh
# Compares our chat template with llama.cpp's: for every tests/chat/*.json that has a .ref.txt, the prompt
# from `./q4m template` must match llama.cpp's prompt byte for byte. Those references came from
# llama-server's /apply-template with the model's own template (the .ref.json holds the raw response).
# usage: tests/tplcheck.sh "$M"
set -u
M=$1
fail=0
n=0
for f in tests/chat/*.json; do
    case "$f" in *.ref.json) continue ;; esac
    ref="${f%.json}.ref.txt"
    [ -f "$ref" ] || continue
    n=$((n + 1))
    if ! ./q4m template "$M" "$f" > /tmp/q4m_prompt.txt 2>/tmp/q4m_prompt.err; then
        echo "FAIL $f (q4m could not render it)"
        fail=$((fail + 1))
        continue
    fi
    if cmp -s /tmp/q4m_prompt.txt "$ref"; then
        echo "ok   $f $(grep -o '[0-9]* tokens' /tmp/q4m_prompt.err)"
    else
        echo "DIFF $f"
        diff /tmp/q4m_prompt.txt "$ref" | head -20
        fail=$((fail + 1))
    fi
done
if [ "$n" = 0 ]; then
    echo "no tests/chat/*.ref.txt found"
    exit 2
fi
if [ "$fail" = 0 ]; then
    echo "the chat template matches llama.cpp on $n request(s)"
else
    echo "$fail of $n request(s) differ"
fi
exit $fail
