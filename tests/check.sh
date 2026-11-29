#!/bin/sh
# check.sh - the checks of README.md, one after the other. "make check"
# builds what they need and runs this.
# Usage: sh check.sh [MODEL]    (MODEL ../little.bin)
MODEL=${1:-../little.bin}
PYTHON3=${PYTHON3:-python3}
QUICK=4                 # questions for the plain C run, which is slow on an old PC
failed=0
mkdir -p out

fail() {
    echo "FAILED: $*"
    failed=$((failed + 1))
}

same_scores() {         # same_scores A.dump B.dump WHAT
    if [ -s "$1" ] && cmp -s "$1" "$2"; then
        echo "the same scores, $(wc -c < "$1") bytes of them"
    else
        fail "$3 differ"
    fi
}

echo "== typed text as the network's letters, against training/letters.py"
./letters < letters.txt > out/letters.txt
if cmp -s out/letters.txt letters.out; then
    echo "the same letters for all $(wc -l < letters.out) lines"
else
    fail "letters differ from letters.out"
fi

echo "== MMX loops against plain C, on random numbers"
./selftest > out/selftest.txt || fail "selftest"
cat out/selftest.txt

echo "== the whole network, MMX against plain C, $QUICK questions"
if grep -q "nothing to compare" out/selftest.txt; then
    echo "(no MMX here, skipped)"
else
    head -n $QUICK conv.txt > out/quick.txt
    DUMP=out/mmx.dump ./little-dump -b -m "$MODEL" 0 < out/quick.txt > out/mmx.txt
    LITTLE_MMX=0 DUMP=out/c.dump ./little-dump -b -m "$MODEL" 0 < out/quick.txt > out/c.txt
    same_scores out/mmx.dump out/c.dump "MMX and plain C"
fi

echo "== 8-bit tables against 4-bit tables with the same weights"
if ! command -v "$PYTHON3" > /dev/null 2>&1; then
    echo "(needs Python 3, skipped)"
elif ! "$PYTHON3" to8.py "$MODEL" out/model8.bin; then
    echo "(skipped)"
else
    DUMP=out/w4.dump ./little-dump -b -m "$MODEL" 0 < conv.txt > out/w4.txt
    DUMP=out/w8.dump ./little-dump -b -m out/model8.bin 0 < conv.txt > out/w8.txt
    same_scores out/w4.dump out/w8.dump "8-bit and 4-bit"
    rm -f out/model8.bin
fi

echo "== the chat screen"
if ! command -v "$PYTHON3" > /dev/null 2>&1; then
    echo "(needs Python 3, skipped)"
else
    head -n 3 conv.txt > out/chat-q.txt
    ./little -b -m "$MODEL" 0 < out/chat-q.txt > out/chat-a.txt
    "$PYTHON3" chat_smoke.py out/chat-q.txt out/chat-a.txt ./little -m "$MODEL" 0 || fail "chat screen"
fi

echo "== the chat screen with wide and accented letters"
if ! command -v "$PYTHON3" > /dev/null 2>&1; then
    echo "(needs Python 3, skipped)"
else
    "$PYTHON3" chat_wide.py ./little -m "$MODEL" 0 || fail "wide letters on the chat screen"
fi

if [ $failed -eq 0 ]; then
    echo "all checks passed"
else
    echo "$failed checks failed"
fi
exit $failed
