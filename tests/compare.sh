#!/bin/sh
# compare.sh - which answers another version of the program gives
# differently. OLD is a directory with that version's little.c, little.h and
# tui.c. Every question starts a conversation of its own, so that one
# changed answer does not change the ones after it. "make compare OLD=DIR"
# builds what it needs and runs this.
# Usage: sh compare.sh OLD [MODEL [QUESTIONS]]    (../little.bin, q400.txt)
OLD=$1
MODEL=${2:-../little.bin}
Q=${3:-q400.txt}
CC=${CC:-gcc}
CFLAGS=${CFLAGS:--O2}
PYTHON=${PYTHON:-python3}

if [ ! -f "$OLD/little.c" ] || [ ! -f "$OLD/tui.c" ]; then
    echo "usage: sh compare.sh OLD [MODEL [QUESTIONS]], OLD a directory with little.c, little.h, tui.c"
    exit 2
fi
mkdir -p out/old
cp "$OLD/little.c" "$OLD/little.h" "$OLD/tui.c" out/old/ || exit 1
$PYTHON make_dump.py out/old/little.c out/old/little-dump.c || exit 1
$CC $CFLAGS -o out/old/little-dump out/old/little-dump.c out/old/tui.c -lm || exit 1

echo "the old version, $(grep -c "" "$Q") questions"
FRESH=1 DUMP=out/old.dump out/old/little-dump -b -m "$MODEL" 0 < "$Q" > out/old.txt
echo "this version"
FRESH=1 DUMP=out/new.dump ./little-dump -b -m "$MODEL" 0 < "$Q" > out/new.txt
paste -d '\t' "$Q" out/old.txt out/new.txt |
    awk -F '\t' '$2 != $3 { n++; print ""; print $1; print "  old: " $2; print "  new: " $3 }
                 END { print ""; print n + 0 " of " NR " answers differ" }'
echo "(an answer that reads the clock can differ by a minute between the runs;"
echo " cmpdump.py out/old.dump out/new.dump shows where the scores part)"
