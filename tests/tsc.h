/* tsc.h - the Pentium's cycle counter, for the benchmarks */
#ifndef TSC_H
#define TSC_H

static __inline__ unsigned long long tsc(void)
{
    unsigned lo, hi;
    __asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi));
    return ((unsigned long long)hi << 32) | lo;
}

#endif
