#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>

#define NTHREAD 4
static size_t chunk;
static char *buf;

static void *reader(void *arg) {
    long id = (long)arg;
    size_t off = (size_t)id * chunk;
    volatile unsigned long long sum = 0;
    for (size_t i = 0; i < chunk; i += 64) sum += (unsigned char)buf[off + i];
    return NULL;
}

int main(void) {
    size_t total = 2UL << 30; /* 2 GiB */
    chunk = total / NTHREAD;
    buf = malloc(total);
    if (!buf) { printf("malloc failed\n"); return 1; }
    memset(buf, 1, total);

    pthread_t th[NTHREAD];
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (long i = 0; i < NTHREAD; i++) pthread_create(&th[i], NULL, reader, (void *)i);
    for (int i = 0; i < NTHREAD; i++) pthread_join(th[i], NULL);
    clock_gettime(CLOCK_MONOTONIC, &b);

    double dt = (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) / 1e9;
    printf("read bandwidth: %.2f GB/s (%.3f s for 2 GiB)\n", 2.0 / dt, dt);
    return 0;
}
